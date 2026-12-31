"""Train DeepLabV3+ (MobileNetV2) on the five Leave-One-Defect-Level-Out folds.

LODO protocol
-------------
- Held-out defect levels: 0.03, 0.1, 0.3, 1 and 3.
- Each fold retains all 526 images across train/validation/test.
- Physical specimens: 12 train / 4 validation / 4 test.
- Test: one specimen per coating at the held-out defect level.
- Validation: one specimen per coating, covering the four non-held-out levels.
- Train: three specimens per coating; the held-out level is absent.
- Every image belonging to a physical specimen, including its linked
  background-only image, remains in the same partition.
- Test data are checked during preflight but are never used for training or
  checkpoint selection. rust_percentage is not used.

The DeepLabV3+ architecture, CrossEntropyLoss, AdamW, CosineAnnealingLR,
augmentation pipeline and early-stopping criterion follow the supplied
DeepLabV3+ CV/LOCO trainers. Validation is sharded by rank without padding or
repeated samples, as in the supplied checked-final CV trainer.

Default output:
    <SAVE_DIR>/deeplabv3plus_lodo_checked_final/
        deeplabv3plus_lodo_<defect_level>/best.pth

Examples:
    python train_deeplabv3plus_lodo_ddp_checked_final.py --validate-only
    python train_deeplabv3plus_lodo_ddp_checked_final.py --world-size 4 --backend gloo
    python train_deeplabv3plus_lodo_ddp_checked_final.py --defect-levels 0.03 0.1 --world-size 4 --backend gloo
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm


def has_project_layout(path: Path) -> bool:
    has_config = (path / "configs.py").is_file() or (path / "configs").is_dir()
    return (path / "shared_utils").is_dir() and has_config


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if has_project_layout(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing shared_utils/ and configs.py or configs/."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import (  # noqa: E402
    BATCH_SIZE,
    EPOCHS,
    NUM_WORKERS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    PATIENCE,
    METADATA_PATH,
    SAVE_DIR,
    MODEL_CONFIGS,
)
from shared_utils import augmentation as augmentation_module  # noqa: E402
from shared_utils.augmentation import get_train_transform, get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402


COATINGS = ("1F", "2U", "3S", "4C")
DEFECT_LEVELS = ("0.03", "0.1", "0.3", "1", "3")
PARTS = ("train", "val", "test")
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_CORROSION_IMAGES = 506
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_BASE_SPECIMENS = 20
EXPECTED_BASE_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 4, "test": 4}
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "lodo_splits"
COMBINED_SPLIT_PATH = SPLIT_DIR / "lodo_splits.json"
DEFAULT_OUTPUT_DIR = Path(SAVE_DIR) / "deeplabv3plus_lodo_checked_final"
RUN_CONFIG_FILENAME = "deeplabv3plus_lodo_checked_final_run_config.json"
BACKGROUND_SUFFIX_TO_LEVEL = {"A": "0.03", "B": "0.1", "C": "0.3", "D": "1", "E": "3"}
BACKGROUND_PATTERN = re.compile(r"^(1F|2U|3S|4C)-0-0-([A-E])$")


def resolve_config_file(value: Any, label: str) -> Path:
    path = Path(str(value)).expanduser()
    candidates = (path,) if path.is_absolute() else (Path.cwd() / path, BASE_DIR / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {label} {str(value)!r}. Checked: "
        + "; ".join(str(candidate) for candidate in candidates)
    )


def resolve_data_file(value: Any, label: str, cache: dict[str, str]) -> str:
    raw = str(value).strip()
    if not raw:
        raise ValueError(f"Empty path found for {label}.")
    if raw in cache:
        return cache[raw]
    path = Path(raw).expanduser()
    candidates = (path,) if path.is_absolute() else (
        DATASET_DIR / path,
        BASE_DIR / path,
        Path.cwd() / path,
    )
    for candidate in candidates:
        if candidate.is_file():
            resolved = str(candidate.resolve())
            cache[raw] = resolved
            return resolved
    raise FileNotFoundError(
        f"Missing {label}: {raw!r}. Checked: "
        + "; ".join(str(candidate) for candidate in candidates)
    )


def basename(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def normalize_id(value: Any) -> str:
    name = str(value).strip().replace("\\", "/").split("/")[-1]
    for extension in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        if name.lower().endswith(extension):
            return name[:-len(extension)]
    return name


def is_background_id(value: Any) -> bool:
    return BACKGROUND_PATTERN.fullmatch(normalize_id(value)) is not None


def get_base_id(specimen_id: Any) -> str:
    name = normalize_id(specimen_id)
    match = BACKGROUND_PATTERN.fullmatch(name)
    if match:
        coating, suffix = match.groups()
        return f"{coating}-{BACKGROUND_SUFFIX_TO_LEVEL[suffix]}"
    parts = name.split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse image-level specimen_id: {specimen_id!r}")
    coating, level = parts[0], parts[1]
    if coating not in COATINGS or level not in DEFECT_LEVELS:
        raise ValueError(f"Unexpected coating/defect level in specimen_id: {specimen_id!r}")
    return f"{coating}-{level}"


def split_base_id(base_id: str) -> tuple[str, str]:
    pieces = str(base_id).split("-", 1)
    if len(pieces) != 2:
        raise ValueError(f"Invalid physical base_id: {base_id!r}")
    return pieces[0], pieces[1]


def load_metadata() -> tuple[pd.DataFrame, Path]:
    metadata_path = resolve_config_file(METADATA_PATH, "metadata.csv")
    metadata = pd.read_csv(metadata_path)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing required columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"Expected {EXPECTED_TOTAL_IMAGES} metadata rows, found {len(metadata)}.")
    if metadata[list(required)].isna().any().any():
        raise ValueError("metadata.csv contains missing specimen_id/image_path/mask_path values.")
    metadata = metadata.copy()
    for column in required:
        metadata[column] = metadata[column].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate image-level specimen_id values.")
    for column in ("image_path", "mask_path"):
        if metadata[column].map(basename).duplicated().any():
            raise ValueError(f"metadata.csv contains duplicate {column} basenames.")

    metadata["base_id"] = metadata["specimen_id"].map(get_base_id)
    metadata["is_background"] = metadata["specimen_id"].map(is_background_id)
    derived_coatings = metadata["base_id"].map(lambda value: split_base_id(value)[0])
    if "paint_type" in metadata.columns:
        observed_paints = metadata["paint_type"].astype(str).str.strip()
        mismatch = observed_paints != derived_coatings
        if mismatch.any():
            examples = metadata.loc[mismatch, ["specimen_id", "paint_type"]].head(10)
            raise ValueError("metadata paint_type disagrees with specimen_id:\n" + examples.to_string(index=False))
    if "defect_level" in metadata.columns:
        observed_levels = pd.to_numeric(metadata["defect_level"], errors="coerce").to_numpy(dtype=float)
        expected_levels = np.asarray([
            0.0 if is_background else float(split_base_id(base_id)[1])
            for base_id, is_background in zip(metadata["base_id"], metadata["is_background"])
        ], dtype=float)
        mismatch = (~np.isfinite(observed_levels)) | (~np.isclose(observed_levels, expected_levels, rtol=0.0, atol=1e-9))
        if mismatch.any():
            examples = metadata.loc[mismatch, ["specimen_id", "defect_level"]].head(10)
            raise ValueError("metadata defect_level disagrees with specimen_id/background coding:\n" + examples.to_string(index=False))
    expected_bases = {f"{coating}-{level}" for coating in COATINGS for level in DEFECT_LEVELS}
    actual_bases = set(metadata["base_id"].unique())
    if actual_bases != expected_bases:
        raise ValueError(
            f"Metadata physical specimens mismatch. Missing={sorted(expected_bases - actual_bases)}, "
            f"unexpected={sorted(actual_bases - expected_bases)}"
        )
    n_background = int(metadata["is_background"].sum())
    if n_background != EXPECTED_BACKGROUND_IMAGES or len(metadata) - n_background != EXPECTED_CORROSION_IMAGES:
        raise ValueError(
            f"Expected 506 corrosion + 20 background images; observed "
            f"{len(metadata) - n_background} + {n_background}."
        )
    background_bases = set(metadata.loc[metadata["is_background"], "base_id"])
    background_counts = metadata.loc[metadata["is_background"]].groupby("base_id").size()
    if background_bases != expected_bases or not (background_counts == 1).all():
        raise ValueError("Each physical specimen must map to exactly one background-only image.")
    return metadata, metadata_path


def ordered_metadata_rows(
    metadata_index: pd.DataFrame, section: dict[str, Any], label: str
) -> pd.DataFrame:
    ids = [str(value).strip() for value in section.get("specimens", [])]
    if not ids:
        raise ValueError(f"{label}: specimen list is empty.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label}: duplicate image-level specimen IDs.")
    missing = [value for value in ids if value not in metadata_index.index]
    if missing:
        raise ValueError(f"{label}: IDs missing from metadata.csv: {missing[:10]}")
    rows = metadata_index.loc[ids].reset_index(drop=True)
    for split_key, column in (("images", "image_path"), ("masks", "mask_path")):
        values = section.get(split_key)
        if not isinstance(values, list) or len(values) != len(rows):
            raise ValueError(f"{label}: {split_key} must be aligned with specimens.")
        for specimen_id, split_path, metadata_path in zip(ids, values, rows[column].tolist()):
            if basename(split_path) != basename(metadata_path):
                raise ValueError(
                    f"{label}: {split_key} filename mismatch for {specimen_id}: "
                    f"JSON={split_path!r}; metadata={metadata_path!r}"
                )
    return rows


def validate_one_fold(
    fold: dict[str, Any],
    fold_index: int,
    held_out_level: str,
    metadata: pd.DataFrame,
    metadata_index: pd.DataFrame,
    path_cache: dict[str, str],
) -> dict[str, Any]:
    label = f"LODO fold {fold_index + 1} (held-out level {held_out_level})"
    if not isinstance(fold, dict) or int(fold.get("fold", -1)) != fold_index:
        raise ValueError(f"{label}: incorrect zero-based fold field.")

    base_sets: dict[str, set[str]] = {}
    id_sets: dict[str, set[str]] = {}
    image_counts: dict[str, int] = {}
    background_counts: dict[str, int] = {}
    normalized_fold = dict(fold)

    for part in PARTS:
        section = fold.get(part)
        if not isinstance(section, dict):
            raise ValueError(f"{label}: missing {part} section.")
        for key in ("base_ids", "specimens", "images", "masks"):
            if not isinstance(section.get(key), list):
                raise ValueError(f"{label}/{part}: {key} must be a list.")
        ids = [str(value).strip() for value in section["specimens"]]
        image_values = [str(value).strip() for value in section["images"]]
        mask_values = [str(value).strip() for value in section["masks"]]
        declared_bases = [str(value).strip() for value in section["base_ids"]]
        if not ids or not (len(ids) == len(image_values) == len(mask_values)):
            raise ValueError(f"{label}/{part}: specimens/images/masks are empty or misaligned.")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{label}/{part}: duplicate image-level specimen IDs.")
        if len({basename(value) for value in image_values}) != len(image_values):
            raise ValueError(f"{label}/{part}: duplicate image basenames.")
        if len({basename(value) for value in mask_values}) != len(mask_values):
            raise ValueError(f"{label}/{part}: duplicate mask basenames.")
        if len(declared_bases) != len(set(declared_bases)):
            raise ValueError(f"{label}/{part}: duplicate physical base_ids.")

        derived_bases = {get_base_id(value) for value in ids}
        if derived_bases != set(declared_bases):
            raise ValueError(f"{label}/{part}: base_ids do not match image-level specimen IDs.")
        if len(derived_bases) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(
                f"{label}/{part}: expected {EXPECTED_BASE_COUNTS[part]} physical specimens, "
                f"found {len(derived_bases)}."
            )

        rows = ordered_metadata_rows(metadata_index, section, f"{label}/{part}")
        resolved_images: list[str] = []
        resolved_masks: list[str] = []
        for specimen_id, image_value, mask_value, (_, row) in zip(
            ids, image_values, mask_values, rows.iterrows()
        ):
            split_image = resolve_data_file(image_value, f"{label} image {specimen_id}", path_cache)
            metadata_image = resolve_data_file(row["image_path"], f"metadata image {specimen_id}", path_cache)
            split_mask = resolve_data_file(mask_value, f"{label} mask {specimen_id}", path_cache)
            metadata_mask = resolve_data_file(row["mask_path"], f"metadata mask {specimen_id}", path_cache)
            if not os.path.samefile(split_image, metadata_image):
                raise ValueError(f"{label}/{part}: image path resolves differently for {specimen_id}.")
            if not os.path.samefile(split_mask, metadata_mask):
                raise ValueError(f"{label}/{part}: mask path resolves differently for {specimen_id}.")
            resolved_images.append(split_image)
            resolved_masks.append(split_mask)

        clean_ids = [value for value in ids if is_background_id(value)]
        if len(clean_ids) != EXPECTED_BACKGROUND_COUNTS[part]:
            raise ValueError(
                f"{label}/{part}: expected {EXPECTED_BACKGROUND_COUNTS[part]} background-only "
                f"images, found {len(clean_ids)}."
            )
        if {get_base_id(value) for value in clean_ids} != derived_bases:
            raise ValueError(f"{label}/{part}: background-only images do not map one-to-one to base_ids.")

        base_sets[part] = derived_bases
        id_sets[part] = set(ids)
        image_counts[part] = len(ids)
        background_counts[part] = len(clean_ids)
        normalized_section = dict(section)
        normalized_section.update({
            "base_ids": sorted(derived_bases),
            "specimens": ids,
            "images": resolved_images,
            "masks": resolved_masks,
        })
        normalized_fold[part] = normalized_section

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if base_sets[left] & base_sets[right] or id_sets[left] & id_sets[right]:
            raise ValueError(f"{label}: physical specimen or image leakage between {left} and {right}.")

    metadata_bases = set(metadata["base_id"].unique())
    metadata_ids = set(metadata["specimen_id"].tolist())
    if set.union(*base_sets.values()) != metadata_bases or set.union(*id_sets.values()) != metadata_ids:
        raise ValueError(f"{label}: train/val/test do not partition all metadata specimens/images.")
    if sum(image_counts.values()) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{label}: expected 526 images across partitions, found {sum(image_counts.values())}.")

    expected_test_bases = {f"{coating}-{held_out_level}" for coating in COATINGS}
    if base_sets["test"] != expected_test_bases:
        raise ValueError(f"{label}: test must contain {sorted(expected_test_bases)}; found {sorted(base_sets['test'])}.")
    train_per_coating = {coating: 0 for coating in COATINGS}
    val_per_coating = {coating: 0 for coating in COATINGS}
    test_per_coating = {coating: 0 for coating in COATINGS}
    for base in base_sets["train"]:
        train_per_coating[split_base_id(base)[0]] += 1
    for base in base_sets["val"]:
        val_per_coating[split_base_id(base)[0]] += 1
    for base in base_sets["test"]:
        test_per_coating[split_base_id(base)[0]] += 1
    if any(value != 3 for value in train_per_coating.values()):
        raise ValueError(f"{label}: expected three train specimens per coating, got {train_per_coating}.")
    if any(value != 1 for value in val_per_coating.values()):
        raise ValueError(f"{label}: expected one validation specimen per coating, got {val_per_coating}.")
    if any(value != 1 for value in test_per_coating.values()):
        raise ValueError(f"{label}: expected one test specimen per coating, got {test_per_coating}.")
    val_levels = {split_base_id(base)[1] for base in base_sets["val"]}
    if val_levels != set(DEFECT_LEVELS) - {held_out_level}:
        raise ValueError(f"{label}: validation must cover each non-held-out defect level exactly once.")
    if any(split_base_id(base)[1] == held_out_level for base in base_sets["train"] | base_sets["val"]):
        raise ValueError(f"{label}: held-out defect level leaked into train/validation.")

    return {
        "fold_index": fold_index,
        "fold_number": fold_index + 1,
        "held_out_defect_level": held_out_level,
        "fold": normalized_fold,
        "image_counts": image_counts,
        "base_counts": {part: len(base_sets[part]) for part in PARTS},
        "background_counts": background_counts,
        "base_ids": {part: sorted(base_sets[part]) for part in PARTS},
    }


def validate_all_lodo_splits() -> tuple[dict[str, dict[str, Any]], pd.DataFrame, Path, dict[str, Any]]:
    metadata, metadata_path = load_metadata()
    if not COMBINED_SPLIT_PATH.is_file():
        raise FileNotFoundError(
            f"LODO split JSON not found: {COMBINED_SPLIT_PATH}. Run create_lodo_splits.py first."
        )
    with COMBINED_SPLIT_PATH.open("r", encoding="utf-8") as handle:
        folds = json.load(handle)
    if not isinstance(folds, list) or len(folds) != len(DEFECT_LEVELS):
        raise ValueError(f"Expected exactly five folds in {COMBINED_SPLIT_PATH}.")

    metadata_index = metadata.set_index("specimen_id", drop=False)
    path_cache: dict[str, str] = {}
    validated: dict[str, dict[str, Any]] = {}
    all_test_ids: list[str] = []
    all_test_bases: list[str] = []
    validation_levels_by_coating = {coating: [] for coating in COATINGS}
    fold_summaries: list[dict[str, Any]] = []

    for fold_index, held_out_level in enumerate(DEFECT_LEVELS):
        item = validate_one_fold(
            folds[fold_index], fold_index, held_out_level,
            metadata, metadata_index, path_cache,
        )
        validated[held_out_level] = item
        all_test_ids.extend(item["fold"]["test"]["specimens"])
        all_test_bases.extend(item["base_ids"]["test"])
        for base in item["base_ids"]["val"]:
            coating, level = split_base_id(base)
            validation_levels_by_coating[coating].append(level)
        fold_summaries.append({
            "fold": fold_index + 1,
            "held_out_defect_level": held_out_level,
            "image_counts": item["image_counts"],
            "base_counts": item["base_counts"],
            "background_counts": item["background_counts"],
            "train_base_ids": item["base_ids"]["train"],
            "val_base_ids": item["base_ids"]["val"],
            "test_base_ids": item["base_ids"]["test"],
        })

    if len(all_test_ids) != EXPECTED_TOTAL_IMAGES or set(all_test_ids) != set(metadata["specimen_id"]):
        raise ValueError("The five LODO test folds must cover all 526 image IDs exactly once.")
    if len(all_test_bases) != EXPECTED_BASE_SPECIMENS or len(set(all_test_bases)) != EXPECTED_BASE_SPECIMENS:
        raise ValueError("The five LODO test folds must cover all 20 physical specimens exactly once.")
    for coating, levels in validation_levels_by_coating.items():
        if len(levels) != len(DEFECT_LEVELS) or set(levels) != set(DEFECT_LEVELS):
            raise ValueError(f"Validation schedule is unbalanced for {coating}: {levels}")

    audit = {
        "total_images": len(metadata),
        "corrosion_containing_images": EXPECTED_CORROSION_IMAGES,
        "background_only_images": EXPECTED_BACKGROUND_IMAGES,
        "physical_specimens": EXPECTED_BASE_SPECIMENS,
        "test_images_across_folds": len(all_test_ids),
        "test_images_unique_across_folds": len(set(all_test_ids)),
        "validation_defect_levels_by_coating": validation_levels_by_coating,
        "folds": fold_summaries,
    }
    return validated, metadata, metadata_path, audit


def set_seed(seed: int, rank: int) -> int:
    process_seed = int(seed) + int(rank)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return process_seed


def worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    try:
        import cv2
        cv2.setNumThreads(0)
    except ImportError:
        pass


def setup_ddp(rank: int, world_size: int, backend: str) -> None:
    master_addr = os.environ.get("MASTER_ADDR", "localhost")
    master_port = os.environ.get("MASTER_PORT", "12355")
    print(f"[Rank {rank}] Initializing DDP: {master_addr}:{master_port} | backend={backend}", flush=True)
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    print(f"[Rank {rank}] DDP initialized.", flush=True)


def cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def reduce_weighted(local_sum: float, local_count: int, device: torch.device, backend: str) -> float:
    reduction_device = device if backend == "nccl" else torch.device("cpu")
    values = torch.tensor(
        [float(local_sum), float(local_count)], dtype=torch.float64, device=reduction_device
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    global_count = int(values[1].item())
    if global_count <= 0:
        raise RuntimeError("Distributed reduction received zero samples.")
    return float(values[0].item() / global_count)


def synchronize_model_buffers(module: nn.Module, backend: str) -> None:
    """Use rank-0 BatchNorm buffers for the common unwrapped validation model."""
    for buffer in module.buffers():
        if backend == "nccl":
            dist.broadcast(buffer, src=0)
        else:
            cpu_buffer = buffer.detach().cpu().contiguous()
            dist.broadcast(cpu_buffer, src=0)
            buffer.copy_(cpu_buffer.to(device=buffer.device, dtype=buffer.dtype))


def broadcast_rank0_status(
    error_message: str | None, backend: str, device: torch.device, operation: str
) -> None:
    status: list[Any] = [None]
    if dist.get_rank() == 0:
        status[0] = {"ok": error_message is None, "error": error_message}
    dist.broadcast_object_list(
        status,
        src=0,
        device=device if backend == "nccl" else torch.device("cpu"),
    )
    if not status[0]["ok"]:
        raise RuntimeError(f"Rank-0 {operation} failed: {status[0]['error']}")


def atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json_save(payload: Any, destination: Path) -> None:
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_binary_masks(masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert binary masks to CrossEntropyLoss targets with shape (B,H,W)."""
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(
            f"Expected masks with shape (B,H,W) or (B,1,H,W), "
            f"received {tuple(masks.shape)}."
        )
    if masks.is_floating_point():
        masks = masks.round()
    masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
    values = set(int(value) for value in torch.unique(masks).detach().cpu().tolist())
    if not values.issubset({0, 1}):
        raise ValueError(f"Expected binary GT mask values {{0,1}}, got {sorted(values)}.")
    return masks

def train_one_fold(
    rank: int,
    world_size: int,
    held_out_level: str,
    seed: int,
    backend: str,
    validated_fold: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    is_main = rank == 0
    device = torch.device(f"cuda:{rank}")
    fold_index = int(validated_fold["fold_index"])
    fold_number = int(validated_fold["fold_number"])
    fold = validated_fold["fold"]
    train_data = fold["train"]
    val_data = fold["val"]

    process_seed = set_seed(seed, rank)
    model_cfg = MODEL_CONFIGS["deeplabv3plus"]
    backbone = str(model_cfg.get("backbone", "mobilenet_v2"))
    pretrained = bool(model_cfg.get("pretrained", True))
    learning_rate = float(model_cfg.get("learning_rate", LEARNING_RATE))
    weight_decay = float(model_cfg.get("weight_decay", WEIGHT_DECAY))
    batch_size = int(model_cfg.get("batch_size", BATCH_SIZE))
    if batch_size < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Invalid DeepLabV3+ batch size, learning rate or weight decay.")

    train_dataset = CorrosionDataset(
        train_data["images"], train_data["masks"], transform=get_train_transform()
    )
    val_dataset = CorrosionDataset(
        val_data["images"], val_data["masks"], transform=get_val_transform()
    )
    test_image_count = len(fold["test"]["specimens"])

    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=int(seed),
        drop_last=False,
    )
    # Validation samples are assigned to disjoint rank-strided subsets. Unlike
    # DistributedSampler, this does not pad or repeat any validation image.
    val_indices = list(range(rank, len(val_dataset), world_size))
    val_subset = Subset(val_dataset, val_indices)

    train_generator = torch.Generator().manual_seed(process_seed)
    val_generator = torch.Generator().manual_seed(process_seed + 10_000)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=int(NUM_WORKERS),
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(NUM_WORKERS),
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=val_generator,
    )

    if is_main:
        print("\n" + "=" * 76)
        print(f"DeepLabV3+ LODO | Fold {fold_number}/5 | held-out defect level: {held_out_level}")
        print(f"Train/Val/Test images: {validated_fold['image_counts']}")
        print(f"Physical specimens: {validated_fold['base_counts']}")
        print(f"Background-only images: {validated_fold['background_counts']}")
        print(
            f"Training sampler padding occurrences/epoch: "
            f"{train_sampler.total_size - len(train_dataset)}"
        )
        print(
            f"Per-GPU batch={batch_size} | nominal global batch={batch_size * world_size} | "
            f"backbone={backbone} | ImageNet pretrained={pretrained}"
        )
        print(f"Seed={seed} | process seed={process_seed} | backend={backend} | device={device}")
        print("=" * 76, flush=True)

    model = smp.DeepLabV3Plus(
        encoder_name=backbone,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=2,
    ).to(device)
    model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(EPOCHS))

    fold_output_dir = output_dir / f"deeplabv3plus_lodo_{held_out_level}"
    if is_main:
        fold_output_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    checkpoint_path = fold_output_dir / "best.pth"
    history_path = fold_output_dir / "training_history_checked_final.csv"
    summary_path = fold_output_dir / "training_summary_checked_final.json"
    history_fields = [
        "epoch", "train_loss", "val_loss", "val_dice_corrosion_only",
        "learning_rate", "is_best", "patience_counter",
    ]
    best_val_loss = float("inf")
    best_val_dice = float("nan")
    best_epoch = 0
    patience_counter = 0
    epochs_run = 0

    history_context = history_path.open("w", newline="", encoding="utf-8") if is_main else _NullContext()
    with history_context as history_handle:
        writer = csv.DictWriter(history_handle, fieldnames=history_fields) if is_main else None
        if writer is not None:
            writer.writeheader()
            history_handle.flush()

        for epoch_index in range(int(EPOCHS)):
            epoch = epoch_index + 1
            epochs_run = epoch
            train_sampler.set_epoch(epoch_index)
            model.train()
            train_loss_sum = 0.0
            train_count = 0
            iterator = tqdm(
                train_loader,
                desc=f"LODO {held_out_level} | epoch {epoch}/{EPOCHS}",
                disable=not is_main,
                leave=False,
            )
            for images, masks in iterator:
                images = images.to(device, non_blocking=True)
                masks = prepare_binary_masks(masks, device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                if logits.ndim != 4 or logits.shape[1] != 2:
                    raise RuntimeError(f"DeepLabV3+ must return (B,2,H,W) logits; got {tuple(logits.shape)}")
                if logits.shape[-2:] != masks.shape[-2:]:
                    logits = F.interpolate(
                        logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                    )
                loss = criterion(logits, masks)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at level {held_out_level}, epoch {epoch}.")
                loss.backward()
                optimizer.step()
                batch_n = int(images.shape[0])
                train_loss_sum += float(loss.detach().item()) * batch_n
                train_count += batch_n

            avg_train_loss = reduce_weighted(train_loss_sum, train_count, device, backend)

            model.eval()
            synchronize_model_buffers(model.module, backend)
            val_loss_sum = 0.0
            val_count = 0
            val_dice_sum = 0.0
            val_dice_count = 0
            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(device, non_blocking=True)
                    masks = prepare_binary_masks(masks, device)
                    logits = model.module(images)
                    if logits.ndim != 4 or logits.shape[1] != 2:
                        raise RuntimeError(f"DeepLabV3+ must return (B,2,H,W) logits; got {tuple(logits.shape)}")
                    if logits.shape[-2:] != masks.shape[-2:]:
                        logits = F.interpolate(
                            logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                        )
                    loss = criterion(logits, masks)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite validation loss at level {held_out_level}, epoch {epoch}.")
                    batch_n = int(images.shape[0])
                    val_loss_sum += float(loss.detach().item()) * batch_n
                    val_count += batch_n
                    predictions = torch.argmax(logits, dim=1)
                    for prediction, target in zip(predictions, masks):
                        if int(target.sum().item()) > 0:
                            intersection = ((prediction == 1) & (target == 1)).sum().item()
                            denominator = (prediction == 1).sum().item() + (target == 1).sum().item()
                            val_dice_sum += 2.0 * float(intersection) / (float(denominator) + 1e-7)
                            val_dice_count += 1

            avg_val_loss = reduce_weighted(val_loss_sum, val_count, device, backend)
            avg_val_dice = reduce_weighted(val_dice_sum, val_dice_count, device, backend)
            scheduler.step()
            current_lr = float(optimizer.param_groups[0]["lr"])
            is_best = avg_val_loss < best_val_loss
            if is_best:
                best_val_loss = avg_val_loss
                best_val_dice = avg_val_dice
                best_epoch = epoch
                patience_counter = 0
                save_error = None
                if is_main:
                    try:
                        checkpoint_payload = {
                            "model": model.module.state_dict(),
                            "protocol": "LODO",
                            "model_name": "DeepLabV3+",
                            "backbone": backbone,
                            "pretrained": bool(pretrained),
                            "num_classes": 2,
                            "held_out_defect_level": held_out_level,
                            "fold_index": fold_index,
                            "fold_number": fold_number,
                            "epoch": epoch,
                            "best_val_loss": float(best_val_loss),
                            "best_val_dice": float(best_val_dice),
                            "checkpoint_selection": "lowest_sample_weighted_validation_cross_entropy_all_images",
                            "loss": "CrossEntropyLoss",
                            "optimizer": "AdamW",
                            "scheduler": "CosineAnnealingLR",
                            "seed": int(seed),
                            "process_seed_rank0": int(process_seed),
                            "world_size": int(world_size),
                            "per_gpu_batch_size": int(batch_size),
                            "learning_rate": float(learning_rate),
                            "weight_decay": float(weight_decay),
                            "train_base_ids": validated_fold["base_ids"]["train"],
                            "val_base_ids": validated_fold["base_ids"]["val"],
                            "test_base_ids": validated_fold["base_ids"]["test"],
                            "training_sampler": "DistributedSampler_with_padding_drop_last_false",
                            "training_sampler_padding_occurrences_per_epoch": int(train_sampler.total_size - len(train_dataset)),
                            "validation_sampler": "rank_strided_non_padding_unique_samples",
                            "validation_loss_and_dice_use_unique_samples": True,
                            "validation_batchnorm_buffers_synced_from_rank0": True,
                        }
                        atomic_torch_save(checkpoint_payload, checkpoint_path)
                    except Exception as exc:
                        save_error = f"{type(exc).__name__}: {exc}"
                broadcast_rank0_status(save_error, backend, device, "checkpoint save")
            else:
                patience_counter += 1

            if is_main:
                print(
                    f"LODO {held_out_level} | Epoch {epoch:03d}/{EPOCHS} | "
                    f"Train CE={avg_train_loss:.6f} | Val CE={avg_val_loss:.6f} | "
                    f"Val Dice={avg_val_dice * 100.0:.2f}% | LR={current_lr:.3e} | "
                    f"Best epoch={best_epoch}"
                )
                writer.writerow({
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_dice_corrosion_only": avg_val_dice,
                    "learning_rate": current_lr,
                    "is_best": int(is_best),
                    "patience_counter": patience_counter,
                })
                history_handle.flush()
            if patience_counter >= int(PATIENCE):
                if is_main:
                    print(f"Early stopping at epoch {epoch}; best validation loss={best_val_loss:.6f}")
                break

    dist.barrier()
    checkpoint_error = None
    if is_main and (best_epoch < 1 or not checkpoint_path.is_file()):
        checkpoint_error = f"No valid best checkpoint was created: {checkpoint_path}"
    broadcast_rank0_status(checkpoint_error, backend, device, "final checkpoint verification")

    result = {
        "protocol": "LODO",
        "fold": fold_number,
        "fold_index": fold_index,
        "held_out_defect_level": held_out_level,
        "n_train_images": len(train_dataset),
        "n_val_images": len(val_dataset),
        "n_test_images": test_image_count,
        "train_base_specimens": len(validated_fold["base_ids"]["train"]),
        "val_base_specimens": len(validated_fold["base_ids"]["val"]),
        "test_base_specimens": len(validated_fold["base_ids"]["test"]),
        "training_sampler_padding_occurrences_per_epoch": int(train_sampler.total_size - len(train_dataset)),
        "validation_sampler_padding_occurrences": 0,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "best_val_loss": float(best_val_loss),
        "best_val_dice_corrosion_only": float(best_val_dice),
        "fold_seed": int(seed),
        "checkpoint_path": str(checkpoint_path.resolve()),
    }
    summary_error = None
    if is_main:
        try:
            atomic_json_save(result, summary_path)
            print(f"Finished LODO level {held_out_level}. Checkpoint: {checkpoint_path}")
        except Exception as exc:
            summary_error = f"{type(exc).__name__}: {exc}"
    broadcast_rank0_status(summary_error, backend, device, "fold summary write")

    del model, optimizer, scheduler, train_loader, val_loader, train_sampler, val_subset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, traceback):
        return False


def ddp_worker(
    rank: int,
    world_size: int,
    selected_levels: list[str],
    seed: int,
    backend: str,
    output_dir: str,
) -> None:
    setup_ddp(rank, world_size, backend)
    try:
        validated, _, _, _ = validate_all_lodo_splits()
        results: list[dict[str, Any]] = []
        for fold_index, level in enumerate(DEFECT_LEVELS):
            if level not in selected_levels:
                continue
            fold_seed = int(seed) + fold_index * int(world_size)
            result = train_one_fold(
                rank=rank,
                world_size=world_size,
                held_out_level=level,
                seed=fold_seed,
                backend=backend,
                validated_fold=validated[level],
                output_dir=Path(output_dir),
            )
            if rank == 0:
                results.append(result)

        if rank == 0:
            root = Path(output_dir)
            summary_path = root / "training_summary_checked_final.json"
            previous: dict[str, dict[str, Any]] = {}
            if summary_path.is_file():
                try:
                    with summary_path.open("r", encoding="utf-8") as handle:
                        old = json.load(handle)
                    if isinstance(old, list):
                        previous = {
                            str(row["held_out_defect_level"]): row
                            for row in old if isinstance(row, dict) and "held_out_defect_level" in row
                        }
                except (OSError, json.JSONDecodeError, TypeError, KeyError):
                    previous = {}
            previous.update({str(row["held_out_defect_level"]): row for row in results})
            merged = [previous[level] for level in DEFECT_LEVELS if level in previous]
            atomic_json_save(merged, summary_path)
            print(f"Training summary saved: {summary_path}")
    finally:
        cleanup_ddp()


def resolve_output_dir(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def write_run_config(
    output_dir: Path,
    args: argparse.Namespace,
    validated: dict[str, dict[str, Any]],
    split_audit: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = MODEL_CONFIGS["deeplabv3plus"]
    sampler_info: dict[str, Any] = {}
    for level, item in validated.items():
        n_train = int(item["image_counts"]["train"])
        train_total = ((n_train + int(args.world_size) - 1) // int(args.world_size)) * int(args.world_size)
        sampler_info[level] = {
            "unique_train_images": n_train,
            "training_sampler_padding_occurrences_per_epoch": train_total - n_train,
            "unique_validation_images": int(item["image_counts"]["val"]),
            "validation_sampler_padding_occurrences": 0,
            "validation_sampler": "rank_strided_non_padding_unique_samples",
        }
    run_config = {
        "protocol": "LODO",
        "model": "DeepLabV3+",
        "backbone": str(model_cfg.get("backbone", "mobilenet_v2")),
        "pretrained": bool(model_cfg.get("pretrained", True)),
        "num_classes": 2,
        "loss": "CrossEntropyLoss",
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "batch_size_per_gpu": int(model_cfg.get("batch_size", BATCH_SIZE)),
        "learning_rate": float(model_cfg.get("learning_rate", LEARNING_RATE)),
        "weight_decay": float(model_cfg.get("weight_decay", WEIGHT_DECAY)),
        "epochs": int(EPOCHS),
        "early_stopping_patience": int(PATIENCE),
        "num_workers": int(NUM_WORKERS),
        "seed": int(args.seed),
        "fold_seed_schedule": "base_seed + zero_based_fold_index * world_size",
        "world_size": int(args.world_size),
        "backend": str(args.backend),
        "split_json": str(COMBINED_SPLIT_PATH.resolve()),
        "metadata_csv": str(resolve_config_file(METADATA_PATH, "metadata.csv")),
        "split_audit": split_audit,
        "selected_defect_levels_for_this_run": list(args.defect_levels),
        "checkpoint_layout": "deeplabv3plus_lodo_<defect_level>/best.pth",
        "checkpoint_selection": "lowest_sample_weighted_validation_cross_entropy_all_images",
        "validation_sampler": "rank_strided_non_padding_unique_samples",
        "distributed_sampler_padding_by_defect_level": sampler_info,
        "augmentation_config": getattr(augmentation_module, "AUGMENTATION_CONFIG", None),
        "train_transform_repr": repr(get_train_transform()),
        "validation_test_transform_repr": repr(get_val_transform()),
        "rust_percentage_used": False,
    }
    atomic_json_save(run_config, output_dir / RUN_CONFIG_FILENAME)


def parse_args() -> argparse.Namespace:
    default_backend = "gloo" if os.name == "nt" else "nccl"
    parser = argparse.ArgumentParser(
        description="Train DeepLabV3+ with DDP on the five LODO defect-level folds."
    )
    parser.add_argument("--defect-levels", nargs="+", choices=DEFECT_LEVELS, default=list(DEFECT_LEVELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default=default_backend)
    parser.add_argument("--master-port", type=int, default=12357)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing outputs for selected folds.")
    parser.add_argument("--validate-only", action="store_true", help="Run split/metadata/file checks without GPU training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_levels = list(dict.fromkeys(args.defect_levels))
    if len(selected_levels) != len(args.defect_levels):
        raise ValueError("Duplicate defect levels were supplied.")
    if int(EPOCHS) < 1 or int(PATIENCE) < 1 or int(NUM_WORKERS) < 0:
        raise ValueError("EPOCHS/PATIENCE must be >=1 and NUM_WORKERS must be >=0.")
    if "deeplabv3plus" not in MODEL_CONFIGS:
        raise KeyError("configs.MODEL_CONFIGS has no 'deeplabv3plus' entry.")
    cfg = MODEL_CONFIGS["deeplabv3plus"]
    if int(cfg.get("batch_size", BATCH_SIZE)) < 1:
        raise ValueError("DeepLabV3+ per-GPU batch size must be >=1.")
    if float(cfg.get("learning_rate", LEARNING_RATE)) <= 0 or float(cfg.get("weight_decay", WEIGHT_DECAY)) < 0:
        raise ValueError("Invalid DeepLabV3+ learning rate or weight decay.")
    if not 1 <= int(args.master_port) <= 65535:
        raise ValueError("--master-port must be in 1..65535.")

    output_dir = resolve_output_dir(args.output_dir)
    validated, metadata, metadata_path, split_audit = validate_all_lodo_splits()
    print("\nDeepLabV3+ LODO split preflight passed.")
    print(f"Project root: {BASE_DIR}")
    print(f"Metadata: {metadata_path}")
    print(f"Combined split: {COMBINED_SPLIT_PATH}")
    print(f"Metadata rows: {len(metadata)} | unique images: {metadata['specimen_id'].nunique()}")
    for level in DEFECT_LEVELS:
        item = validated[level]
        print(
            f"  held-out {level}: images={item['image_counts']} | "
            f"physical specimens={item['base_counts']} | background={item['background_counts']}"
        )

    target_dirs = [output_dir / f"deeplabv3plus_lodo_{level}" for level in selected_levels]
    existing = [
        path for folder in target_dirs
        for path in (folder / "best.pth", folder / "training_history_checked_final.csv", folder / "training_summary_checked_final.json")
        if path.exists()
    ]
    if existing and not args.overwrite and not args.validate_only:
        raise FileExistsError(
            "Existing DeepLabV3+ LODO outputs are protected. Use --overwrite to replace selected folds.\n"
            + "\n".join(str(path) for path in existing)
        )

    if args.validate_only:
        print("\nVALIDATION ONLY: no GPU training was started.")
        print(f"Output directory: {output_dir}")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this DDP trainer requires CUDA GPUs.")
    if int(args.world_size) < 2 or torch.cuda.device_count() < int(args.world_size):
        raise RuntimeError(
            f"Requested world_size={args.world_size}; visible CUDA devices={torch.cuda.device_count()}."
        )
    if args.backend == "nccl" and os.name == "nt":
        raise RuntimeError("NCCL is unavailable in native Windows PyTorch; use --backend gloo.")

    write_run_config(output_dir, args, validated, split_audit)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.master_port)
    batch_size = int(cfg.get("batch_size", BATCH_SIZE))
    print(
        f"Starting DeepLabV3+ LODO DDP | levels={selected_levels} | world_size={args.world_size} "
        f"| backend={args.backend} | port={args.master_port} | per-GPU batch={batch_size} "
        f"| nominal global batch={batch_size * int(args.world_size)}"
    )
    mp.spawn(
        ddp_worker,
        args=(int(args.world_size), selected_levels, int(args.seed), args.backend, str(output_dir)),
        nprocs=int(args.world_size),
        join=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()

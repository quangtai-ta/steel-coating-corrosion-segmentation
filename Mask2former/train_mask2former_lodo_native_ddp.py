"""Train native Mask2Former (Swin-Tiny) on five LODO folds using DDP.

LODO protocol
-------------
- Five held-out defect levels: 0.03, 0.1, 0.3, 1 and 3.
- Each fold contains the full 526-image partition (train/val/test).
- Physical-specimen allocation: 12 train / 4 validation / 4 test.
- Test: one specimen per coating at the held-out defect level.
- Validation: one specimen per coating, covering the four non-held-out levels.
- Train: three specimens per coating; the held-out defect level is absent.
- All images of a physical specimen, including its mapped background-only image,
  remain in the same partition.
- The native Mask2Former set-prediction loss is used. The no-object query class
  is handled internally and is not a pixel-level semantic class.
- Test images are audited but never loaded into training/validation datasets.
- rust_percentage is not required or read.

DDP note
--------
The native Mask2Former criterion performs distributed target-count
normalization. Validation therefore uses DistributedSampler with padding so
all ranks execute the same number of forward/criterion collectives. This is
intentional and follows the established native CV/LOCO trainers.

Default output:
    <SAVE_DIR>/mask2former_lodo_native_checked_final/
        mask2former_lodo_<defect_level>/best.pth

Examples (native Windows, four GPUs):
    python train_mask2former_lodo_native_ddp_checked_final.py --validate-only
    python train_mask2former_lodo_native_ddp_checked_final.py --world-size 4 --backend gloo
    python train_mask2former_lodo_native_ddp_checked_final.py --defect-levels 0.03 0.1 --world-size 4 --backend gloo
"""
from __future__ import annotations

import argparse
import csv
import json
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import random
import re
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import Mask2FormerForUniversalSegmentation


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
    BATCH_SIZE, EPOCHS, NUM_WORKERS, LEARNING_RATE, WEIGHT_DECAY,
    PATIENCE, METADATA_PATH, SAVE_DIR, MODEL_CONFIGS,
)
from shared_utils import augmentation as augmentation_module  # noqa: E402
from shared_utils.augmentation import get_train_transform, get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402
from mask2former_native_utils import (  # noqa: E402
    TRAINING_OBJECTIVE,
    calculate_binary_segmentation_metrics,
    enable_torch_ddp_loss_normalization,
    mask2former_semantic_scores,
    prepare_binary_masks,
    prepare_mask2former_targets,
)


COATINGS = ("1F", "2U", "3S", "4C")
DEFECT_LEVELS = ("0.03", "0.1", "0.3", "1", "3")
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_CORROSION_IMAGES = 506
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_BASE_SPECIMENS = 20
EXPECTED_BASE_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 4, "test": 4}
PARTS = ("train", "val", "test")
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "lodo_splits"
COMBINED_SPLIT_PATH = SPLIT_DIR / "lodo_splits.json"
DEFAULT_OUTPUT_DIR = Path(SAVE_DIR) / "mask2former_lodo_native_checked_final"
RUN_CONFIG_FILENAME = "mask2former_lodo_native_checked_final_run_config.json"
BACKGROUND_SUFFIX_TO_LEVEL = {"A": "0.03", "B": "0.1", "C": "0.3", "D": "1", "E": "3"}
BACKGROUND_PATTERN = re.compile(r"^(1F|2U|3S|4C)-0-0-([A-E])$")


def resolve_config_file(value: Any, label: str) -> Path:
    path = Path(str(value)).expanduser()
    candidates = (path,) if path.is_absolute() else (Path.cwd() / path, BASE_DIR / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {label} {str(value)!r}. Checked: " + "; ".join(str(p) for p in candidates)
    )


def resolve_data_file(value: Any, label: str, cache: dict[str, str]) -> str:
    raw = str(value).strip()
    if not raw:
        raise ValueError(f"Empty path found for {label}.")
    if raw in cache:
        return cache[raw]
    path = Path(raw).expanduser()
    candidates = (path,) if path.is_absolute() else (DATASET_DIR / path, BASE_DIR / path, Path.cwd() / path)
    for candidate in candidates:
        if candidate.is_file():
            resolved = str(candidate.resolve())
            cache[raw] = resolved
            return resolved
    raise FileNotFoundError(f"Missing {label}: {raw!r}. Checked: " + "; ".join(str(p) for p in candidates))


def basename(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def normalize_id(value: Any) -> str:
    name = str(value).strip().replace("\\", "/").split("/")[-1]
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        if name.lower().endswith(ext):
            return name[:-len(ext)]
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

    # Optional descriptive columns are cross-checked against the authoritative
    # specimen ID. Background-control rows retain defect_level=0 in metadata.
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
            f"Metadata specimens mismatch. Missing={sorted(expected_bases - actual_bases)}, "
            f"unexpected={sorted(actual_bases - expected_bases)}"
        )
    n_bg = int(metadata["is_background"].sum())
    n_corrosion = len(metadata) - n_bg
    if n_bg != EXPECTED_BACKGROUND_IMAGES or n_corrosion != EXPECTED_CORROSION_IMAGES:
        raise ValueError(
            f"Expected 506 corrosion + 20 background images; observed {n_corrosion} + {n_bg}."
        )
    bg_by_base = metadata.loc[metadata["is_background"]].groupby("base_id").size().to_dict()
    if set(bg_by_base) != expected_bases or any(int(v) != 1 for v in bg_by_base.values()):
        raise ValueError("Each of the 20 physical specimens must map to exactly one background-only image.")
    return metadata, metadata_path


def ordered_metadata_rows(metadata_index: pd.DataFrame, section: dict[str, Any], label: str) -> pd.DataFrame:
    ids = [str(x).strip() for x in section.get("specimens", [])]
    if not ids:
        raise ValueError(f"{label}: specimen list is empty.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label}: duplicate image-level specimen IDs.")
    missing = [x for x in ids if x not in metadata_index.index]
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
                    f"JSON={split_path!r}, metadata={metadata_path!r}"
                )
    return rows


def validate_one_fold(
    fold: dict[str, Any], fold_index: int, held_out_level: str,
    metadata: pd.DataFrame, metadata_index: pd.DataFrame, path_cache: dict[str, str],
) -> dict[str, Any]:
    label = f"LODO fold {fold_index + 1} (held-out level {held_out_level})"
    if not isinstance(fold, dict) or int(fold.get("fold", -1)) != fold_index:
        raise ValueError(f"{label}: incorrect zero-based fold field.")

    base_sets: dict[str, set[str]] = {}
    id_sets: dict[str, set[str]] = {}
    image_counts: dict[str, int] = {}
    bg_counts: dict[str, int] = {}
    normalized = dict(fold)
    rows_by_part: dict[str, pd.DataFrame] = {}
    for part in PARTS:
        section = fold.get(part)
        if not isinstance(section, dict):
            raise ValueError(f"{label}: missing {part} section.")
        for key in ("base_ids", "specimens", "images", "masks"):
            if not isinstance(section.get(key), list):
                raise ValueError(f"{label}/{part}: {key} must be a list.")
        ids = [str(x).strip() for x in section["specimens"]]
        images = [str(x).strip() for x in section["images"]]
        masks = [str(x).strip() for x in section["masks"]]
        bases_list = [str(x).strip() for x in section["base_ids"]]
        if not ids or not (len(ids) == len(images) == len(masks)):
            raise ValueError(f"{label}/{part}: specimens/images/masks are empty or misaligned.")
        if len(set(ids)) != len(ids) or len({basename(x) for x in images}) != len(images) or len({basename(x) for x in masks}) != len(masks):
            raise ValueError(f"{label}/{part}: duplicate specimen IDs or file basenames.")
        if len(bases_list) != len(set(bases_list)):
            raise ValueError(f"{label}/{part}: duplicate base_ids.")
        derived = {get_base_id(x) for x in ids}
        if derived != set(bases_list):
            raise ValueError(f"{label}/{part}: base_ids do not match image-level specimen IDs.")
        if len(derived) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(f"{label}/{part}: expected {EXPECTED_BASE_COUNTS[part]} base specimens, found {len(derived)}.")

        rows = ordered_metadata_rows(metadata_index, section, f"{label}/{part}")
        resolved_images, resolved_masks = [], []
        for specimen_id, image_value, mask_value, (_, row) in zip(ids, images, masks, rows.iterrows()):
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

        clean_count = sum(is_background_id(x) for x in ids)
        if clean_count != EXPECTED_BACKGROUND_COUNTS[part]:
            raise ValueError(f"{label}/{part}: expected {EXPECTED_BACKGROUND_COUNTS[part]} background-only images, found {clean_count}.")
        bg_bases = {get_base_id(x) for x in ids if is_background_id(x)}
        if bg_bases != derived:
            raise ValueError(f"{label}/{part}: background-only images do not map one-to-one to the partition's base specimens.")

        base_sets[part] = derived
        id_sets[part] = set(ids)
        image_counts[part] = len(ids)
        bg_counts[part] = int(clean_count)
        rows_by_part[part] = rows
        section_normalized = dict(section)
        section_normalized.update({"base_ids": sorted(derived), "specimens": ids, "images": resolved_images, "masks": resolved_masks})
        normalized[part] = section_normalized

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if base_sets[left] & base_sets[right] or id_sets[left] & id_sets[right]:
            raise ValueError(f"{label}: specimen/image leakage between {left} and {right}.")

    metadata_bases = set(metadata["base_id"].unique())
    metadata_ids = set(metadata["specimen_id"].tolist())
    if set.union(*base_sets.values()) != metadata_bases or set.union(*id_sets.values()) != metadata_ids:
        raise ValueError(f"{label}: train/val/test do not partition all metadata specimens/images.")
    if sum(image_counts.values()) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{label}: expected 526 images across partitions, found {sum(image_counts.values())}.")

    expected_test_bases = {f"{coating}-{held_out_level}" for coating in COATINGS}
    if base_sets["test"] != expected_test_bases:
        raise ValueError(f"{label}: test bases differ from {sorted(expected_test_bases)}; found {sorted(base_sets['test'])}.")
    train_per_coating = Counter(split_base_id(x)[0] for x in base_sets["train"])
    val_per_coating = Counter(split_base_id(x)[0] for x in base_sets["val"])
    test_per_coating = Counter(split_base_id(x)[0] for x in base_sets["test"])
    if train_per_coating != Counter({x: 3 for x in COATINGS}):
        raise ValueError(f"{label}: expected 3 train specimens/coating, found {dict(train_per_coating)}.")
    if val_per_coating != Counter({x: 1 for x in COATINGS}):
        raise ValueError(f"{label}: expected 1 validation specimen/coating, found {dict(val_per_coating)}.")
    if test_per_coating != Counter({x: 1 for x in COATINGS}):
        raise ValueError(f"{label}: expected 1 test specimen/coating, found {dict(test_per_coating)}.")
    val_levels = {split_base_id(x)[1] for x in base_sets["val"]}
    if val_levels != (set(DEFECT_LEVELS) - {held_out_level}):
        raise ValueError(f"{label}: validation must represent each non-held-out defect level exactly once.")
    if any(split_base_id(x)[1] == held_out_level for x in base_sets["train"] | base_sets["val"]):
        raise ValueError(f"{label}: held-out defect level leaked into train/validation.")

    return {
        "fold_index": fold_index,
        "held_out_defect_level": held_out_level,
        "fold": normalized,
        "image_counts": image_counts,
        "base_counts": {part: len(base_sets[part]) for part in PARTS},
        "background_counts": bg_counts,
        "base_ids": {part: sorted(base_sets[part]) for part in PARTS},
        "validation_base_ids": sorted(base_sets["val"]),
        "test_base_ids": sorted(base_sets["test"]),
        "test_image_ids": sorted(id_sets["test"]),
    }


def validate_all_lodo_splits() -> tuple[dict[str, dict[str, Any]], pd.DataFrame, Path, dict[str, Any]]:
    metadata, metadata_path = load_metadata()
    if not COMBINED_SPLIT_PATH.is_file():
        raise FileNotFoundError(f"LODO split JSON not found: {COMBINED_SPLIT_PATH}. Run create_lodo_splits.py first.")
    with COMBINED_SPLIT_PATH.open("r", encoding="utf-8") as handle:
        folds = json.load(handle)
    if not isinstance(folds, list) or len(folds) != len(DEFECT_LEVELS):
        raise ValueError(f"Expected exactly five folds in {COMBINED_SPLIT_PATH}.")

    metadata_index = metadata.set_index("specimen_id", drop=False)
    path_cache: dict[str, str] = {}
    validated: dict[str, dict[str, Any]] = {}
    all_test_ids: list[str] = []
    all_test_bases: list[str] = []
    val_levels_by_coating = {coating: [] for coating in COATINGS}
    summaries = []
    for index, level in enumerate(DEFECT_LEVELS):
        item = validate_one_fold(folds[index], index, level, metadata, metadata_index, path_cache)
        validated[level] = item
        all_test_ids.extend(item["test_image_ids"])
        all_test_bases.extend(item["test_base_ids"])
        for base in item["validation_base_ids"]:
            coating, val_level = split_base_id(base)
            val_levels_by_coating[coating].append(val_level)
        summaries.append({
            "fold": index + 1, "held_out_defect_level": level,
            "image_counts": item["image_counts"], "base_counts": item["base_counts"],
            "background_counts": item["background_counts"],
            "train_base_ids": item["base_ids"]["train"],
            "val_base_ids": item["base_ids"]["val"],
            "test_base_ids": item["base_ids"]["test"],
        })

    if len(all_test_ids) != EXPECTED_TOTAL_IMAGES or set(all_test_ids) != set(metadata["specimen_id"]):
        raise ValueError("The five LODO test folds must cover all 526 image IDs exactly once.")
    if len(all_test_bases) != EXPECTED_BASE_SPECIMENS or len(set(all_test_bases)) != EXPECTED_BASE_SPECIMENS:
        raise ValueError("The five LODO test folds must cover all 20 physical specimens exactly once.")
    for coating, levels in val_levels_by_coating.items():
        if len(levels) != 5 or set(levels) != set(DEFECT_LEVELS):
            raise ValueError(f"Validation schedule is unbalanced for {coating}: {levels}")

    summary = {
        "total_images": len(metadata), "corrosion_containing_images": EXPECTED_CORROSION_IMAGES,
        "background_only_images": EXPECTED_BACKGROUND_IMAGES, "physical_specimens": EXPECTED_BASE_SPECIMENS,
        "test_images_across_folds": len(all_test_ids), "test_images_unique_across_folds": len(set(all_test_ids)),
        "validation_defect_levels_by_coating": val_levels_by_coating, "folds": summaries,
    }
    return validated, metadata, metadata_path, summary


def reduce_weighted(local_sum: float, local_count: int, device: torch.device, backend: str) -> float:
    reduction_device = device if backend == "nccl" else torch.device("cpu")
    values = torch.tensor([float(local_sum), float(local_count)], dtype=torch.float64, device=reduction_device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return float((values[0] / values[1].clamp(min=1.0)).item())


def synchronize_model_buffers(module: nn.Module, backend: str) -> None:
    for buffer in module.buffers():
        if backend == "nccl":
            dist.broadcast(buffer, src=0)
        else:
            cpu_value = buffer.detach().cpu()
            dist.broadcast(cpu_value, src=0)
            buffer.copy_(cpu_value.to(device=buffer.device, dtype=buffer.dtype))


def atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp_rank0_{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def train_one_fold(
    rank: int, world_size: int, held_out_level: str, seed: int, backend: str,
    validated_split: dict[str, Any], output_dir: Path,
) -> dict[str, Any]:
    is_main = rank == 0
    device = torch.device(f"cuda:{rank}")
    fold_data = validated_split["fold"]
    fold_index = int(validated_split["fold_index"])
    fold_number = fold_index + 1
    process_seed = set_seed(seed, rank)

    model_cfg = MODEL_CONFIGS["mask2former"]
    model_name = str(model_cfg.get("model_name", "facebook/mask2former-swin-tiny-coco-panoptic"))
    local_files_only = bool(model_cfg.get("local_files_only", True))
    learning_rate = float(model_cfg.get("learning_rate", LEARNING_RATE))
    weight_decay = float(model_cfg.get("weight_decay", WEIGHT_DECAY))
    batch_size = int(model_cfg.get("batch_size", BATCH_SIZE))
    if batch_size < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Invalid Mask2Former batch size, learning rate or weight decay.")

    train_data, val_data, test_data = fold_data["train"], fold_data["val"], fold_data["test"]
    train_dataset = CorrosionDataset(train_data["images"], train_data["masks"], transform=get_train_transform())
    val_dataset = CorrosionDataset(val_data["images"], val_data["masks"], transform=get_val_transform())

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank,
                                       shuffle=True, seed=seed, drop_last=False)
    # Native criterion uses distributed target-count normalization. Padding
    # keeps the number of validation forward/criterion collectives equal on ranks.
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank,
                                     shuffle=False, seed=seed, drop_last=False)
    train_generator = torch.Generator().manual_seed(seed + rank)
    val_generator = torch.Generator().manual_seed(seed + 10_000 + rank)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler,
        num_workers=int(NUM_WORKERS), pin_memory=True, drop_last=False,
        worker_init_fn=worker_init_fn, generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, sampler=val_sampler,
        num_workers=int(NUM_WORKERS), pin_memory=True, drop_last=False,
        worker_init_fn=worker_init_fn, generator=val_generator,
    )
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError("Train or validation DataLoader is empty.")

    if is_main:
        print("\n" + "=" * 76)
        print(f"Native Mask2Former | LODO fold {fold_number} | held-out defect level {held_out_level}")
        print("=" * 76)
        print(f"Images train/val/test: {len(train_dataset)}/{len(val_dataset)}/{len(test_data['images'])}")
        print(f"Physical specimens train/val/test: {validated_split['base_counts']}")
        print(f"Background-only train/val/test: {validated_split['background_counts']}")
        print(f"Validation sampler padding: {val_sampler.total_size - len(val_dataset)} image occurrence(s)")
        print(f"Model: {model_name} | local_files_only={local_files_only}")
        print(f"Native objective: {TRAINING_OBJECTIVE}")
        print(f"Batch/GPU={batch_size} | nominal global batch={batch_size * world_size}")
        print(f"Fold seed={seed} | process seed(rank {rank})={process_seed} | backend={backend}", flush=True)

    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_name, num_labels=2, ignore_mismatched_sizes=True, local_files_only=local_files_only,
    ).to(device)
    if int(model.config.num_labels) != 2:
        raise RuntimeError(f"Expected Mask2Former num_labels=2, got {model.config.num_labels}.")
    enable_torch_ddp_loss_normalization(model, world_size)
    model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=False)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(EPOCHS))

    fold_output_dir = output_dir / f"mask2former_lodo_{held_out_level}"
    if is_main:
        fold_output_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    checkpoint_path = fold_output_dir / "best.pth"
    history_path = fold_output_dir / "training_history_checked_final.csv"
    summary_path = fold_output_dir / "training_summary_checked_final.json"
    history_fields = ["epoch", "train_loss", "val_loss", "val_dice_corrosion_only", "learning_rate", "is_best", "patience_counter"]
    best_val_loss = float("inf")
    best_val_dice = float("nan")
    best_epoch = 0
    patience_counter = 0
    history_rows: list[dict[str, Any]] = []
    epochs_run = 0

    history_context = history_path.open("w", newline="", encoding="utf-8") if is_main else nullcontext(None)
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
            iterator = tqdm(train_loader, desc=f"LODO {held_out_level} | epoch {epoch}/{EPOCHS}",
                            disable=not is_main, leave=False)
            for images, masks in iterator:
                images = images.to(device, non_blocking=True)
                masks = prepare_binary_masks(masks.to(device, non_blocking=True))
                mask_labels, class_labels = prepare_mask2former_targets(masks)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(pixel_values=images, mask_labels=mask_labels, class_labels=class_labels)
                loss = outputs.loss
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite/None native Mask2Former loss at LODO {held_out_level}, epoch {epoch}.")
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
            validation_seed = int(seed) + 1_000_000
            with torch.random.fork_rng(devices=[rank], enabled=True):
                torch.manual_seed(validation_seed)
                torch.cuda.manual_seed(validation_seed)
                with torch.no_grad():
                    for images, masks in val_loader:
                        images = images.to(device, non_blocking=True)
                        masks = prepare_binary_masks(masks.to(device, non_blocking=True))
                        mask_labels, class_labels = prepare_mask2former_targets(masks)
                        outputs = model.module(pixel_values=images, mask_labels=mask_labels, class_labels=class_labels)
                        val_loss = outputs.loss
                        if val_loss is None or not torch.isfinite(val_loss):
                            raise RuntimeError(f"Non-finite/None validation loss at LODO {held_out_level}, epoch {epoch}.")
                        batch_n = int(images.shape[0])
                        val_loss_sum += float(val_loss.item()) * batch_n
                        val_count += batch_n
                        scores = mask2former_semantic_scores(outputs, target_size=tuple(masks.shape[-2:]))
                        predictions = scores.argmax(dim=1)
                        for prediction, target in zip(predictions, masks):
                            if int(target.sum().item()) > 0:
                                values = calculate_binary_segmentation_metrics(prediction, target)
                                val_dice_sum += float(values["dice"])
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
                if is_main:
                    checkpoint_payload = {
                        "model": model.module.state_dict(),
                        "training_objective": TRAINING_OBJECTIVE,
                        "num_semantic_classes": 2,
                        "loss_description": "Hugging Face Mask2Former native set-prediction loss (class, mask, Dice)",
                        "protocol": "LODO",
                        "held_out_defect_level": held_out_level,
                        "fold_index": fold_index,
                        "fold": fold_number,
                        "epoch": epoch,
                        "best_val_loss": float(best_val_loss),
                        "best_val_dice": float(best_val_dice),
                        "model_name": model_name,
                        "seed": int(seed),
                        "world_size": int(world_size),
                        "per_gpu_batch_size": int(batch_size),
                        "learning_rate": float(learning_rate),
                        "weight_decay": float(weight_decay),
                        "checkpoint_selection": "lowest_sample_weighted_validation_native_loss_all_images",
                        "train_base_ids": validated_split["base_ids"]["train"],
                        "val_base_ids": validated_split["base_ids"]["val"],
                        "test_base_ids": validated_split["base_ids"]["test"],
                        "validation_sampler": "DistributedSampler_with_padding_for_native_distributed_criterion",
                        "training_sampler_padding_occurrences_per_epoch": int(train_sampler.total_size - len(train_dataset)),
                        "validation_sampler_padding": int(val_sampler.total_size - len(val_dataset)),
                        "validation_sampler_total_occurrences": int(val_sampler.total_size),
                        "validation_loss_and_dice_include_padded_occurrences": True,
                    }
                    atomic_torch_save(checkpoint_payload, checkpoint_path)
            else:
                patience_counter += 1

            if is_main:
                print(
                    f"LODO {held_out_level} | Epoch {epoch:03d}/{EPOCHS} | "
                    f"Train loss={avg_train_loss:.6f} | Val loss={avg_val_loss:.6f} | "
                    f"Val Dice={avg_val_dice * 100.0:.2f}% | LR={current_lr:.3e}"
                )
                row = {
                    "epoch": epoch, "train_loss": avg_train_loss, "val_loss": avg_val_loss,
                    "val_dice_corrosion_only": avg_val_dice, "learning_rate": current_lr,
                    "is_best": int(is_best), "patience_counter": patience_counter,
                }
                history_rows.append(row)
                writer.writerow(row)
                history_handle.flush()
            if patience_counter >= int(PATIENCE):
                if is_main:
                    print(f"Early stopping at epoch {epoch}; best validation loss={best_val_loss:.6f}")
                break

    dist.barrier()
    if is_main and not checkpoint_path.is_file():
        raise RuntimeError(f"No best checkpoint was created: {checkpoint_path}")

    result = {
        "protocol": "LODO", "fold": fold_number, "fold_index": fold_index,
        "held_out_defect_level": held_out_level,
        "n_train_images": len(train_dataset), "n_val_images": len(val_dataset),
        "n_test_images": len(test_data["images"]),
        "training_sampler_padding_occurrences_per_epoch": int(train_sampler.total_size - len(train_dataset)),
        "validation_sampler_padding_occurrences": int(val_sampler.total_size - len(val_dataset)),
        "validation_sampler_total_occurrences": int(val_sampler.total_size),
        "validation_loss_and_dice_include_padded_occurrences": True,
        "train_base_specimens": len(validated_split["base_ids"]["train"]),
        "val_base_specimens": len(validated_split["base_ids"]["val"]),
        "test_base_specimens": len(validated_split["base_ids"]["test"]),
        "best_epoch": best_epoch, "epochs_run": epochs_run,
        "best_val_loss": float(best_val_loss),
        "best_val_dice_corrosion_only": float(best_val_dice),
        "fold_seed": int(seed), "training_objective": TRAINING_OBJECTIVE,
        "checkpoint_path": str(checkpoint_path.resolve()),
    }
    if is_main:
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"Finished LODO defect level {held_out_level}. Checkpoint: {checkpoint_path}")

    del model, optimizer, scheduler, train_loader, val_loader, train_sampler, val_sampler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result



def ddp_worker(rank: int, world_size: int, selected_levels: list[str], seed: int, backend: str, output_dir: str) -> None:
    setup_ddp(rank, world_size, backend)
    try:
        validated_splits, _, _, _ = validate_all_lodo_splits()
        results = []
        for fold_index, level in enumerate(DEFECT_LEVELS):
            if level not in selected_levels:
                continue
            fold_seed = int(seed) + fold_index * int(world_size)
            result = train_one_fold(
                rank=rank, world_size=world_size, held_out_level=level, seed=fold_seed,
                backend=backend, validated_split=validated_splits[level], output_dir=Path(output_dir),
            )
            if rank == 0:
                results.append(result)
        if rank == 0:
            root = Path(output_dir)
            root.mkdir(parents=True, exist_ok=True)
            summary_path = root / "training_summary_checked_final.json"
            previous: dict[str, dict[str, Any]] = {}
            if summary_path.is_file():
                try:
                    with summary_path.open("r", encoding="utf-8") as handle:
                        old = json.load(handle)
                    if isinstance(old, list):
                        previous = {str(row["held_out_defect_level"]): row for row in old if "held_out_defect_level" in row}
                except (OSError, json.JSONDecodeError, TypeError, KeyError):
                    previous = {}
            previous.update({str(row["held_out_defect_level"]): row for row in results})
            merged = [previous[level] for level in DEFECT_LEVELS if level in previous]
            with summary_path.open("w", encoding="utf-8") as handle:
                json.dump(merged, handle, indent=2, ensure_ascii=False, allow_nan=False)
            print(f"Training summary saved: {summary_path}")
    finally:
        cleanup_ddp()


def parse_args() -> argparse.Namespace:
    default_backend = "gloo" if os.name == "nt" else "nccl"
    parser = argparse.ArgumentParser(description="Train native Mask2Former with DDP on five LODO folds.")
    parser.add_argument("--defect-levels", nargs="+", choices=DEFECT_LEVELS, default=list(DEFECT_LEVELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default=default_backend)
    parser.add_argument("--master-port", type=int, default=12355)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing outputs for selected folds.")
    parser.add_argument("--validate-only", action="store_true", help="Run metadata/split/file checks without starting DDP training.")
    return parser.parse_args()


def write_run_config(output_dir: Path, args: argparse.Namespace, validated: dict[str, dict[str, Any]], split_summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = MODEL_CONFIGS["mask2former"]
    validation_padding = {}
    for level, item in validated.items():
        n_val = int(item["image_counts"]["val"])
        padded_total = ((n_val + int(args.world_size) - 1) // int(args.world_size)) * int(args.world_size)
        n_train = int(item["image_counts"]["train"])
        train_padded_total = ((n_train + int(args.world_size) - 1) // int(args.world_size)) * int(args.world_size)
        validation_padding[level] = {
            "unique_train_images": n_train,
            "training_sampler_padding_occurrences_per_epoch": train_padded_total - n_train,
            "unique_validation_images": n_val,
            "validation_sampler_padding_occurrences": padded_total - n_val,
            "total_validation_occurrences_across_ranks": padded_total,
        }
    run_config = {
        "protocol": "LODO", "model": "Mask2Former native Swin-Tiny",
        "training_objective": TRAINING_OBJECTIVE,
        "model_name": str(model_cfg.get("model_name", "facebook/mask2former-swin-tiny-coco-panoptic")),
        "local_files_only": bool(model_cfg.get("local_files_only", True)),
        "batch_size_per_gpu": int(model_cfg.get("batch_size", BATCH_SIZE)),
        "learning_rate": float(model_cfg.get("learning_rate", LEARNING_RATE)),
        "weight_decay": float(model_cfg.get("weight_decay", WEIGHT_DECAY)),
        "epochs": int(EPOCHS), "early_stopping_patience": int(PATIENCE),
        "num_workers": int(NUM_WORKERS), "seed": int(args.seed),
        "world_size": int(args.world_size), "backend": args.backend,
        "split_json": str(COMBINED_SPLIT_PATH.resolve()),
        "metadata_csv": str(resolve_config_file(METADATA_PATH, "metadata.csv")),
        "split_summary": split_summary,
        "fold_seed_schedule": "base_seed + zero_based_fold_index * world_size",
        "selected_defect_levels_for_this_run": list(args.defect_levels),
        "checkpoint_layout": "mask2former_lodo_<defect_level>/best.pth",
        "augmentation_config": getattr(augmentation_module, "AUGMENTATION_CONFIG", None),
        "train_transform_repr": repr(get_train_transform()),
        "validation_test_transform_repr": repr(get_val_transform()),
        "validation_sampler": "DistributedSampler with padding to equalize native criterion collectives",
        "distributed_sampler_padding_by_defect_level": validation_padding,
        "validation_padding_effect": (
            "Padded repeated occurrences contribute to validation native loss and validation Dice; "
            "the number of padded occurrences is recorded per fold."
        ),
        "checkpoint_selection": "lowest_sample_weighted_validation_native_loss_all_images",
        "checkpoint_selection_description": (
            "Lowest sample-weighted native validation loss over all validation occurrences, "
            "including DistributedSampler padding duplicates."
        ),
        "rust_percentage_used": False,
    }
    path = output_dir / RUN_CONFIG_FILENAME
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(temp, path)


def main() -> None:
    args = parse_args()
    selected_levels = list(dict.fromkeys(args.defect_levels))
    if len(selected_levels) != len(args.defect_levels):
        raise ValueError("Duplicate defect levels were supplied.")
    if int(EPOCHS) < 1 or int(PATIENCE) < 1 or int(NUM_WORKERS) < 0:
        raise ValueError("EPOCHS/PATIENCE must be >=1 and NUM_WORKERS must be >=0.")
    if "mask2former" not in MODEL_CONFIGS:
        raise KeyError("configs.MODEL_CONFIGS has no 'mask2former' entry.")
    cfg = MODEL_CONFIGS["mask2former"]
    if int(cfg.get("batch_size", BATCH_SIZE)) < 1:
        raise ValueError("Mask2Former per-GPU batch size must be >=1.")
    if float(cfg.get("learning_rate", LEARNING_RATE)) <= 0 or float(cfg.get("weight_decay", WEIGHT_DECAY)) < 0:
        raise ValueError("Invalid Mask2Former learning rate or weight decay.")

    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = (BASE_DIR / output_dir).resolve()
    else:
        output_dir = output_dir.resolve()

    validated, metadata, metadata_path, split_summary = validate_all_lodo_splits()
    print(f"LODO preflight passed: {len(metadata)} metadata rows; five test folds partition all 526 images.")
    for level in DEFECT_LEVELS:
        item = validated[level]
        print(f"  held-out {level}: images={item['image_counts']} | base={item['base_counts']} | background={item['background_counts']}")

    targets = [output_dir / f"mask2former_lodo_{level}" for level in selected_levels]
    existing = [path for folder in targets for path in (folder / "best.pth", folder / "training_history_checked_final.csv", folder / "training_summary_checked_final.json") if path.exists()]
    if existing and not args.overwrite and not args.validate_only:
        raise FileExistsError(
            "Existing LODO outputs are protected. Use --overwrite to replace selected folds.\n"
            + "\n".join(str(path) for path in existing)
        )

    if args.validate_only:
        print("\nVALIDATION ONLY: no GPU training was started.")
        print(f"Combined split: {COMBINED_SPLIT_PATH}")
        print(f"Metadata: {metadata_path}")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this DDP trainer requires CUDA GPUs.")
    if args.world_size < 2 or torch.cuda.device_count() < args.world_size:
        raise RuntimeError(f"Requested world_size={args.world_size}; visible CUDA devices={torch.cuda.device_count()}.")
    if args.backend == "nccl" and os.name == "nt":
        raise RuntimeError("NCCL is unavailable in native Windows PyTorch; use --backend gloo.")
    if not 1 <= args.master_port <= 65535:
        raise ValueError("--master-port must be in 1..65535.")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_run_config(output_dir, args, validated, split_summary)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.master_port)
    print(
        f"Starting native Mask2Former LODO DDP | levels={selected_levels} | world_size={args.world_size} "
        f"| backend={args.backend} | port={args.master_port}"
    )
    mp.spawn(
        ddp_worker,
        args=(args.world_size, selected_levels, args.seed, args.backend, str(output_dir)),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()

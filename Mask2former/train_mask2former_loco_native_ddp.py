"""Train native Mask2Former (Swin-Tiny) with DDP on the four LOCO splits.

Uses Hugging Face Mask2Former's native set-prediction loss with semantic
mask_labels/class_labels. The no-object query class is handled internally and
is not treated as a pixel-level class.

Dataset protocol:
- Every LOCO JSON contains 526 images across train/val/test.
- All 526 images, including 20 background-only images, are retained.
- Test images are never used for training or model selection.
- Physical base specimens must be disjoint across train/val/test.
- DistributedSampler may pad a few training samples to equalize ranks;
  DataLoader drop_last=False prevents dropping each rank's final partial batch.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from transformers import Mask2FormerForUniversalSegmentation
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm


def find_project_root() -> Path:
    """Support placing this script in the project root or a child script folder."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "shared_utils").is_dir() and (candidate / "configs").exists():
            return candidate
    return here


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
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "loco_splits"
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_BASE_COUNTS = {"train": 12, "val": 3, "test": 5}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 3, "test": 5}
BACKGROUND_SUFFIX_TO_LEVEL = {
    "A": "0.03",
    "B": "0.1",
    "C": "0.3",
    "D": "1",
    "E": "3",
}


def set_seed(seed: int, rank: int = 0) -> None:
    """Set per-rank seeds. DDP synchronizes the initial model parameters."""
    process_seed = int(seed) + int(rank)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    """Initialize DDP in the same order as the user's successful 5-fold script."""
    # MASTER_ADDR/PORT are configured by the parent process before mp.spawn().
    # Keep the known-working order from train_unetplusplus_ddp(4).py:
    # initialize the Gloo process group first, then select the rank's CUDA device.
    master_addr = os.environ.get("MASTER_ADDR", "localhost")
    master_port = os.environ.get("MASTER_PORT", "12355")
    print(
        f"[Rank {rank}] Initializing DDP: {master_addr}:{master_port} "
        f"| backend={backend}",
        flush=True,
    )
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    print(f"[Rank {rank}] DDP initialized successfully.", flush=True)


def cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def get_base_id(specimen_id: str) -> str:
    """Map an image-level specimen ID to its physical base specimen ID."""
    parts = str(specimen_id).strip().split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse specimen_id: {specimen_id!r}")

    coating, defect_level = parts[0], parts[1]
    if defect_level == "0":
        if len(parts) < 4:
            raise ValueError(f"Background ID has no mapping suffix: {specimen_id!r}")
        suffix = parts[3]
        if suffix not in BACKGROUND_SUFFIX_TO_LEVEL:
            raise ValueError(
                f"Unknown background suffix {suffix!r} in {specimen_id!r}"
            )
        defect_level = BACKGROUND_SUFFIX_TO_LEVEL[suffix]

    return f"{coating}-{defect_level}"


def _basename(path_value: Any) -> str:
    return str(path_value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _resolve_dataset_path(path_value: Any) -> Path:
    path = Path(str(path_value).strip())
    return path if path.is_absolute() else DATASET_DIR / path


def load_and_validate_split(coating: str) -> dict[str, Any]:
    """Load one LOCO JSON and enforce the 526-image/specimen-level protocol.

    In this split schema, `base_ids` is a unique list of physical specimens,
    while `specimens`, `images`, `masks`, and `rust_percentages` are aligned
    image-level lists. Their lengths are intentionally different.
    """
    split_path = SPLIT_DIR / f"loco_{coating}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"LOCO split JSON not found: {split_path}")

    with split_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError(
            f"{split_path.name}: expected a list containing exactly one fold."
        )

    fold = payload[0]
    image_counts: dict[str, int] = {}
    base_sets: dict[str, set[str]] = {}
    id_sets: dict[str, set[str]] = {}
    all_ids: list[str] = []
    all_images: list[str] = []
    all_masks: list[str] = []

    for part in ("train", "val", "test"):
        if part not in fold:
            raise KeyError(f"{split_path.name}: missing '{part}' section.")

        section = fold[part]
        required = ("base_ids", "specimens", "images", "masks", "rust_percentages")
        missing = [key for key in required if key not in section]
        if missing:
            raise KeyError(f"{split_path.name}/{part}: missing keys {missing}.")

        # `base_ids` stores the unique physical base-specimen IDs for this
        # partition (12/3/5 entries), whereas the other four fields are
        # image-level arrays and therefore have one entry per image.
        list_values = {key: section[key] for key in required}
        if any(not isinstance(value, list) for value in list_values.values()):
            raise TypeError(
                f"{split_path.name}/{part}: expected list values for {required}."
            )

        aligned_keys = ("specimens", "images", "masks", "rust_percentages")
        lengths = {key: len(section[key]) for key in aligned_keys}
        if len(set(lengths.values())) != 1 or next(iter(lengths.values())) == 0:
            raise ValueError(
                f"{split_path.name}/{part}: image-level arrays must have the "
                f"same non-zero length: {lengths}."
            )
        if not section["base_ids"]:
            raise ValueError(f"{split_path.name}/{part}: base_ids must not be empty.")

        ids = [str(x).strip() for x in section["specimens"]]
        images = [str(x).strip() for x in section["images"]]
        masks = [str(x).strip() for x in section["masks"]]
        base_id_list = [str(x).strip() for x in section["base_ids"]]
        if len(base_id_list) != len(set(base_id_list)):
            raise ValueError(f"{split_path.name}/{part}: duplicate base_ids.")
        declared_bases = set(base_id_list)

        for name, values in (("specimens", ids), ("images", images), ("masks", masks)):
            if len(values) != len(set(values)):
                raise ValueError(f"{split_path.name}/{part}: duplicate {name}.")

        derived_bases = {get_base_id(specimen_id) for specimen_id in ids}
        if derived_bases != declared_bases:
            raise ValueError(
                f"{split_path.name}/{part}: base_ids do not match specimen IDs.\n"
                f"Missing: {sorted(derived_bases - declared_bases)}\n"
                f"Unexpected: {sorted(declared_bases - derived_bases)}"
            )

        background_count = sum(
            1 for specimen_id in ids
            if specimen_id.split("-")[1] == "0"
        )
        if background_count != EXPECTED_BACKGROUND_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected "
                f"{EXPECTED_BACKGROUND_COUNTS[part]} background images, "
                f"found {background_count}."
            )
        if len(declared_bases) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected "
                f"{EXPECTED_BASE_COUNTS[part]} base IDs, found {len(declared_bases)}."
            )

        image_counts[part] = len(ids)
        base_sets[part] = declared_bases
        id_sets[part] = set(ids)
        all_ids.extend(ids)
        all_images.extend(images)
        all_masks.extend(masks)

    for left, right in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ):
        if id_sets[left] & id_sets[right]:
            raise ValueError(
                f"{split_path.name}: image-level ID overlap between {left} and {right}."
            )
        overlap = base_sets[left] & base_sets[right]
        if overlap:
            raise ValueError(
                f"{split_path.name}: base-specimen leakage between {left} and "
                f"{right}: {sorted(overlap)}"
            )

    for part in ("train", "val"):
        held_out_bases = sorted(
            base for base in base_sets[part]
            if base.split("-", 1)[0] == coating
        )
        if held_out_bases:
            raise ValueError(
                f"{split_path.name}: held-out coating {coating} appears in "
                f"{part}: {held_out_bases}"
            )

    invalid_test_bases = sorted(
        base for base in base_sets["test"]
        if base.split("-", 1)[0] != coating
    )
    if invalid_test_bases:
        raise ValueError(
            f"{split_path.name}: test includes non-held-out bases: "
            f"{invalid_test_bases}"
        )

    if len(all_ids) != EXPECTED_TOTAL_IMAGES or len(set(all_ids)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"{split_path.name}: expected 526 unique image IDs across train/val/test; "
            f"found {len(all_ids)} rows and {len(set(all_ids))} unique IDs."
        )
    if len(set(all_images)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 unique image paths.")
    if len(set(all_masks)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 unique mask paths.")

    total_background = sum(
        1 for specimen_id in all_ids
        if specimen_id.split("-")[1] == "0"
    )
    if total_background != EXPECTED_BACKGROUND_IMAGES:
        raise ValueError(
            f"{split_path.name}: expected 20 background-only images, "
            f"found {total_background}."
        )

    return {
        "fold": fold,
        "image_counts": image_counts,
        "base_counts": {part: len(base_sets[part]) for part in ("train", "val", "test")},
        "background_count": total_background,
    }


def validate_all_splits() -> dict[str, dict[str, Any]]:
    """Ensure the four held-out test sets partition all 526 images exactly once."""
    validated = {coating: load_and_validate_split(coating) for coating in COATINGS}

    seen_test_ids: set[str] = set()
    seen_test_images: set[str] = set()
    for coating in COATINGS:
        test = validated[coating]["fold"]["test"]
        test_ids = {str(x).strip() for x in test["specimens"]}
        test_images = {str(x).strip() for x in test["images"]}

        if seen_test_ids & test_ids:
            raise ValueError(f"LOCO test ID overlap detected for {coating}.")
        if seen_test_images & test_images:
            raise ValueError(f"LOCO test image-path overlap detected for {coating}.")

        seen_test_ids.update(test_ids)
        seen_test_images.update(test_images)

    if len(seen_test_ids) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"The four LOCO test sets should cover 526 unique images; "
            f"found {len(seen_test_ids)}."
        )

    return validated


def validate_metadata_and_files(
    validated_splits: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Cross-check all JSON IDs and paths against metadata.csv and disk files."""
    metadata_path = Path(METADATA_PATH)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_path}")

    metadata = pd.read_csv(metadata_path)
    required_columns = {"specimen_id", "image_path", "mask_path"}
    missing_columns = required_columns - set(metadata.columns)
    if missing_columns:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing_columns)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"Expected 526 metadata rows, found {len(metadata)}."
        )
    if metadata[list(required_columns)].isna().any().any():
        raise ValueError("metadata.csv contains missing specimen_id/image_path/mask_path.")

    metadata = metadata.copy()
    metadata["specimen_id"] = metadata["specimen_id"].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate specimen_id values.")

    all_json_ids: set[str] = set()
    all_relative_paths: set[str] = set()
    metadata_by_id = metadata.set_index("specimen_id")

    for coating, item in validated_splits.items():
        fold = item["fold"]
        for part in ("train", "val", "test"):
            section = fold[part]
            for specimen_id, image_path, mask_path in zip(
                section["specimens"], section["images"], section["masks"]
            ):
                specimen_id = str(specimen_id).strip()
                all_json_ids.add(specimen_id)
                if specimen_id not in metadata_by_id.index:
                    raise ValueError(
                        f"{coating}/{part}: {specimen_id} is absent from metadata.csv."
                    )

                row = metadata_by_id.loc[specimen_id]
                if _basename(row["image_path"]) != _basename(image_path):
                    raise ValueError(
                        f"Image filename mismatch for specimen {specimen_id}: "
                        f"JSON={image_path}, metadata={row['image_path']}"
                    )
                if _basename(row["mask_path"]) != _basename(mask_path):
                    raise ValueError(
                        f"Mask filename mismatch for specimen {specimen_id}: "
                        f"JSON={mask_path}, metadata={row['mask_path']}"
                    )

                all_relative_paths.add(str(image_path))
                all_relative_paths.add(str(mask_path))

    metadata_ids = set(metadata["specimen_id"])
    if all_json_ids != metadata_ids:
        raise ValueError(
            "JSON/metadata ID mismatch. "
            f"Missing from metadata: {sorted(all_json_ids - metadata_ids)[:10]}; "
            f"extra in metadata: {sorted(metadata_ids - all_json_ids)[:10]}."
        )

    missing_files = []
    for relative_path in sorted(all_relative_paths):
        resolved = _resolve_dataset_path(relative_path)
        if not resolved.is_file():
            missing_files.append(str(resolved))
            if len(missing_files) >= 10:
                break
    if missing_files:
        raise FileNotFoundError(
            "Some image/mask files referenced by the LOCO JSONs were not found. "
            "First missing paths:\n" + "\n".join(missing_files)
        )

    return metadata


def prepare_masks(masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert dataset masks to binary (B,H,W) long targets on the target device."""
    return prepare_binary_masks(masks.to(device=device, non_blocking=True))


def reduce_weighted(
    local_sum: float,
    local_count: int,
    device: torch.device,
    backend: str,
) -> float:
    """All-reduce [sum,count]; every rank must call this in identical order."""
    reduction_device = device if backend == "nccl" else torch.device("cpu")
    values = torch.tensor(
        [float(local_sum), float(local_count)],
        dtype=torch.float64,
        device=reduction_device,
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return (values[0] / values[1].clamp(min=1.0)).item()


def synchronize_model_buffers(
    module: nn.Module,
    backend: str,
) -> None:
    """Make BatchNorm running buffers identical before non-DDP validation."""
    for buffer in module.buffers():
        if backend == "nccl":
            dist.broadcast(buffer, src=0)
        else:
            cpu_buffer = buffer.detach().cpu()
            dist.broadcast(cpu_buffer, src=0)
            buffer.copy_(cpu_buffer.to(device=buffer.device, dtype=buffer.dtype))


def train_one_coating(
    rank: int,
    world_size: int,
    coating: str,
    seed: int,
    backend: str,
    validated_split: dict[str, Any],
) -> dict[str, Any]:
    is_main = rank == 0
    device = torch.device(f"cuda:{rank}")
    fold_data = validated_split["fold"]
    train_data = fold_data["train"]
    val_data = fold_data["val"]

    model_name = MODEL_CONFIGS["mask2former"].get(
        "model_name", "facebook/mask2former-swin-tiny-coco-panoptic"
    )
    learning_rate = MODEL_CONFIGS["mask2former"].get("learning_rate", LEARNING_RATE)
    weight_decay = MODEL_CONFIGS["mask2former"].get("weight_decay", WEIGHT_DECAY)
    batch_size = MODEL_CONFIGS["mask2former"].get("batch_size", BATCH_SIZE)
    train_batch_size = int(batch_size)

    if train_batch_size < 1:
        raise ValueError(f"Invalid Mask2Former batch size: {train_batch_size}")

    set_seed(seed, rank)

    # The JSON contains the authoritative aligned image/mask lists.
    train_dataset = CorrosionDataset(
        train_data["images"],
        train_data["masks"],
        transform=get_train_transform(),
    )
    val_dataset = CorrosionDataset(
        val_data["images"],
        val_data["masks"],
        transform=get_val_transform(),
    )

    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=seed,
        drop_last=False,
    )

    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        seed=seed,
        drop_last=False,
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed + rank)
    val_generator = torch.Generator()
    val_generator.manual_seed(seed + 10_000 + rank)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=train_generator,
    )
    # Native Mask2Former loss performs a distributed target-count reduction.
    # The validation DistributedSampler equalizes the number of samples and
    # batches per rank (with at most world_size-1 padded duplicates), ensuring
    # that every rank executes the same number of criterion collectives.
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_batch_size,
        sampler=val_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=val_generator,
    )

    if is_main:
        padding_occurrences = train_sampler.total_size - len(train_dataset)
        print(f"\n{'=' * 70}")
        print(f"Mask2Former LOCO DDP | held-out coating: {coating}")
        print(f"Train/Val/Test images: {validated_split['image_counts']}")
        print(f"Base specimens: {validated_split['base_counts']}")
        print(f"Background-only images retained: {validated_split['background_count']}")
        print(
            f"Validation sampler padding: "
            f"{val_sampler.total_size - len(val_dataset)} image(s)"
        )
        print(
            f"Train samples/rank: {train_sampler.num_samples}; "
            f"sampler-padding occurrences/epoch: {padding_occurrences}"
        )
        print(
            f"Per-GPU batch size: {train_batch_size} | "
            f"Nominal global batch size: {train_batch_size * world_size}"
        )
        print(f"Model: {model_name}")
        print(f"Pretrained cache only: {bool(MODEL_CONFIGS['mask2former'].get('local_files_only', True))}")
        print(f"Training objective: {TRAINING_OBJECTIVE}")
        print(f"Backend: {backend} | Device: {device}")
        print(f"{'=' * 70}", flush=True)

    local_files_only = bool(MODEL_CONFIGS["mask2former"].get("local_files_only", True))
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_name,
        num_labels=2,
        ignore_mismatched_sizes=True,
        local_files_only=local_files_only,
    ).to(device)
    enable_torch_ddp_loss_normalization(model, world_size)

    model = DDP(
        model,
        device_ids=[rank],
        output_device=rank,
        find_unused_parameters=False,
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    output_dir = Path(SAVE_DIR) / "mask2former_loco_native" / f"mask2former_loco_{coating}"
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    checkpoint_path = output_dir / "best.pth"
    history_path = output_dir / "training_history.csv"
    best_val_loss = float("inf")
    best_val_dice = float("nan")
    best_epoch = 0
    patience_counter = 0
    history_rows: list[dict[str, float | int]] = []

    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch - 1)
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        train_iterator = tqdm(
            train_loader,
            desc=f"{coating} | Epoch {epoch}/{EPOCHS}",
            disable=not is_main,
            leave=False,
        )

        for images, masks in train_iterator:
            images = images.to(device, non_blocking=True)
            masks = prepare_masks(masks, device)

            mask_labels, class_labels = prepare_mask2former_targets(masks)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                pixel_values=images,
                mask_labels=mask_labels,
                class_labels=class_labels,
            )
            loss = outputs.loss
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite/None native Mask2Former loss for {coating}, epoch {epoch}."
                )
            loss.backward()
            optimizer.step()

            current_batch_size = images.size(0)
            train_loss_sum += loss.item() * current_batch_size
            train_count += current_batch_size

        avg_train_loss = reduce_weighted(
            train_loss_sum, train_count, device, backend
        )

        # DDP broadcasts buffers before training forwards, but local buffers
        # can differ after the final train batch. Synchronize rank-0 buffers
        # before evaluating the equally sized distributed validation shards.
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
                    masks = prepare_masks(masks, device)

                    mask_labels, class_labels = prepare_mask2former_targets(masks)
                    outputs = model.module(
                        pixel_values=images,
                        mask_labels=mask_labels,
                        class_labels=class_labels,
                    )
                    loss = outputs.loss
                    if loss is None or not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite/None validation loss for {coating}, epoch {epoch}."
                        )

                    current_batch_size = images.size(0)
                    val_loss_sum += loss.item() * current_batch_size
                    val_count += current_batch_size

                    semantic_scores = mask2former_semantic_scores(
                        outputs, target_size=tuple(masks.shape[-2:])
                    )
                    predictions = semantic_scores.argmax(dim=1)
                    for prediction, target in zip(predictions, masks):
                        # Monitor foreground Dice only on corrosion-containing
                        # validation images. Background-only images remain in native val loss.
                        if target.sum().item() > 0:
                            metric_values = calculate_binary_segmentation_metrics(prediction, target)
                            val_dice_sum += metric_values["dice"]
                            val_dice_count += 1

        # Every rank calls both reductions unconditionally and in the same order.
        avg_val_loss = reduce_weighted(
            val_loss_sum, val_count, device, backend
        )
        avg_val_dice = reduce_weighted(
            val_dice_sum, val_dice_count, device, backend
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            best_val_dice = avg_val_dice
            best_epoch = epoch
            patience_counter = 0

            if is_main:
                torch.save(
                    {
                        "model": model.module.state_dict(),
                        "training_objective": TRAINING_OBJECTIVE,
                        "num_semantic_classes": 2,
                        "loss_description": "Hugging Face Mask2Former native set-prediction loss (class, mask, Dice)",
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                        "best_val_dice": best_val_dice,
                        "held_out_coating": coating,
                        "model_name": model_name,
                        "seed": seed,
                        "world_size": world_size,
                        "per_gpu_batch_size": train_batch_size,
                        "learning_rate": learning_rate,
                        "weight_decay": weight_decay,
                    },
                    checkpoint_path,
                )
        else:
            patience_counter += 1

        if is_main:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Train Loss: {avg_train_loss:.6f} | "
                f"Val Loss: {avg_val_loss:.6f} | "
                f"Val Dice (corrosion only): {avg_val_dice:.4f} | "
                f"LR: {current_lr:.3e}"
            )
            history_rows.append(
                {
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_dice_corrosion_only": avg_val_dice,
                    "learning_rate": current_lr,
                    "is_best": int(is_best),
                }
            )
            pd.DataFrame(history_rows).to_csv(history_path, index=False)

        if patience_counter >= PATIENCE:
            if is_main:
                print(
                    f"Early stopping at epoch {epoch}; "
                    f"best validation loss={best_val_loss:.6f}"
                )
            break

    # Make sure all ranks finish before starting the next held-out coating.
    dist.barrier()

    if is_main and not checkpoint_path.is_file():
        raise RuntimeError(
            f"No best checkpoint was created for held-out coating {coating}: "
            f"{checkpoint_path}"
        )

    result = {
        "coating": coating,
        "n_train_images": len(train_dataset),
        "n_val_images": len(val_dataset),
        "n_test_images": len(fold_data["test"]["specimens"]),
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_dice_corrosion_only": float(best_val_dice),
        "seed": int(seed),
    }

    if is_main:
        print(f"Finished {coating}. Best checkpoint: {checkpoint_path}")

    del model, optimizer, scheduler, train_loader, val_loader, train_sampler, val_sampler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def ddp_worker(
    rank: int,
    world_size: int,
    coatings: list[str],
    seed: int,
    backend: str,
) -> None:
    setup_ddp(rank, world_size, backend)
    is_main = rank == 0

    try:
        results = []
        coating_seed_offsets = {name: index * 1000 for index, name in enumerate(COATINGS)}
        for coating in coatings:
            # A fixed per-coating offset makes pilot/staged runs reproducible:
            # running 1F alone and then 2U/3S/4C gives the same seeds as one run.
            coating_seed = seed + coating_seed_offsets[coating]
            validated = load_and_validate_split(coating)
            result = train_one_coating(
                rank=rank,
                world_size=world_size,
                coating=coating,
                seed=coating_seed,
                backend=backend,
                validated_split=validated,
            )
            if is_main:
                results.append(result)

        if is_main:
            output_root = Path(SAVE_DIR) / "mask2former_loco_native"
            output_root.mkdir(parents=True, exist_ok=True)
            summary_path = output_root / "training_summary.json"
            # Preserve earlier pilot/staged runs; replace only coatings trained
            # in this invocation, then write them in the canonical LOCO order.
            previous: dict[str, dict[str, Any]] = {}
            if summary_path.is_file():
                try:
                    with summary_path.open("r", encoding="utf-8") as f:
                        previous_rows = json.load(f)
                    if isinstance(previous_rows, list):
                        previous = {str(row["coating"]): row for row in previous_rows if "coating" in row}
                except (json.JSONDecodeError, OSError, TypeError, KeyError):
                    previous = {}
            previous.update({str(row["coating"]): row for row in results})
            merged_results = [previous[name] for name in COATINGS if name in previous]
            with summary_path.open("w", encoding="utf-8") as f:
                json.dump(merged_results, f, indent=2, ensure_ascii=False)
            print(f"\nTraining summary saved: {summary_path}")

    finally:
        cleanup_ddp()


def parse_args() -> argparse.Namespace:
    default_backend = "gloo" if os.name == "nt" else "nccl"
    parser = argparse.ArgumentParser(
        description="Train Mask2Former with DDP on the four corrosion LOCO splits."
    )
    parser.add_argument(
        "--coatings",
        nargs="+",
        choices=COATINGS,
        default=list(COATINGS),
        help="Held-out coating(s). Default: all four.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--world-size",
        type=int,
        default=4,
        help="Number of visible CUDA GPUs/processes (default: 4).",
    )
    parser.add_argument(
        "--backend",
        choices=("gloo", "nccl"),
        default=default_backend,
        help=f"Distributed backend (default on this OS: {default_backend}).",
    )
    parser.add_argument(
        "--master-port",
        type=int,
        default=12355,
        help="DDP rendezvous port. Use a free port not used by another job.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if EPOCHS < 1:
        raise ValueError(f"EPOCHS must be >= 1, got {EPOCHS}.")
    if PATIENCE < 1:
        raise ValueError(f"PATIENCE must be >= 1, got {PATIENCE}.")
    if NUM_WORKERS < 0:
        raise ValueError(f"NUM_WORKERS must be >= 0, got {NUM_WORKERS}.")
    if "mask2former" not in MODEL_CONFIGS:
        raise KeyError("configs.MODEL_CONFIGS has no 'mask2former' entry.")
    model_cfg = MODEL_CONFIGS["mask2former"]
    configured_batch_size = int(model_cfg.get("batch_size", BATCH_SIZE))
    configured_lr = float(model_cfg.get("learning_rate", LEARNING_RATE))
    configured_weight_decay = float(model_cfg.get("weight_decay", WEIGHT_DECAY))
    if configured_batch_size < 1:
        raise ValueError(f"Mask2Former batch size must be >= 1, got {configured_batch_size}.")
    if configured_lr <= 0:
        raise ValueError(f"Mask2Former learning rate must be > 0, got {configured_lr}.")
    if configured_weight_decay < 0:
        raise ValueError(
            f"Mask2Former weight decay must be >= 0, got {configured_weight_decay}."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This DDP script requires CUDA GPUs.")
    if args.world_size < 2:
        raise ValueError(
            "DDP requires --world-size >= 2. Use a single-GPU training script for one GPU."
        )
    if not 1 <= args.master_port <= 65535:
        raise ValueError(f"Invalid --master-port: {args.master_port}. Expected 1..65535.")
    if len(args.coatings) != len(set(args.coatings)):
        raise ValueError("The --coatings list contains duplicates.")
    if torch.cuda.device_count() < args.world_size:
        raise RuntimeError(
            f"Requested world_size={args.world_size}, but only "
            f"{torch.cuda.device_count()} CUDA GPU(s) are visible."
        )
    if args.backend == "nccl" and os.name == "nt":
        raise RuntimeError(
            "NCCL is unavailable in native Windows PyTorch. Use --backend gloo "
            "or run on Linux with an NCCL-enabled PyTorch build."
        )

    # Preflight all four splits and metadata before spawning GPU processes.
    validated_splits = validate_all_splits()
    metadata = validate_metadata_and_files(validated_splits)
    print(
        f"Preflight passed: {len(metadata)} metadata rows, "
        f"{metadata['specimen_id'].nunique()} unique image IDs."
    )
    for coating in args.coatings:
        item = validated_splits[coating]
        print(
            f"  {coating}: {item['image_counts']} | "
            f"base IDs={item['base_counts']} | "
            f"background-only={item['background_count']}"
        )

    # Match the verified Windows Gloo setup: localhost, with process-group
    # initialization before selecting the rank-specific CUDA device.
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.master_port)

    mask2former_batch_size = configured_batch_size
    print(
        f"Starting Mask2Former LOCO DDP: MASTER_ADDR={os.environ['MASTER_ADDR']}, "
        f"MASTER_PORT={os.environ['MASTER_PORT']}, "
        f"world_size={args.world_size}, backend={args.backend}, "
        f"per-GPU batch={mask2former_batch_size}, "
        f"nominal global batch={mask2former_batch_size * args.world_size}"
    )

    mp.spawn(
        ddp_worker,
        args=(args.world_size, args.coatings, args.seed, args.backend),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()

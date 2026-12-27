import argparse, os, time
from datetime import datetime
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.optim.lr_scheduler import LambdaLR

from datasets_tinyimagenet import (
    IsolatedOnlyDynamicWrapper,
    PreGeneratedCanvasDataset,
    MixedOrientationDataset,
    build_shared_class_mapping,
    validate_splits,
    save_class_mapping,
)
from models_tinyimagenet import (
    ALL_MODEL_CHOICES,
    normalize_model_name,
    parse_ratio,
    build_model,
    configure_training_strategy,
    print_trainable_summary,
    set_frozen_modules_eval,
)
from stimuli_tinyimagenet import CurriculumTransform, BatchCurriculumTransform
from utils_tinyimagenet import set_seed, device_from_arg, ensure_dir, accuracy_from_logits, save_training_logs

# ---- Split directory names (centralised) ----
SPLIT_TRAIN = "train"
SPLIT_VAL   = "val"
SPLIT_TEST  = "test"
ALL_SPLITS  = [SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST]


def get_args(argv=None):
    p = argparse.ArgumentParser(description="Train TinyImageNet models on Crowding Stimuli Dataset (Controlled Benchmark)")
    p.add_argument(
        "--model",
        choices=ALL_MODEL_CHOICES,
        default="extended_vonenet",
        help="Model architecture: extended_vonenet (formerly biomimetic_vone_resnet18), vonenet (formerly pure_vone_resnet18), cornet_z, cornet_s, baseline",
    )
    p.add_argument("--root", default="/content/crowding_trainval_dataset", help="Root directory containing crowding dataset")
    p.add_argument(
        "--orientation",
        choices=["mixed", "vertical", "horizontal", "vertical_angled", "horizontal_angled"],
        default="vertical",
        help="Orientation subset ('mixed' = 50% vertical + 50% horizontal, or single orientation)",
    )
    p.add_argument("--canvas", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--opt", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader worker processes (default: 4)")
    p.add_argument("--no_pretrained", dest="pretrained", action="store_false", default=True,
                   help="Do not download ImageNet pretrained weights for ResNet-18 backend (useful for offline smoke tests)")

    # Augmentation options (Spatial transforms are ONLY for isolated Step 1; crowding uses 'none' or 'photometric')
    p.add_argument("--augmentation", choices=["none", "photometric", "isolated"], default="none",
                   help="'none': 100% pure psychophysical stimulus; 'photometric': ColorJitter only; 'isolated': Flip+Rot15+Affine(0.1)+ColorJitter (isolated pretraining only).")

    # Training Mode & Budgets
    p.add_argument("--training_mode", choices=["curriculum", "continuous_curriculum", "standard"], default="curriculum")
    p.add_argument("--epochs_early", type=int, default=40)
    p.add_argument("--epochs_intermediate", type=int, default=40)
    p.add_argument("--epochs_mature", type=int, default=40)
    p.add_argument("--epochs_developing", type=int, default=0)
    p.add_argument("--epochs_standard", type=int, default=120)
    p.add_argument("--maturation_epochs", type=int, default=80,
                   help="Epoch at which continuous_curriculum reaches progress=1.0 (full maturity), followed by mature plateau (default: 80)")

    p.add_argument("--run_dir", default="runs_crowding_compare")
    p.add_argument("--no_subfolder", action="store_true", help="Write all checkpoints and outputs directly into --run_dir without creating a subfolder")
    p.add_argument("--no_timestamp", action="store_true", help="Do not append timestamp to subfolder name (fixed name per model/seed)")

    # Unfreeze & Two-Step Fine-Tuning Strategy
    p.add_argument(
        "--finetune_strategy",
        choices=["default", "v4_only", "v1_v2_v4"],
        default="default",
        help=(
            "'default': legacy cortical+FC fine-tuning; "
            "'v4_only': Strategy 1 Step 2 (ONLY V4 trained at low LR --v4_lr, standard mode); "
            "'v1_v2_v4': Strategy 2 Step 2 (V4 at --v4_lr, V1 & V2 at --v4_lr * --early_lr_ratio; "
            "Extended VOneNet V1 remains fixed Gabor; adapter/backbone/fc frozen; standard mode)."
        ),
    )
    p.add_argument("--v4_lr", type=float, default=1e-4, help="Low learning rate for V4 in Step 2 strategies (default: 1e-4)")
    p.add_argument("--early_lr_ratio", type=str, default="1/3",
                   help="V1 & V2 LR ratio relative to V4 LR in 'v1_v2_v4' strategy (e.g. '1/2', '0.5', '1/3'; default: '1/3')")
    p.add_argument("--unfreeze_level", choices=["none", "layer4", "layer34", "full"], default="none")
    p.add_argument("--backbone_lr_scale", type=float, default=0.01, help="Scale factor for backbone layers relative to base LR (default: 0.01)")
    p.add_argument("--vone_lr_scale", type=float, default=0.1, help="Scale factor for cortical trainable layers relative to base LR in default mode (default: 0.1)")
    p.add_argument("--v1_noise", choices=["on", "off"], default="on", help="Toggle V1 neuronal noise (VOneNet / Extended VOneNet)")
    p.add_argument("--resume", choices=["auto", "none"], default="auto", help="Auto-resume interrupted run from latest.pt if found")

    # Dynamic vs Static Dataset options
    p.add_argument("--dataset_mode", choices=["static", "dynamic"], default="static",
                   help="'static': pre-generated canvas files; 'dynamic': on-the-fly stimulus generation from raw cutouts in RAM")
    p.add_argument("--raw_root", default=None, help="Root directory containing raw cutouts for dynamic dataset (e.g. really_final_dataset_split)")
    p.add_argument("--isolated_ratio", type=float, default=0.25, help="Ratio of isolated stimuli in dynamic dataset (default: 0.25 for fair benchmark)")
    p.add_argument("--similarity_mode", choices=["uniform", "balanced"], default="uniform",
                   help="'uniform': random flanker from 49 other classes (static baseline match); 'balanced': 50% similar / 50% dissimilar")
    p.add_argument("--scale_mode", choices=["full", "all"], default="full",
                   help="'full': 100% pure crowding at scale 1.0 (no acuity downsampling); 'all': 5 scales (0.2-1.0)")
    p.add_argument("--exclude_isolated", action="store_true", default=False,
                   help="Exclude filenames containing 'isolated' or 'sp0' when loading static crowding train/val/test sets")
    p.add_argument("--include_filter", default=None,
                   help="Optional substring filter to include only matching filenames (e.g. 'isolated')")
    p.add_argument("--bg_path", default="/content/background.png", help="Path to background template for dynamic dataset (default: /content/background.png)")

    # Pretrained Isolated Weight Initialization
    p.add_argument("--init_weights", default=None, help="Explicit path to a pretrained isolated checkpoint (.pt) to initialize weights")
    p.add_argument("--init_runs_dir", default=None, help="Root directory containing isolated seed runs (e.g. /content/drive/MyDrive/runs_compare/seed). Automatically resolves matching checkpoint for (model, seed)")
    p.add_argument("--init_mode_match", choices=["same", "standard", "biomimetic"], default="same",
                   help="'same': matches training_mode; 'standard': standard isolated checkpoint; 'biomimetic': biomimetic/curriculum isolated checkpoint")
    p.add_argument("--init_ckpt_type", choices=["last", "best"], default="last",
                   help="Which checkpoint file to load when resolving --init_runs_dir ('last': last.pt/latest.pt, 'best': best.pt; default: last)")

    # Training Acceleration (AMP & cuDNN)
    p.add_argument("--amp", action="store_true", default=True, help="Enable Automatic Mixed Precision (AMP) on CUDA (default: True)")
    p.add_argument("--no_amp", dest="amp", action="store_false", help="Disable Automatic Mixed Precision (AMP)")
    p.add_argument("--save_predictions", action="store_true", default=True, help="Save detailed predictions (class names, confidences, errors) to predictions_test.json")
    p.add_argument("--save_every", type=int, default=10, help="Save periodic checkpoint epoch_XXX.pt every N epochs in addition to best.pt and latest.pt (0 to disable, default: 10)")

    return p.parse_args(argv)


def safe_torch_load(path, map_location=None):
    """Safely load checkpoints across PyTorch versions, handling PyTorch 2.6 weights_only default."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_data_root(root_arg: str, orientation: str) -> Path:
    """Robustly locate the directory containing train/val/test splits for the given single orientation."""
    base_orientation = "vertical" if "vertical" in orientation else "horizontal"
    opposite_orientation = "horizontal" if base_orientation == "vertical" else "vertical"
    root_p = Path(root_arg)

    candidates = [
        root_p / orientation,
        root_p / base_orientation,
        root_p / "crowding_trainval_dataset" / orientation,
        root_p / "crowding_trainval_dataset" / base_orientation,
        root_p / "crowding_trainval_dataset" / "crowding_trainval_dataset" / orientation,
        root_p / "crowding_trainval_dataset" / "crowding_trainval_dataset" / base_orientation,
        root_p.parent / orientation,
        root_p.parent / base_orientation,
    ]
    # Only allow root_p itself if it isn't explicitly named after the opposite orientation
    if opposite_orientation not in root_p.name.lower():
        candidates.append(root_p)

    candidates.extend([
        Path("/content") / orientation,
        Path("/content") / base_orientation,
        Path("/content") / "crowding_trainval_dataset" / orientation,
        Path("/content") / "crowding_trainval_dataset" / base_orientation,
        Path("/content") / "crowding_trainval_dataset" / "crowding_trainval_dataset" / orientation,
        Path("/content") / "crowding_trainval_dataset" / "crowding_trainval_dataset" / base_orientation,
    ])
    for cand in candidates:
        if (cand / "train").exists() and (cand / "val").exists():
            return cand

    # Deep recursive search fallback
    for search_root in [root_p, root_p.parent, Path("/content")]:
        if search_root.exists():
            matches = list(search_root.rglob(f"{orientation}/train")) or list(search_root.rglob(f"{base_orientation}/train"))
            if matches:
                return matches[0].parent

    raise FileNotFoundError(
        f"Could not locate '{orientation}/train' and '{orientation}/val' under root '{root_arg}'.\n"
        f"Please verify your dataset extraction directory."
    )


def resolve_data_target(root_arg: str, orientation: str):
    """Resolve either a single Path (for single orientation) or
    {'vertical': Path, 'horizontal': Path} when orientation == 'mixed' (50% V + 50% H)."""
    if orientation == "mixed":
        return {
            "vertical": resolve_data_root(root_arg, "vertical"),
            "horizontal": resolve_data_root(root_arg, "horizontal"),
        }
    return resolve_data_root(root_arg, orientation)


def make_loaders(data_root, stage: str, class_to_idx: dict, args, loader_generator=None, splits=None):
    """Create train / val / test DataLoaders with a *shared* class mapping.
    Supports single-orientation Path OR {'vertical': Path, 'horizontal': Path} for 50%/50% mixed mode.
    Uses the persistent loader_generator to guarantee continuous shuffle states across epochs & resume.
    """
    split_train, split_val, split_test = splits if splits is not None else (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST)

    train_transforms = []
    if args.augmentation == "isolated":
        # Exact proven isolated-object augmentation from train_really_new_tinyimagenet.py
        train_transforms.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), fill=0),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        ])
    elif args.augmentation == "photometric":
        # Only non-spatial photometric variation (brightness, contrast, saturation, hue)
        train_transforms.append(transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1))

    # ToTensor leaves tensor in [0, 1] on CPU (CurriculumTransform + Normalize are GPU-accelerated)
    train_transforms.append(transforms.ToTensor())
    transform_train = transforms.Compose(train_transforms)

    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    include_filter = getattr(args, "include_filter", None)
    isolated_only = bool(getattr(args, "isolated_only", False))
    exclude_filter = ["isolated", "sp0"] if getattr(args, "exclude_isolated", False) else None
    scale_filter = "sc1_0" if getattr(args, "scale_mode", "full") == "full" else None
    is_mixed = isinstance(data_root, dict)

    def _make_static_split(split_name, transform, split_include_filter=None, split_exclude_filter=None):
        inc = include_filter if split_include_filter is None else split_include_filter
        exc = exclude_filter if split_exclude_filter is None else split_exclude_filter
        if is_mixed:
            ds_v = PreGeneratedCanvasDataset(
                root=data_root["vertical"], split=split_name, transform=transform,
                class_to_idx=class_to_idx, scale_filter=scale_filter,
                include_filter=inc, exclude_filter=exc,
            )
            ds_h = PreGeneratedCanvasDataset(
                root=data_root["horizontal"], split=split_name, transform=transform,
                class_to_idx=class_to_idx, scale_filter=scale_filter,
                include_filter=inc, exclude_filter=exc,
            )
            return MixedOrientationDataset(ds_v, ds_h)
        return PreGeneratedCanvasDataset(
            root=data_root, split=split_name, transform=transform,
            class_to_idx=class_to_idx, scale_filter=scale_filter,
            include_filter=inc, exclude_filter=exc,
        )

    if getattr(args, "dataset_mode", "static") == "dynamic":
        from dynamic_datasets_tinyimagenet import DynamicCrowdingDataset
        default_raw = data_root["vertical"] if is_mixed else data_root
        raw_root = Path(getattr(args, "raw_root", None) or default_raw)
        if str(raw_root).rstrip("/").endswith(f"/{split_train}"):
            raw_root = raw_root.parent
        # Auto-resolve double-nested unzip folders (e.g. /content/really_final_dataset_split/really_final_dataset_split)
        if not (raw_root / split_train).exists() and (raw_root / raw_root.name / split_train).exists():
            raw_root = raw_root / raw_root.name
        target_dir = getattr(args, "run_path", None) or args.run_dir
        manifest_dir = Path(target_dir) / "dynamic_train_manifests"
        scale_mode = getattr(args, "scale_mode", "full")
        if isolated_only:
            # Continued-Isolated Causal Control: exact 36,000 samples/epoch step count, 100% isolated (0% flankers)
            base_iso = DynamicCrowdingDataset(
                source_root=raw_root,
                split=split_train,
                canvas_size=320,
                samples_per_epoch=36000,
                orientation="vertical",
                similarity_mode=getattr(args, "similarity_mode", "uniform"),
                scale_mode=scale_mode,
                bg_path=getattr(args, "bg_path", None),
                seed=args.seed,
                transform=transform_train,
                class_to_idx=class_to_idx,
                manifest_dir=None,
            )
            ds_tr = IsolatedOnlyDynamicWrapper(base_iso, manifest_dir=manifest_dir)
            print(f"🧪 [CONTINUED ISOLATED CONTROL] Wrapped DynamicCrowdingDataset: {len(ds_tr)} samples/epoch (100% isolated, 0% flankers)")
        elif is_mixed or getattr(args, "orientation", None) == "mixed":
            ds_v = DynamicCrowdingDataset(
                source_root=raw_root,
                split=split_train,
                canvas_size=320,
                samples_per_epoch=36000,
                orientation="vertical",
                similarity_mode=getattr(args, "similarity_mode", "uniform"),
                scale_mode=scale_mode,
                bg_path=getattr(args, "bg_path", None),
                seed=args.seed,
                transform=transform_train,
                class_to_idx=class_to_idx,
                manifest_dir=None,  # Unified mixed manifest is exported by MixedOrientationDataset
            )
            ds_h = DynamicCrowdingDataset(
                source_root=raw_root,
                split=split_train,
                canvas_size=320,
                samples_per_epoch=36000,
                orientation="horizontal",
                similarity_mode=getattr(args, "similarity_mode", "uniform"),
                scale_mode=scale_mode,
                bg_path=getattr(args, "bg_path", None),
                seed=args.seed + 10000,
                transform=transform_train,
                class_to_idx=class_to_idx,
                manifest_dir=None,  # Unified mixed manifest is exported by MixedOrientationDataset
            )
            slots_per_target = len(getattr(ds_v, "slots", [])) or 20
            ds_tr = MixedOrientationDataset(
                ds_v,
                ds_h,
                paired_canonical=True,
                slots_per_target=slots_per_target,
                manifest_dir=manifest_dir,
            )
        else:
            ds_tr = DynamicCrowdingDataset(
                source_root=raw_root,
                split=split_train,
                canvas_size=320,
                samples_per_epoch=36000,
                orientation=args.orientation,
                similarity_mode=getattr(args, "similarity_mode", "uniform"),
                scale_mode=scale_mode,
                bg_path=getattr(args, "bg_path", None),
                seed=args.seed,
                transform=transform_train,
                class_to_idx=class_to_idx,
                manifest_dir=manifest_dir,
            )
    else:
        if isolated_only:
            ds_tr = _make_static_split(split_train, transform_train, split_include_filter=["isolated", "sp0"], split_exclude_filter=[])
            print(f"🧪 [CONTINUED ISOLATED CONTROL] Static train split filtered to 100% isolated ({len(ds_tr)} samples)")
        else:
            ds_tr = _make_static_split(split_train, transform_train)

    ds_va = _make_static_split(split_val, transform_val)
    ds_te = _make_static_split(split_test, transform_val)

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    num_workers = int(getattr(args, "num_workers", 4))
    pin_mem = torch.cuda.is_available()
    is_dynamic = getattr(args, "dataset_mode", "static") == "dynamic"
    dl_extra = {"persistent_workers": True, "prefetch_factor": 4} if num_workers > 0 else {"persistent_workers": False}
    # For dynamic datasets, disable persistent_workers on train loader so set_epoch() propagates to fresh workers each epoch
    tr_extra = (
        {"persistent_workers": (not is_dynamic), "prefetch_factor": 4}
        if num_workers > 0 else {"persistent_workers": False}
    )

    tr = DataLoader(
        ds_tr,
        batch_size=args.batch,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=loader_generator,
        **tr_extra,
    )
    va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, **dl_extra)
    te = DataLoader(ds_te, batch_size=args.batch, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, **dl_extra)
    return tr, va, te


def set_frozen_bn_eval(module):
    if isinstance(module, nn.BatchNorm2d) and hasattr(module, 'weight') and module.weight is not None and not module.weight.requires_grad:
        module.eval()


def get_autocast(device_type: str = "cuda", enabled: bool = True):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast(device_type, enabled=enabled)
        except Exception:
            pass
    return torch.cuda.amp.autocast(enabled=enabled)


def get_grad_scaler(device_type: str = "cuda", enabled: bool = True):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device_type, enabled=enabled)
        except Exception:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(model, loader, opt, device, scaler=None, use_amp=False, batch_transform=None, label_smoothing=0.1):
    model.train()
    set_frozen_modules_eval(model)
    ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    loss_sum, acc_sum, n = 0.0, 0.0, 0
    dev_type = device.type if hasattr(device, "type") else "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if batch_transform is not None:
            x = batch_transform(x)
        opt.zero_grad(set_to_none=True)
        with get_autocast(dev_type, enabled=use_amp):
            logits = model(x)
            loss = ce(logits, y)
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        b = x.size(0)
        loss_sum += loss.item() * b
        acc_sum += accuracy_from_logits(logits.detach(), y) * b
        n += b
    return loss_sum / n, acc_sum / n


@torch.no_grad()
def eval_acc(model, loader, device, use_amp=False, return_details=False):
    model.eval()
    acc_sum, n = 0.0, 0
    dev_type = device.type if hasattr(device, "type") else "cuda"
    all_preds, all_targets, all_confs = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with get_autocast(dev_type, enabled=use_amp):
            logits = model(x)
        b = x.size(0)
        acc_sum += accuracy_from_logits(logits, y) * b
        n += b

        if return_details:
            probs = torch.softmax(logits, dim=1)
            confs, preds = torch.max(probs, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())
            all_confs.extend(confs.cpu().tolist())

    if return_details:
        details = {
            "predictions": all_preds,
            "targets": all_targets,
            "confidences": all_confs,
            "correct": [p == t for p, t in zip(all_preds, all_targets)],
        }
        return acc_sum / n, details

    return acc_sum / n


@torch.no_grad()
def eval_val_dual(model, loader, device, batch_transform=None, use_amp=False):
    """Evaluate BOTH developmental-matched validation accuracy and sharp mature validation accuracy
    in a single pass over the validation DataLoader.

    Args:
        loader: Validation DataLoader yielding ImageNet-normalized sharp RGB tensors.
        batch_transform: Current epoch's BatchCurriculumTransform (holding stage & progress).

    Returns:
        (val_matched_acc, val_sharp_acc)
    """
    model.eval()
    sharp_sum, matched_sum, n = 0.0, 0.0, 0
    dev_type = device.type if hasattr(device, "type") else "cuda"
    need_matched = (
        batch_transform is not None
        and getattr(batch_transform, "stage", "mature") != "mature"
        and not (
            getattr(batch_transform, "stage", None) == "continuous"
            and getattr(getattr(batch_transform, "curriculum", None), "progress", 0.0) >= 1.0
        )
    )

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        b = x.size(0)

        # 1. Sharp mature validation (full resolution, full color)
        with get_autocast(dev_type, enabled=use_amp):
            logits_sharp = model(x)
        acc_sharp = accuracy_from_logits(logits_sharp, y)
        sharp_sum += acc_sharp * b

        # 2. Developmental-matched validation (current epoch's blur + grayscale)
        if need_matched:
            x_raw = (x * batch_transform.std + batch_transform.mean).clamp(0.0, 1.0)
            x_matched = batch_transform(x_raw)
            with get_autocast(dev_type, enabled=use_amp):
                logits_matched = model(x_matched)
            matched_sum += accuracy_from_logits(logits_matched, y) * b
        else:
            matched_sum += acc_sharp * b

        n += b

    return matched_sum / n, sharp_sum / n


def main(argv=None):
    args = get_args(argv)
    args.model = normalize_model_name(args.model)
    early_lr_ratio_val = parse_ratio(args.early_lr_ratio)

    if args.finetune_strategy in ("v4_only", "v1_v2_v4") and args.training_mode != "standard":
        raise ValueError(
            f"❌ Step 2 strategy '{args.finetune_strategy}' MUST be run with --training_mode standard "
            f"(got '{args.training_mode}')."
        )

    set_seed(args.seed)
    device = torch.device(device_from_arg(args.device))
    is_cuda = (device.type == "cuda")

    # Performance optimization: enable cuDNN auto-tuner and Ampere/A100 TF32 on CUDA
    if is_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Automatic Mixed Precision (AMP) setup
    use_amp = bool(args.amp and is_cuda)
    scaler = get_grad_scaler("cuda", enabled=use_amp)

    # Persistent generator for DataLoader shuffle continuity across stages & resume
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    data_root = resolve_data_target(args.root, args.orientation)
    print("=" * 75)
    print("🚀 Crowding Training (TinyImageNet Controlled Benchmark)")
    print(f"   Model             : {args.model}")
    print(f"   Training Mode     : {args.training_mode}")
    print(f"   Finetune Strategy : {args.finetune_strategy}")
    print(f"   Orientation       : {args.orientation}" + (" (50% Vertical + 50% Horizontal)" if args.orientation == "mixed" else ""))
    print(f"   Augmentation      : {args.augmentation}")
    if args.finetune_strategy == "v4_only":
        print(f"   Step-2 V4 LR      : {args.v4_lr:.6e} (ALL other layers FROZEN)")
    elif args.finetune_strategy == "v1_v2_v4":
        print(f"   Step-2 V4 LR      : {args.v4_lr:.6e} | Early (V1/V2) Ratio: {args.early_lr_ratio} ({args.v4_lr * early_lr_ratio_val:.6e})")
    else:
        print(f"   Unfreeze Level    : {args.unfreeze_level}")
        print(f"   Optimizer         : {args.opt.upper()} | LR: {args.lr} | Weight Decay: {args.weight_decay}")
        if args.model != "baseline":
            print(f"   Cortical LR Scale : {args.vone_lr_scale} (Effective LR: {args.lr * args.vone_lr_scale:.6e})")
    print(f"   Scale Mode        : {args.scale_mode.upper()} ({'Pure Crowding (1.0 Full Scale Only)' if args.scale_mode == 'full' else '5 Scales (0.2 - 1.0)'})")
    print(f"   Batch Size        : {args.batch} | Seed: {args.seed}")
    print(f"   Acceleration      : AMP: {'ON (FP16 autocast)' if use_amp else 'OFF (FP32)'} | cuDNN Benchmark: {'ON' if is_cuda else 'OFF'}")
    print(f"   Detected Data     : {data_root}")
    print("=" * 75)

    import glob
    strat_suffix = ""
    if args.finetune_strategy == "v4_only":
        strat_suffix = "_s2v4only"
    elif args.finetune_strategy == "v1_v2_v4":
        strat_suffix = f"_s2v1v2v4_r{early_lr_ratio_val:.2f}"
    noise_suffix = f"_noise{args.v1_noise}" if args.model in ("extended_vonenet", "vonenet") else ""
    fixed_name = f"{args.model}_{args.training_mode}{strat_suffix}_{args.orientation}_seed{args.seed}{noise_suffix}"

    if args.no_subfolder:
        run_path = args.run_dir
        ensure_dir(run_path)
        resume_dir = run_path if (args.resume == "auto" and os.path.exists(os.path.join(run_path, "latest.pt")) and not os.path.exists(os.path.join(run_path, "summary.json"))) else None
    elif args.no_timestamp:
        run_path = os.path.join(args.run_dir, fixed_name)
        ensure_dir(run_path)
        resume_dir = run_path if (args.resume == "auto" and os.path.exists(os.path.join(run_path, "latest.pt")) and not os.path.exists(os.path.join(run_path, "summary.json"))) else None
    else:
        target_pattern = f"{fixed_name}_*"
        existing_dirs = sorted(glob.glob(os.path.join(args.run_dir, target_pattern)))
        resume_dir = None
        if args.resume == "auto":
            for d in reversed(existing_dirs):
                if os.path.exists(os.path.join(d, "latest.pt")) and not os.path.exists(os.path.join(d, "summary.json")):
                    resume_dir = d
                    break
        if not resume_dir:
            run_name = f"{fixed_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            run_path = os.path.join(args.run_dir, run_name)
            ensure_dir(run_path)

    if resume_dir:
        # Check hyperparameter compatibility before resuming
        latest_file = os.path.join(resume_dir, "latest.pt")
        ckpt_meta = safe_torch_load(latest_file, map_location="cpu")
        saved_args = ckpt_meta.get("args", {})

        critical_keys = [
            "model", "training_mode", "finetune_strategy", "orientation",
            "opt", "lr", "v4_lr", "early_lr_ratio", "weight_decay", "batch",
            "augmentation", "unfreeze_level", "dropout", "seed"
        ]
        mismatched = []
        for k in critical_keys:
            if k in saved_args and vars(args).get(k) != saved_args[k]:
                mismatched.append(f"{k}: saved={saved_args[k]} vs current={vars(args).get(k)}")

        if mismatched:
            raise ValueError(
                f"❌ Cannot auto-resume from '{resume_dir}' due to hyperparameter mismatch:\n"
                + "\n".join(f"   • {m}" for m in mismatched)
                + f"\n\nIf you want to start a fresh run with new parameters, either change --run_dir or set --resume none."
            )

        run_path = resume_dir
        print(f"🔄 Config verified! Resuming incomplete run in directory: {run_path}")
    else:
        print("Run directory:", run_path)

    args.run_path = run_path

    # -------- RESOLVE PRETRAINED ISOLATED CHECKPOINT (before class mapping for label alignment) --------
    init_ckpt_path = None
    if args.init_weights:
        init_ckpt_path = args.init_weights
    elif args.init_runs_dir:
        if args.init_mode_match == "biomimetic":
            mode_candidates = ["biomimetic", "curriculum", "continuous_curriculum"]
        elif args.init_mode_match == "standard":
            mode_candidates = ["standard"]
        else:
            mode_candidates = [args.training_mode]
            if args.training_mode == "continuous_curriculum":
                mode_candidates.append("standard")

        model_name_candidates = [args.model]
        if args.model == "extended_vonenet":
            model_name_candidates.append("biomimetic_vone_resnet18")
        elif args.model == "vonenet":
            model_name_candidates.append("pure_vone_resnet18")

        for m_name in model_name_candidates:
            for m_str in mode_candidates:
                patterns_to_try = [
                    os.path.join(args.init_runs_dir, f"{m_name}_{m_str}_seed{args.seed}_noise{args.v1_noise}*"),
                    os.path.join(args.init_runs_dir, f"{m_name}_{m_str}_seed{args.seed}*"),
                    os.path.join(args.init_runs_dir, f"{m_name}_*{m_str}*seed{args.seed}*"),
                ]
                ckpt_candidates = ["last.pt", "latest.pt", "best.pt"] if args.init_ckpt_type == "last" else ["best.pt", "last.pt", "latest.pt"]
                for pat in patterns_to_try:
                    matching = sorted(glob.glob(pat))
                    for d in reversed(matching):
                        for ckpt_fname in ckpt_candidates:
                            cand = os.path.join(d, ckpt_fname)
                            if os.path.exists(cand):
                                init_ckpt_path = cand
                                break
                        if init_ckpt_path:
                            break
                    if init_ckpt_path:
                        break
                if init_ckpt_path:
                    break
            if init_ckpt_path:
                break

        if not init_ckpt_path:
            raise FileNotFoundError(
                f"❌ Could not find matching isolated checkpoint in '{args.init_runs_dir}' "
                f"for model='{args.model}', mode='{args.init_mode_match}', seed={args.seed}"
            )

    init_ckpt = None
    if init_ckpt_path:
        init_ckpt = safe_torch_load(init_ckpt_path, map_location="cpu")

    # -------- SHARED CLASS MAPPING (align with Step 1 checkpoint when present) --------
    primary_root = data_root["vertical"] if isinstance(data_root, dict) else data_root
    if init_ckpt is not None and isinstance(init_ckpt, dict) and "class_to_idx" in init_ckpt:
        class_to_idx = init_ckpt["class_to_idx"]
        print(f"\n🔑 Inherited Step-1 class mapping from checkpoint ({len(class_to_idx)} classes)")
    else:
        if isinstance(data_root, dict):
            all_classes = set()
            for r in data_root.values():
                all_classes.update(build_shared_class_mapping(r, ALL_SPLITS).keys())
            class_to_idx = {cls: i for i, cls in enumerate(sorted(all_classes))}
        else:
            class_to_idx = build_shared_class_mapping(primary_root, ALL_SPLITS)
        print(f"\n🔑 Shared class mapping: {len(class_to_idx)} classes")

    num_classes = len(class_to_idx)
    args.num_classes = num_classes
    if isinstance(data_root, dict):
        for ori_name, r in data_root.items():
            print(f"Validating splits for orientation '{ori_name}': {r}")
            validate_splits(r, ALL_SPLITS)
    else:
        validate_splits(primary_root, ALL_SPLITS)

    # Persist the mapping for reproducibility
    mapping_path = os.path.join(run_path, "class_to_idx.json")
    save_class_mapping(class_to_idx, mapping_path)

    # -------- MODEL (num_classes derived from shared mapping) --------
    model = build_model(
        args.model,
        num_classes=num_classes,
        dropout=args.dropout,
        pretrained=args.pretrained,
        v1_noise=args.v1_noise,
    )
    model.to(device)

    if init_ckpt is not None and not resume_dir:
        print(f"\n📥 Loading initial weights from isolated checkpoint:")
        print(f"   -> {init_ckpt_path}")
        state_dict = init_ckpt["state_dict"] if isinstance(init_ckpt, dict) and "state_dict" in init_ckpt else init_ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"✅ Initial isolated weights successfully loaded into {args.model}!")
        if missing:
            print(f"   ℹ️ Missing keys: {len(missing)} keys")
        if unexpected:
            print(f"   ℹ️ Unexpected keys: {len(unexpected)} keys")

    # 🔥 Centralized Strategy Freezing & Discriminative LR Logic
    param_groups, layer_summary = configure_training_strategy(
        model=model,
        model_name=args.model,
        strategy=args.finetune_strategy,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        unfreeze_level=args.unfreeze_level,
        backbone_lr_scale=args.backbone_lr_scale,
        cortical_lr_scale=args.vone_lr_scale,
        v4_lr=args.v4_lr,
        early_lr_ratio=early_lr_ratio_val,
    )
    print_trainable_summary(layer_summary, title=f"Strategy '{args.finetune_strategy}' — {args.model}")

    if args.opt == "sgd":
        opt = torch.optim.SGD(param_groups, momentum=0.9, nesterov=True)
    else:
        opt = torch.optim.AdamW(param_groups)

    # -------- STAGES CONFIG & TOTAL EPOCHS --------
    if args.training_mode == "curriculum":
        if args.epochs_developing > 0:
            stages_to_run = [
                ("developing", args.epochs_developing),
                ("mature", args.epochs_mature),
            ]
        else:
            stages_to_run = [
                ("early", args.epochs_early),
                ("intermediate", args.epochs_intermediate),
                ("mature", args.epochs_mature),
            ]
    elif args.training_mode == "continuous_curriculum":
        stages_to_run = [("continuous", args.epochs_standard)]
    else:
        stages_to_run = [("mature", args.epochs_standard)]

    total_epochs = sum([e for _, e in stages_to_run]) if args.training_mode == "curriculum" else args.epochs_standard

    # -------- GLOBAL COSINE ANNEALING SCHEDULER --------
    def cosine_lambda(epoch):
        min_factor = 0.01
        cos = 0.5 * (1 + math.cos(math.pi * epoch / total_epochs))
        return min_factor + (1 - min_factor) * cos
        
    scheduler = LambdaLR(opt, lr_lambda=cosine_lambda)

    log = []
    epoch_global = 0
    best_acc = -1.0
    resumed_epoch = 0

    latest_path = os.path.join(run_path, "latest.pt")
    best_path = os.path.join(run_path, "best.pt")

    if os.path.exists(latest_path) and args.resume == "auto":
        print(f"📦 Loading checkpoint from {latest_path}...")
        ckpt = safe_torch_load(latest_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state"])
        log = ckpt.get("log", [])
        if "best_acc" in ckpt:
            best_acc = ckpt["best_acc"]
        elif log:
            best_acc = max([r.get("val_acc", -1.0) for r in log], default=-1.0)
        if "epoch" in ckpt:
            resumed_epoch = ckpt["epoch"]
        elif log:
            resumed_epoch = log[-1]["epoch"]

        if "scaler_state" in ckpt and use_amp and ckpt["scaler_state"] is not None:
            try:
                scaler.load_state_dict(ckpt["scaler_state"])
                print("🔄 Restored AMP GradScaler state!")
            except Exception as e:
                print(f"⚠️ Note: Could not restore GradScaler state ({e}), continuing with fresh scaler.")

        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
            print(f"🔄 Restored scheduler state (current LR: {opt.param_groups[0]['lr']:.6e})")
        elif resumed_epoch > 0:
            # Fallback fast-forward for legacy checkpoints
            for _ in range(resumed_epoch):
                scheduler.step()

        # Restore RNG states for deterministic continuity (noise, dropout, shuffle)
        try:
            if "torch_rng_state" in ckpt:
                s = ckpt["torch_rng_state"]
                if not isinstance(s, torch.Tensor):
                    s = torch.tensor(s, dtype=torch.uint8)
                else:
                    s = s.to(dtype=torch.uint8, device="cpu")
                torch.set_rng_state(s)
            if "cuda_rng_state" in ckpt and torch.cuda.is_available() and ckpt["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
            if "python_rng_state" in ckpt:
                random.setstate(ckpt["python_rng_state"])
            if "numpy_rng_state" in ckpt:
                np.random.set_state(ckpt["numpy_rng_state"])
            if "loader_generator_state" in ckpt:
                lgs = ckpt["loader_generator_state"]
                if not isinstance(lgs, torch.Tensor):
                    lgs = torch.tensor(lgs, dtype=torch.uint8)
                else:
                    lgs = lgs.to(dtype=torch.uint8, device="cpu")
                loader_generator.set_state(lgs)
                print("🔄 Restored DataLoader generator state!")
        except Exception as e:
            print(f"⚠️ Note: Could not fully restore RNG states ({e}), continuing with fresh RNG.")

        print(f"🔄 Resumed at global epoch {resumed_epoch}/{total_epochs} (Best ValAcc so far: {best_acc:.4f})")

    cumulative_start_epoch = 0
    for stage, stage_epochs in stages_to_run:
        cumulative_end_epoch = cumulative_start_epoch + stage_epochs

        # Check if the entire stage was already completed
        if resumed_epoch >= cumulative_end_epoch:
            print(f"⏩ STAGE: {stage.upper()} (Already completed, skipping...)")
            cumulative_start_epoch = cumulative_end_epoch
            epoch_global = cumulative_end_epoch
            continue

        print(f"\n" + "="*50)
        print(f">>> STAGE: {stage.upper()}")
        print("="*50 + "\n")

        tr, va, te = make_loaders(data_root, stage=stage, class_to_idx=class_to_idx, args=args, loader_generator=loader_generator)
        batch_transform = BatchCurriculumTransform(stage=stage, device=device)

        for e in range(stage_epochs):
            epoch_global += 1
            if epoch_global <= resumed_epoch:
                continue

            t0 = time.time()
            if args.training_mode == "continuous_curriculum":
                eff_mat = min(args.maturation_epochs, total_epochs) if args.maturation_epochs > 0 else total_epochs
                stage_progress = min(1.0, (epoch_global - 1) / max(1, eff_mat - 1))
            else:
                stage_progress = (e + 1) / stage_epochs
            
            if hasattr(batch_transform, "set_progress"):
                batch_transform.set_progress(stage_progress)

            if hasattr(model, "set_developmental_stage"):
                model.set_developmental_stage(stage, progress=stage_progress)
            
            if hasattr(tr.dataset, "set_progress"):
                tr.dataset.set_progress(stage_progress)
            if hasattr(tr.dataset, "set_epoch"):
                tr.dataset.set_epoch(epoch_global)

            loss, acc = train_one_epoch(
                model, tr, opt, device,
                scaler=scaler, use_amp=use_amp,
                batch_transform=batch_transform,
                label_smoothing=args.label_smoothing
            )
            va_matched_acc, va_sharp_acc = eval_val_dual(
                model, va, device, batch_transform=batch_transform, use_amp=use_amp
            )
            va_acc = va_sharp_acc
            scheduler.step()

            current_lr = opt.param_groups[0]['lr']
            progress_str = f" (prog {stage_progress:.2f})" if args.training_mode == "continuous_curriculum" else ""
            epoch_line = (
                f"Epoch {epoch_global}/{total_epochs} | Stage {stage}{progress_str} | LR {current_lr:.6e} | "
                f"Loss {loss:.4f} | TrainAcc {acc:.4f} | ValMatched {va_matched_acc:.4f} | ValSharp {va_sharp_acc:.4f}"
            )
            print(epoch_line)

            dt = time.time() - t0
            row = {
                "epoch": epoch_global,
                "stage": stage,
                "loss": loss,
                "train_acc": acc,
                "val_acc": va_sharp_acc,
                "val_matched_acc": va_matched_acc,
                "val_sharp_acc": va_sharp_acc,
                "lr": current_lr,
                "sec": dt,
            }
            log.append(row)
            save_training_logs(run_path, log, epoch_line=epoch_line)
            is_best = va_acc > best_acc
            if is_best:
                best_acc = va_acc

            ckpt = {
                "epoch": epoch_global,
                "model": args.model,
                "state_dict": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if use_amp else None,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "loader_generator_state": loader_generator.get_state(),
                "best_acc": best_acc,
                "args": vars(args),
                "log": log,
                "class_to_idx": class_to_idx,
            }
            torch.save(ckpt, latest_path)

            if is_best:
                torch.save(ckpt, best_path)
                print(f"New BEST (global): {best_path} (ValAcc: {best_acc:.4f})")

            if args.save_every > 0 and (epoch_global % args.save_every == 0):
                periodic_path = os.path.join(run_path, f"epoch_{epoch_global:03d}.pt")
                periodic_ckpt = {
                    "epoch": epoch_global,
                    "stage": stage,
                    "model": args.model,
                    "state_dict": model.state_dict(),
                    "val_acc": va_sharp_acc,
                    "val_matched_acc": va_matched_acc,
                    "val_sharp_acc": va_sharp_acc,
                    "best_acc": best_acc,
                    "args": vars(args),
                    "class_to_idx": class_to_idx,
                }
                torch.save(periodic_ckpt, periodic_path)
                print(f"💾 Saved periodic checkpoint: {periodic_path}")

        cumulative_start_epoch = cumulative_end_epoch

    # Persist explicit last.pt alongside latest.pt and best.pt
    last_path = os.path.join(run_path, "last.pt")
    if os.path.exists(latest_path):
        import shutil
        shutil.copy2(latest_path, last_path)

    print("\nTraining complete evaluating on test set...")
    _, _, te = make_loaders(data_root, stage="mature", class_to_idx=class_to_idx, args=args, loader_generator=loader_generator)

    # 1. Evaluate with final model weights (Last Epoch)
    test_acc_last = eval_acc(model, te, device, use_amp=use_amp)

    # 2. Evaluate with best validation checkpoint (Best Val) and extract detailed predictions
    test_acc_best = test_acc_last
    test_details = None
    if os.path.exists(best_path):
        ckpt_best = safe_torch_load(best_path, map_location=device)
        model.load_state_dict(ckpt_best["state_dict"])
        test_acc_best, test_details = eval_acc(model, te, device, use_amp=use_amp, return_details=True)
    else:
        test_acc_last, test_details = eval_acc(model, te, device, use_amp=use_amp, return_details=True)

    print("\n" + "=" * 60)
    print("🎯 FINAL TEST EVALUATION RESULTS:")
    print(f"  • Test Acc (Best Val Checkpoint): {test_acc_best:.4f}")
    print(f"  • Test Acc (Last Epoch Weights):  {test_acc_last:.4f}")
    print("=" * 60 + "\n")

    # Save detailed predictions per sample if requested
    if getattr(args, "save_predictions", True) and test_details:
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        formatted_predictions = []
        for i, (pred_idx, true_idx, conf, corr) in enumerate(zip(
            test_details["predictions"],
            test_details["targets"],
            test_details["confidences"],
            test_details["correct"]
        )):
            formatted_predictions.append({
                "sample_idx": i,
                "true_class_idx": true_idx,
                "true_class_name": idx_to_class.get(true_idx, str(true_idx)),
                "predicted_class_idx": pred_idx,
                "predicted_class_name": idx_to_class.get(pred_idx, str(pred_idx)),
                "confidence": round(float(conf), 4),
                "is_correct": bool(corr)
            })

        preds_path = os.path.join(run_path, "predictions_test.json")
        with open(preds_path, "w") as f:
            json.dump(formatted_predictions, f, indent=2)
        print(f"📊 Detailed test predictions saved to: {preds_path}")

    summary = {
        "model": args.model,
        "training_mode": args.training_mode,
        "finetune_strategy": args.finetune_strategy,
        "v4_lr": args.v4_lr if args.finetune_strategy in ("v4_only", "v1_v2_v4") else None,
        "early_lr_ratio": early_lr_ratio_val if args.finetune_strategy == "v1_v2_v4" else None,
        "init_ckpt_path": init_ckpt_path,
        "orientation": args.orientation,
        "augmentation": args.augmentation,
        "seed": args.seed,
        "best_val_acc": best_acc,
        "best_val_sharp_acc": best_acc,
        "best_val_matched_acc": max([r.get("val_matched_acc", -1.0) for r in log], default=-1.0),
        "test_acc": test_acc_best,
        "test_acc_best": test_acc_best,
        "test_acc_last": test_acc_last,
        "epochs_total": total_epochs,
        "unfreeze_level": args.unfreeze_level,
        "v1_noise": args.v1_noise,
        "layer_summary": layer_summary,
        "args": vars(args),
    }

    summary_path = os.path.join(run_path, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Summary saved to: {summary_path}")
    return summary


if __name__ == "__main__":
    main()

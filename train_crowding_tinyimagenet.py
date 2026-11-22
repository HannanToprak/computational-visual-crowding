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
    PreGeneratedCanvasDataset,
    build_shared_class_mapping,
    validate_splits,
    save_class_mapping,
)
from models_tinyimagenet import VOneResNet18, BaselineResNet18, PureVOneResNet18
from stimuli_tinyimagenet import CurriculumTransform, BatchCurriculumTransform
from utils_tinyimagenet import set_seed, device_from_arg, ensure_dir, accuracy_from_logits

# ---- Split directory names (centralised) ----
SPLIT_TRAIN = "train"
SPLIT_VAL   = "val"
SPLIT_TEST  = "test"
ALL_SPLITS  = [SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST]


def get_args():
    p = argparse.ArgumentParser(description="Train TinyImageNet models on Crowding Stimuli Dataset (Controlled Benchmark)")
    p.add_argument("--model", choices=["biomimetic_vone_resnet18", "baseline", "pure_vone_resnet18"], default="baseline")
    p.add_argument("--root", default="/content/crowding_trainval_dataset", help="Root directory containing crowding dataset")
    p.add_argument("--orientation", choices=["vertical", "horizontal", "vertical_angled", "horizontal_angled"], default="vertical", help="Orientation subset (vertical / horizontal / vertical_angled / horizontal_angled)")
    p.add_argument("--canvas", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--opt", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--label_smoothing", type=float, default=0.1)

    # Augmentation options (Spatial transforms removed to strictly preserve crowding geometry)
    p.add_argument("--augmentation", choices=["none", "photometric"], default="none",
                   help="'none': 100% pure psychophysical stimulus. 'photometric': ColorJitter only (no spatial alteration).")

    # Training Mode & Budgets
    p.add_argument("--training_mode", choices=["curriculum", "continuous_curriculum", "standard"], default="curriculum")
    p.add_argument("--epochs_early", type=int, default=40)
    p.add_argument("--epochs_intermediate", type=int, default=40)
    p.add_argument("--epochs_mature", type=int, default=40)
    p.add_argument("--epochs_developing", type=int, default=0)
    p.add_argument("--epochs_standard", type=int, default=120) 

    p.add_argument("--run_dir", default="runs_crowding_compare")
    p.add_argument("--no_subfolder", action="store_true", help="Write all checkpoints and outputs directly into --run_dir without creating a subfolder")
    p.add_argument("--no_timestamp", action="store_true", help="Do not append timestamp to subfolder name (fixed name per model/seed)")
    
    # Unfreeze strategy
    p.add_argument("--unfreeze_level", choices=["none", "layer4", "layer34", "full"], default="none")
    p.add_argument("--backbone_lr_scale", type=float, default=0.01, help="Scale factor for backbone layers relative to base LR (default: 0.01)")
    p.add_argument("--vone_lr_scale", type=float, default=0.1, help="Scale factor for VOne trainable layers relative to base LR (default: 0.1 for fine-tuning)")
    p.add_argument("--v1_noise", choices=["on", "off"], default="on", help="Toggle V1 neuronal noise")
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
    p.add_argument("--bg_path", default="/content/background.png", help="Path to background template for dynamic dataset (default: /content/background.png)")

    # Pretrained Isolated Weight Initialization
    p.add_argument("--init_weights", default=None, help="Explicit path to a pretrained isolated checkpoint (.pt) to initialize weights")
    p.add_argument("--init_runs_dir", default=None, help="Root directory containing isolated seed runs (e.g. /content/drive/MyDrive/runs_compare/seed). Automatically resolves matching checkpoint for (model, seed)")
    p.add_argument("--init_mode_match", choices=["same", "standard"], default="same",
                   help="'same': matches training_mode (standard->standard, curriculum->curriculum); 'standard': always initializes from standard isolated checkpoint")

    # Training Acceleration (AMP & cuDNN)
    p.add_argument("--amp", action="store_true", default=True, help="Enable Automatic Mixed Precision (AMP) on CUDA (default: True)")
    p.add_argument("--no_amp", dest="amp", action="store_false", help="Disable Automatic Mixed Precision (AMP)")
    p.add_argument("--save_predictions", action="store_true", default=True, help="Save detailed predictions (class names, confidences, errors) to predictions_test.json")

    return p.parse_args()


def safe_torch_load(path, map_location=None):
    """Safely load checkpoints across PyTorch versions, handling PyTorch 2.6 weights_only default."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_data_root(root_arg: str, orientation: str) -> Path:
    """Robustly locate the directory containing train/val/test splits for the given orientation."""
    base_orientation = "vertical" if "vertical" in orientation else "horizontal"
    root_p = Path(root_arg)
    candidates = [
        root_p / orientation,
        root_p / base_orientation,
        root_p / "crowding_trainval_dataset" / orientation,
        root_p / "crowding_trainval_dataset" / base_orientation,
        root_p / "crowding_trainval_dataset" / "crowding_trainval_dataset" / orientation,
        root_p / "crowding_trainval_dataset" / "crowding_trainval_dataset" / base_orientation,
        root_p,  # in case user directly passed /content/.../vertical
        Path("/content") / orientation,
        Path("/content") / base_orientation,
        Path("/content") / "crowding_trainval_dataset" / orientation,
        Path("/content") / "crowding_trainval_dataset" / base_orientation,
        Path("/content") / "crowding_trainval_dataset" / "crowding_trainval_dataset" / orientation,
        Path("/content") / "crowding_trainval_dataset" / "crowding_trainval_dataset" / base_orientation,
    ]
    for cand in candidates:
        if (cand / "train").exists() and (cand / "val").exists():
            return cand

    # Deep recursive search fallback
    for search_root in [root_p, Path("/content")]:
        if search_root.exists():
            matches = list(search_root.rglob(f"{orientation}/train")) or list(search_root.rglob(f"{base_orientation}/train"))
            if matches:
                return matches[0].parent

    raise FileNotFoundError(
        f"Could not locate '{orientation}/train' and '{orientation}/val' under root '{root_arg}'.\n"
        f"Please verify your dataset extraction directory."
    )


def make_loaders(data_root: Path, stage: str, class_to_idx: dict, args, loader_generator=None):
    """Create train / val / test DataLoaders with a *shared* class mapping.
    Uses the persistent loader_generator to guarantee continuous shuffle states across epochs & resume.
    """
    train_transforms = []
    if args.augmentation == "photometric":
        # Only non-spatial photometric variation (brightness, contrast, saturation, hue)
        train_transforms.append(transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1))

    # ToTensor leaves tensor in [0, 1] on CPU (CurriculumTransform + Normalize are GPU-accelerated)
    train_transforms.append(transforms.ToTensor())
    transform_train = transforms.Compose(train_transforms)
    
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if getattr(args, "dataset_mode", "static") == "dynamic":
        from dynamic_datasets_tinyimagenet import DynamicCrowdingDataset
        raw_root = getattr(args, "raw_root", None) or data_root
        if str(raw_root).rstrip("/").endswith(f"/{SPLIT_TRAIN}"):
            raw_root = Path(raw_root).parent
        target_dir = getattr(args, "run_path", None) or args.run_dir
        manifest_dir = Path(target_dir) / "dynamic_train_manifests"
        scale_mode = getattr(args, "scale_mode", "full")
        ds_tr = DynamicCrowdingDataset(
            source_root=raw_root,
            split=SPLIT_TRAIN,
            canvas_size=320,
            samples_per_epoch=36000,
            orientation=args.orientation,
            similarity_mode=getattr(args, "similarity_mode", "uniform"),
            scale_mode=scale_mode,
            bg_path=getattr(args, "bg_path", None),
            seed=args.seed,
            transform=transform_train,
            class_to_idx=class_to_idx,
            manifest_dir=manifest_dir
        )
    else:
        scale_filter = "sc1_0" if getattr(args, "scale_mode", "full") == "full" else None
        ds_tr = PreGeneratedCanvasDataset(root=data_root, split=SPLIT_TRAIN, transform=transform_train, class_to_idx=class_to_idx, scale_filter=scale_filter)
    scale_filter = "sc1_0" if getattr(args, "scale_mode", "full") == "full" else None
    ds_va = PreGeneratedCanvasDataset(root=data_root, split=SPLIT_VAL,   transform=transform_val,   class_to_idx=class_to_idx, scale_filter=scale_filter)
    ds_te = PreGeneratedCanvasDataset(root=data_root, split=SPLIT_TEST,  transform=transform_val,   class_to_idx=class_to_idx, scale_filter=scale_filter)
    
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    tr = DataLoader(
        ds_tr,
        batch_size=args.batch,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=loader_generator,
        persistent_workers=False,
    )
    va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=False)
    te = DataLoader(ds_te, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=False)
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
    model.apply(set_frozen_bn_eval)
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


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device(device_from_arg(args.device))
    is_cuda = (device.type == "cuda")

    # Performance optimization: enable cuDNN auto-tuner on CUDA
    if is_cuda:
        torch.backends.cudnn.benchmark = True

    # Automatic Mixed Precision (AMP) setup
    use_amp = bool(args.amp and is_cuda)
    scaler = get_grad_scaler("cuda", enabled=use_amp)

    # Persistent generator for DataLoader shuffle continuity across stages & resume
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    data_root = resolve_data_root(args.root, args.orientation)
    print("=" * 75)
    print("🚀 Crowding Training (TinyImageNet Controlled Benchmark)")
    print(f"   Model          : {args.model}")
    print(f"   Training Mode  : {args.training_mode}")
    print(f"   Orientation    : {args.orientation}")
    print(f"   Augmentation   : {args.augmentation}")
    print(f"   Unfreeze Level : {args.unfreeze_level}")
    print(f"   Scale Mode     : {args.scale_mode.upper()} ({'Pure Crowding (1.0 Full Scale Only)' if args.scale_mode == 'full' else '5 Scales (0.2 - 1.0)'})")
    print(f"   Optimizer      : {args.opt.upper()} | LR: {args.lr} | Weight Decay: {args.weight_decay}")
    if args.model != "baseline":
        print(f"   VOne LR Scale  : {args.vone_lr_scale} (Effective VOne LR: {args.lr * args.vone_lr_scale:.6e})")
    print(f"   Batch Size     : {args.batch} | Seed: {args.seed}")
    print(f"   Acceleration   : AMP: {'ON (FP16 autocast)' if use_amp else 'OFF (FP32)'} | cuDNN Benchmark: {'ON' if is_cuda else 'OFF'}")
    print(f"   Detected Data  : {data_root}")
    print("=" * 75)

    import glob
    fixed_name = f"{args.model}_{args.training_mode}_{args.orientation}_seed{args.seed}_noise{args.v1_noise}"
    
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
            "model", "training_mode", "orientation",
            "opt", "lr", "weight_decay", "batch",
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

    # -------- SHARED CLASS MAPPING (critical fix) --------
    class_to_idx = build_shared_class_mapping(data_root, ALL_SPLITS)
    num_classes = len(class_to_idx)
    args.num_classes = num_classes
    print(f"\n🔑 Shared class mapping: {num_classes} classes")
    validate_splits(data_root, ALL_SPLITS)

    # Persist the mapping for reproducibility
    mapping_path = os.path.join(run_path, "class_to_idx.json")
    save_class_mapping(class_to_idx, mapping_path)

    # -------- MODEL (num_classes derived from shared mapping) --------
    if args.model == "biomimetic_vone_resnet18":
        model = VOneResNet18(num_classes=num_classes, dropout=args.dropout)
        if args.v1_noise == "off":
            model.v1.noise_mode = None
    elif args.model == "pure_vone_resnet18":
        model = PureVOneResNet18(num_classes=num_classes, dropout=args.dropout)
        if args.v1_noise == "off":
            model.v1.noise_mode = None
    else:
        model = BaselineResNet18(num_classes=num_classes, dropout=args.dropout)
        
    model.to(device)

    # -------- PRETRAINED ISOLATED WEIGHT INITIALIZATION --------
    init_ckpt_path = None
    if args.init_weights:
        init_ckpt_path = args.init_weights
    elif args.init_runs_dir:
        # Determine mode string to match
        mode_str = args.training_mode if args.init_mode_match == "same" else "standard"
        if mode_str == "continuous_curriculum":
            mode_str = "standard"
        patterns_to_try = [
            os.path.join(args.init_runs_dir, f"{args.model}_{mode_str}_seed{args.seed}_noise{args.v1_noise}_*"),
            os.path.join(args.init_runs_dir, f"{args.model}_{mode_str}_seed{args.seed}_*"),
            os.path.join(args.init_runs_dir, f"{args.model}_*seed{args.seed}*"),
        ]
        for pat in patterns_to_try:
            matching = sorted(glob.glob(pat))
            for d in reversed(matching):
                cand = os.path.join(d, "best.pt")
                if os.path.exists(cand):
                    init_ckpt_path = cand
                    break
            if init_ckpt_path:
                break

        if not init_ckpt_path:
            raise FileNotFoundError(
                f"❌ Could not find matching isolated checkpoint in '{args.init_runs_dir}' "
                f"for model='{args.model}', mode='{mode_str}', seed={args.seed}"
            )

    if init_ckpt_path and not resume_dir:
        print(f"\n📥 Loading initial weights from isolated checkpoint:")
        print(f"   -> {init_ckpt_path}")
        init_ckpt = safe_torch_load(init_ckpt_path, map_location=device)
        state_dict = init_ckpt["state_dict"] if "state_dict" in init_ckpt else init_ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"✅ Initial isolated weights successfully loaded into {args.model}!")
        if missing:
            print(f"   ℹ️ Missing keys (expected for new components): {len(missing)} keys")
        if unexpected:
            print(f"   ℹ️ Unexpected keys: {len(unexpected)} keys")
    
    # 🔥 Centralized Unfreeze & Discriminative LR Logic (Matching Reference)
    backend = model.m if args.model == "baseline" else model.resnet.m
    for name, param in backend.named_parameters():
        if not name.startswith("fc"):
            param.requires_grad = False
            
    # Unfreeze specific layers based on user choice
    if args.unfreeze_level in ["layer4", "layer34", "full"]:
        for param in backend.layer4.parameters(): param.requires_grad = True
    if args.unfreeze_level in ["layer34", "full"]:
        for param in backend.layer3.parameters(): param.requires_grad = True
    if args.unfreeze_level == "full":
        for param in backend.layer2.parameters(): param.requires_grad = True
        for param in backend.layer1.parameters(): param.requires_grad = True
        if hasattr(backend, "conv1"):
            for param in backend.conv1.parameters(): param.requires_grad = True
        if hasattr(backend, "bn1"):
            for param in backend.bn1.parameters(): param.requires_grad = True

    # Build Discriminative LR Parameter Groups
    param_groups = []
    
    # FC Layer (always trained with base LR)
    param_groups.append({"params": backend.fc.parameters(), "lr": args.lr, "weight_decay": args.weight_decay})
    
    # VOneNet Custom Trainable Layers (v2, v4, adapter, adapter_bn) trained with fine-tuning scaled LR
    vone_lr = args.lr * args.vone_lr_scale
    if args.model == "biomimetic_vone_resnet18":
        vone_params = list(model.v2.parameters()) + list(model.v4.parameters()) + list(model.adapter.parameters()) + list(model.adapter_bn.parameters())
        param_groups.append({"params": vone_params, "lr": vone_lr, "weight_decay": args.weight_decay})
    elif args.model == "pure_vone_resnet18":
        vone_params = list(model.adapter.parameters()) + list(model.adapter_bn.parameters())
        param_groups.append({"params": vone_params, "lr": vone_lr, "weight_decay": args.weight_decay})

    # ResNet Layers (Discriminative fine-tuning with scaled LR)
    if args.unfreeze_level in ["layer4", "layer34", "full"]:
        param_groups.append({"params": backend.layer4.parameters(), "lr": args.lr * args.backbone_lr_scale, "weight_decay": args.weight_decay})
    if args.unfreeze_level in ["layer34", "full"]:
        param_groups.append({"params": backend.layer3.parameters(), "lr": args.lr * args.backbone_lr_scale, "weight_decay": args.weight_decay * 0.5})
    if args.unfreeze_level == "full":
        param_groups.append({"params": backend.layer2.parameters(), "lr": args.lr * args.backbone_lr_scale * 0.5, "weight_decay": args.weight_decay * 0.2})
        param_groups.append({"params": backend.layer1.parameters(), "lr": args.lr * args.backbone_lr_scale * 0.5, "weight_decay": args.weight_decay * 0.2})
        if hasattr(backend, "conv1"):
            param_groups.append({"params": backend.conv1.parameters(), "lr": args.lr * args.backbone_lr_scale * 0.2, "weight_decay": args.weight_decay * 0.2})
        if hasattr(backend, "bn1"):
            param_groups.append({"params": backend.bn1.parameters(), "lr": args.lr * args.backbone_lr_scale * 0.2, "weight_decay": args.weight_decay * 0.2})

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
                stage_progress = (epoch_global - 1) / max(1, total_epochs - 1)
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
            va_acc = eval_acc(model, va, device, use_amp=use_amp)
            scheduler.step()
            
            current_lr = opt.param_groups[0]['lr']
            progress_str = f" (prog {stage_progress:.2f})" if args.training_mode == "continuous_curriculum" else ""
            print(f"Epoch {epoch_global}/{total_epochs} | Stage {stage}{progress_str} | LR {current_lr:.6e} | Loss {loss:.4f} | TrainAcc {acc:.4f} | ValAcc {va_acc:.4f}")

            dt = time.time() - t0
            row = {"epoch": epoch_global, "stage": stage, "loss": loss, "train_acc": acc, "val_acc": va_acc, "lr": current_lr, "sec": dt}
            log.append(row)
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

        cumulative_start_epoch = cumulative_end_epoch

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
        "orientation": args.orientation,
        "augmentation": args.augmentation,
        "seed": args.seed,
        "best_val_acc": best_acc,
        "test_acc": test_acc_best,
        "test_acc_best": test_acc_best,
        "test_acc_last": test_acc_last,
        "epochs_total": total_epochs,
        "unfreeze_level": args.unfreeze_level,
        "v1_noise": args.v1_noise,
        "args": vars(args),
    }

    summary_path = os.path.join(run_path, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()

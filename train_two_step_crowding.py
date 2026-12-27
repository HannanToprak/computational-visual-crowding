"""
train_two_step_crowding.py
==========================
End-to-End Two-Step Cortical Training Pipeline for Visual Crowding.

Implements two 2-step training strategies for Extended VOneNet and CORnet-S
(sharing the exact same ResNet-18 backend):

  STEP 1 (Isolated Object Pretraining):
    - Models: extended_vonenet, cornet_s
    - Modes : BOTH biomimetic (developmental curriculum) AND standard (mature)
    - Data  : Isolated object stimuli

  STEP 2 (Crowding Fine-Tuning — ALWAYS standard / mature mode):
    - Initialized from BOTH Step 1 biomimetic AND Step 1 standard checkpoints
      (inheriting exact Step 1 class_to_idx so frozen FC readout stays aligned).
    - Strategy 1 (`v4_only`):
        * Train ONLY V4 layer at low LR (`--step2_v4_lr`, default 1e-4) on crowding images.
        * V1, V2, adapter, adapter_bn, ResNet-18 backbone, and FC are strictly FROZEN.
    - Strategy 2 (`v1_v2_v4`):
        * Train V1, V2, V4 on crowding images with differential LRs:
            - V4 LR = `--step2_v4_lr` (default 1e-4)
            - V1 & V2 LR = `V4 LR * --step2_early_lr_ratio` (e.g. 1/2 or 1/3 of V4 LR)
            - In Extended VOneNet, V1 is a fixed Gabor filter bank and remains frozen.
            - adapter, adapter_bn, ResNet-18 backbone, and FC are strictly FROZEN.

Example (Colab / GPU):
    python train_two_step_crowding.py \\
        --phase all \\
        --models extended_vonenet cornet_s \\
        --isolated_root /content/isolated_canvas_dataset \\
        --crowding_root /content/crowding_trainval_dataset \\
        --orientation vertical \\
        --step2_v4_lr 1e-4 \\
        --step2_early_lr_ratio 1/3 \\
        --seeds 0 \\
        --out_dir /content/drive/MyDrive/runs_two_step_crowding
"""

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from datasets_tinyimagenet import (
    build_shared_class_mapping,
    detect_split_names,
    resolve_isolated_root,
    save_class_mapping,
    validate_splits,
)
from models_tinyimagenet import (
    ALL_MODEL_CHOICES,
    build_model,
    configure_training_strategy,
    normalize_model_name,
    parse_ratio,
    print_trainable_summary,
)
from stimuli_tinyimagenet import BatchCurriculumTransform
from train_crowding_tinyimagenet import (
    eval_acc,
    eval_val_dual,
    get_grad_scaler,
    make_loaders,
    resolve_data_root,
    resolve_data_target,
    safe_torch_load,
    train_one_epoch,
)
from utils_tinyimagenet import device_from_arg, ensure_dir, save_training_logs, set_seed


def get_args(argv=None):
    p = argparse.ArgumentParser(description="Two-Step Cortical Crowding Training Pipeline (Extended VOneNet, CORnet-Z & CORnet-S)")

    # Pipeline scope
    p.add_argument("--phase", choices=["all", "step1", "step2"], default="all",
                   help="'step1': isolated only; 'step2': crowding fine-tuning only; 'all': Step 1 -> Step 2 end-to-end")
    p.add_argument("--models", nargs="+", choices=ALL_MODEL_CHOICES, default=["extended_vonenet", "cornet_z"],
                   help="Models to run (default: extended_vonenet cornet_z)")
    p.add_argument("--step1_modes", nargs="+", choices=["biomimetic", "standard"], default=["biomimetic", "standard"],
                   help="Step 1 training regimes (default: biomimetic standard)")
    p.add_argument("--step2_strategies", nargs="+", choices=["v4_only", "v1_v2_v4"], default=["v4_only", "v1_v2_v4"],
                   help="Step 2 crowding fine-tuning strategies (default: v4_only v1_v2_v4)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="Random seeds to run (default: [0])")

    # Datasets
    p.add_argument("--isolated_root", default="/content/isolated_dataset",
                   help="Root directory of isolated object dataset for Step 1 (auto-detects train/val/test or canvas_stimuli_*_320)")
    p.add_argument("--isolated_scale_mode", choices=["all", "full"], default="all",
                   help="Scale filter for Step 1 isolated dataset ('all': all pngs, 'full': only 'sc1_0')")
    p.add_argument("--isolated_include_filter", default=None,
                   help="Optional substring filter for Step 1 (e.g. 'isolated' if pointing at a mixed dataset)")
    p.add_argument("--crowding_root", default="/content/crowding_trainval_dataset",
                   help="Root directory of crowding dataset for Step 2")
    p.add_argument("--crowding_scale_mode", choices=["full", "all"], default="full",
                   help="Scale filter for Step 2 crowding dataset ('full': sc1_0 only, 'all': all scales)")
    p.add_argument("--step2_dataset_mode", choices=["static", "dynamic"], default="static",
                   help="Step 2 train dataset mode ('static': pre-generated files; 'dynamic': on-the-fly online sampling from --raw_root)")
    p.add_argument("--raw_root", default=None,
                   help="Root directory of raw cutouts for Step 2 dynamic dataset (e.g. /content/really_final_dataset_split)")
    p.add_argument("--similarity_mode", choices=["uniform", "balanced"], default="uniform",
                   help="Flanker similarity mode for Step 2 dynamic dataset (default: uniform)")
    p.add_argument("--bg_path", default="/content/background.png",
                   help="Path to background template for Step 2 dynamic dataset (default: /content/background.png)")
    p.add_argument("--exclude_isolated_in_step2", action="store_true", default=False,
                   help="If set, excludes filenames containing 'isolated' or 'sp0' during Step 2 crowding training")
    p.add_argument("--step2_isolated_only", action="store_true", default=False,
                   help="Continued-isolated causal control for Step 2 (RQ1 Exp. 1): identical init, frozen layers, LR, epochs, and 36,000 samples/epoch step count, but 100%% isolated targets (0%% flankers)")
    p.add_argument("--orientation", choices=["mixed", "vertical", "horizontal", "vertical_angled", "horizontal_angled"], default="mixed",
                   help="Crowding orientation subset for Step 2 ('mixed' = 50%% vertical + 50%% horizontal; default: mixed)")

    # Step 1 hyperparameters (Isolated Object Pretraining)
    p.add_argument("--biomimetic_mode", choices=["curriculum", "continuous_curriculum"], default="continuous_curriculum",
                   help="Curriculum schedule used for Step 1 'biomimetic' mode (default: continuous_curriculum)")
    p.add_argument("--maturation_epochs", type=int, default=80,
                   help="Epoch at which continuous_curriculum reaches progress=1.0 (full maturity), followed by mature plateau (default: 80)")
    p.add_argument("--step1_ckpt_type", choices=["last", "best"], default="last",
                   help="Which Step 1 checkpoint initializes Step 2 ('last': last.pt/latest.pt, 'best': best.pt; default: last)")
    p.add_argument("--step1_lr", type=float, default=1e-3, help="Base LR for Step 1 isolated training (default: 1e-3)")
    p.add_argument("--step1_cortical_lr_scale", type=float, default=1.0,
                   help="LR scale for cortical V1/V2/V4 + adapter in Step 1 from-scratch training (default: 1.0)")
    p.add_argument("--step1_unfreeze_level", choices=["none", "layer4", "layer34", "full"], default="none",
                   help="ResNet-18 backend unfreeze level in Step 1 (default: none = FC-only backend)")
    p.add_argument("--step1_backbone_lr_scale", type=float, default=0.01)
    p.add_argument("--step1_epochs_early", type=int, default=40)
    p.add_argument("--step1_epochs_intermediate", type=int, default=40)
    p.add_argument("--step1_epochs_mature", type=int, default=40)
    p.add_argument("--step1_epochs_standard", type=int, default=120)

    # Step 2 hyperparameters (Crowding Fine-Tuning — ALWAYS standard / mature mode)
    p.add_argument("--step2_epochs", type=int, default=40, help="Epochs for Step 2 crowding fine-tuning (default: 40)")
    p.add_argument("--step2_v4_lr", type=float, default=1e-4, help="Low learning rate for V4 in Step 2 (default: 1e-4)")
    p.add_argument("--step2_early_lr_ratio", type=str, default="1/3",
                   help="V1 & V2 LR ratio relative to V4 LR in Strategy 2 (e.g. '1/2', '0.5', '1/3'; default: '1/3')")

    # Shared training options
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--opt", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--step1_augmentation", choices=["isolated", "photometric", "none"], default="isolated",
                   help="Step 1 isolated data augmentation ('isolated': Flip+Rot15+Affine+ColorJitter matching train_really_new_tinyimagenet.py; default: isolated)")
    p.add_argument("--step2_augmentation", choices=["none", "photometric"], default="none",
                   help="Step 2 crowding data augmentation (NO spatial transforms to strictly preserve crowding geometry; default: none)")
    p.add_argument("--augmentation", choices=["none", "photometric", "isolated"], default=None,
                   help="Optional legacy override for --step1_augmentation (if set explicitly)")
    p.add_argument("--v1_noise", choices=["on", "off"], default="on",
                   help="Toggle V1 neuronal noise for Extended VOneNet / VOneNet")
    p.add_argument("--device", default="auto")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no_amp", dest="amp", action="store_false")
    p.add_argument("--no_pretrained", dest="pretrained", action="store_false", default=True,
                   help="Do not download ImageNet pretrained weights for ResNet-18 (useful for offline smoke tests)")
    p.add_argument("--resume", choices=["auto", "none"], default="auto")
    p.add_argument("--save_predictions", action="store_true", default=True)
    p.add_argument("--save_every", type=int, default=10,
                   help="Save periodic checkpoint epoch_XXX.pt every N epochs in addition to best.pt and latest.pt (0 to disable, default: 10)")

    # Output paths
    p.add_argument("--out_dir", default="runs_two_step_crowding", help="Top-level output directory")
    p.add_argument("--step1_dir", default=None, help="Optional explicit directory for Step 1 runs (default: <out_dir>/step1_isolated)")
    p.add_argument("--step2_dir", default=None, help="Optional explicit directory for Step 2 runs (default: <out_dir>/step2_crowding)")

    return p.parse_args(argv)


def _step1_run_name(model_name: str, step1_mode: str, seed: int, v1_noise: str) -> str:
    noise_tag = f"_noise{v1_noise}" if model_name in ("extended_vonenet", "vonenet") else ""
    return f"{model_name}_step1_{step1_mode}_seed{seed}{noise_tag}"


def _step2_run_name(model_name: str, step1_mode: str, strategy: str, early_ratio: float,
                    orientation: str, seed: int, v1_noise: str, isolated_only: bool = False) -> str:
    if strategy == "v4_only":
        strat_tag = "s2v4only"
    else:
        strat_tag = f"s2v1v2v4_r{early_ratio:.2f}"
    noise_tag = f"_noise{v1_noise}" if model_name in ("extended_vonenet", "vonenet") else ""
    cond_tag = "isocontrol" if isolated_only else orientation
    return f"{model_name}_s1{step1_mode}_{strat_tag}_std_{cond_tag}_seed{seed}{noise_tag}"


def _run_training_job(
    *,
    run_path: str,
    model_name: str,
    data_root: Path,
    splits: tuple,
    stages_to_run: list,
    training_mode: str,
    strategy: str,
    seed: int,
    device: torch.device,
    use_amp: bool,
    loader_args: SimpleNamespace,
    opt_name: str,
    base_lr: float,
    weight_decay: float,
    unfreeze_level: str,
    backbone_lr_scale: float,
    cortical_lr_scale: float,
    v4_lr: float,
    early_lr_ratio: float,
    dropout: float,
    label_smoothing: float,
    v1_noise: str,
    pretrained: bool,
    resume_mode: str,
    save_predictions: bool,
    save_every: int = 10,
    maturation_epochs: int = 80,
    init_ckpt_path: str = None,
    metadata: dict = None,
) -> dict:
    """Execute one complete training job (Step 1 or Step 2) with resume, best/latest checkpointing,
    and test evaluation."""
    ensure_dir(run_path)
    summary_path = os.path.join(run_path, "summary.json")
    best_path = os.path.join(run_path, "best.pt")
    latest_path = os.path.join(run_path, "latest.pt")
    last_path = os.path.join(run_path, "last.pt")

    if resume_mode == "auto" and os.path.exists(summary_path) and (os.path.exists(last_path) or os.path.exists(best_path)):
        print(f"⏩ Already completed, skipping: {run_path}")
        with open(summary_path, "r") as f:
            return json.load(f)

    set_seed(seed)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)

    # Load init checkpoint (Step 2) if provided
    init_ckpt = None
    if init_ckpt_path is not None:
        if not os.path.exists(init_ckpt_path):
            raise FileNotFoundError(f"Required Step 1 checkpoint not found: {init_ckpt_path}")
        init_ckpt = safe_torch_load(init_ckpt_path, map_location="cpu")

    # Shared class mapping (Step 2 inherits Step 1's exact class_to_idx!)
    if init_ckpt is not None and isinstance(init_ckpt, dict) and "class_to_idx" in init_ckpt:
        class_to_idx = init_ckpt["class_to_idx"]
        print(f"🔑 Inherited Step 1 class mapping ({len(class_to_idx)} classes) from {init_ckpt_path}")
    else:
        if isinstance(data_root, dict):
            all_classes = set()
            for r in data_root.values():
                all_classes.update(build_shared_class_mapping(r, list(splits)).keys())
            class_to_idx = {cls: i for i, cls in enumerate(sorted(all_classes))}
        else:
            class_to_idx = build_shared_class_mapping(data_root, list(splits))
        print(f"🔑 Built shared class mapping ({len(class_to_idx)} classes) from {data_root}")

    if isinstance(data_root, dict):
        for ori_name, r in data_root.items():
            print(f"Validating splits for orientation '{ori_name}': {r}")
            validate_splits(r, list(splits))
    else:
        validate_splits(data_root, list(splits))
    save_class_mapping(class_to_idx, os.path.join(run_path, "class_to_idx.json"))
    num_classes = len(class_to_idx)

    # Instantiate model
    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
        v1_noise=v1_noise,
    )
    model.to(device)

    is_resuming = (resume_mode == "auto" and os.path.exists(latest_path) and not os.path.exists(summary_path))
    if init_ckpt is not None and not is_resuming:
        state_dict = init_ckpt["state_dict"] if isinstance(init_ckpt, dict) and "state_dict" in init_ckpt else init_ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=True)
        print(f"📥 Loaded Step 1 weights into {model_name} (strict=True, missing={len(missing)}, unexpected={len(unexpected)})")

    # Configure freezing & discriminative learning rates
    param_groups, layer_summary = configure_training_strategy(
        model=model,
        model_name=model_name,
        strategy=strategy,
        base_lr=base_lr,
        weight_decay=weight_decay,
        unfreeze_level=unfreeze_level,
        backbone_lr_scale=backbone_lr_scale,
        cortical_lr_scale=cortical_lr_scale,
        v4_lr=v4_lr,
        early_lr_ratio=early_lr_ratio,
    )
    print_trainable_summary(layer_summary, title=f"{os.path.basename(run_path)} | strategy={strategy}")

    if opt_name == "sgd":
        opt = torch.optim.SGD(param_groups, momentum=0.9, nesterov=True)
    else:
        opt = torch.optim.AdamW(param_groups)

    total_epochs = sum(e for _, e in stages_to_run)
    scaler = get_grad_scaler("cuda", enabled=use_amp)

    def cosine_lambda(epoch):
        min_factor = 0.01
        cos = 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, total_epochs)))
        return min_factor + (1.0 - min_factor) * cos

    scheduler = LambdaLR(opt, lr_lambda=cosine_lambda)

    log = []
    epoch_global = 0
    best_acc = -1.0
    resumed_epoch = 0

    if is_resuming:
        print(f"🔄 Resuming incomplete job from {latest_path}...")
        ckpt = safe_torch_load(latest_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt and use_amp and ckpt["scaler_state"] is not None:
            try:
                scaler.load_state_dict(ckpt["scaler_state"])
            except Exception:
                pass
        log = ckpt.get("log", [])
        best_acc = ckpt.get("best_acc", max([r.get("val_acc", -1.0) for r in log], default=-1.0))
        resumed_epoch = ckpt.get("epoch", log[-1]["epoch"] if log else 0)
        try:
            if "torch_rng_state" in ckpt:
                s = ckpt["torch_rng_state"]
                torch.set_rng_state(s.to(dtype=torch.uint8, device="cpu") if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.uint8))
            if "cuda_rng_state" in ckpt and torch.cuda.is_available() and ckpt["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
            if "python_rng_state" in ckpt:
                random.setstate(ckpt["python_rng_state"])
            if "numpy_rng_state" in ckpt:
                np.random.set_state(ckpt["numpy_rng_state"])
            if "loader_generator_state" in ckpt:
                lgs = ckpt["loader_generator_state"]
                loader_generator.set_state(lgs.to(dtype=torch.uint8, device="cpu") if isinstance(lgs, torch.Tensor) else torch.tensor(lgs, dtype=torch.uint8))
        except Exception as e:
            print(f"⚠️ Partial RNG restore ({e}), continuing.")
        print(f"🔄 Resumed at epoch {resumed_epoch}/{total_epochs} (best_val_acc={best_acc:.4f})")

    saved_meta = dict(metadata or {})
    saved_meta.update({
        "model": model_name,
        "training_mode": training_mode,
        "strategy": strategy,
        "seed": seed,
        "dropout": dropout,
        "v1_noise": v1_noise,
        "num_classes": num_classes,
    })

    cumulative_start_epoch = 0
    for stage, stage_epochs in stages_to_run:
        cumulative_end_epoch = cumulative_start_epoch + stage_epochs
        if resumed_epoch >= cumulative_end_epoch:
            print(f"⏩ STAGE {stage.upper()} already completed, skipping.")
            cumulative_start_epoch = cumulative_end_epoch
            epoch_global = cumulative_end_epoch
            continue

        print(f"\n{'='*55}\n>>> STAGE: {stage.upper()} ({stage_epochs} epochs)\n{'='*55}")
        tr, va, te = make_loaders(data_root, stage=stage, class_to_idx=class_to_idx, args=loader_args,
                                  loader_generator=loader_generator, splits=splits)
        if len(tr.dataset) == 0:
            raise RuntimeError(
                f"Training dataset at '{data_root}/{splits[0]}' yielded 0 images! "
                f"Check scale_mode='{loader_args.scale_mode}' / include_filter / exclude_isolated."
            )
        batch_transform = BatchCurriculumTransform(stage=stage, device=device)

        for e in range(stage_epochs):
            epoch_global += 1
            if epoch_global <= resumed_epoch:
                continue

            t0 = time.time()
            if training_mode == "continuous_curriculum":
                eff_mat = min(maturation_epochs, total_epochs) if maturation_epochs > 0 else total_epochs
                stage_progress = min(1.0, (epoch_global - 1) / max(1, eff_mat - 1))
            else:
                stage_progress = (e + 1) / max(1, stage_epochs)

            if hasattr(batch_transform, "set_progress"):
                batch_transform.set_progress(stage_progress)
            if hasattr(model, "set_developmental_stage"):
                model.set_developmental_stage(stage, progress=stage_progress)
            if hasattr(tr.dataset, "set_progress"):
                tr.dataset.set_progress(stage_progress)
            if hasattr(tr.dataset, "set_epoch"):
                tr.dataset.set_epoch(epoch_global)

            loss, tr_acc = train_one_epoch(
                model, tr, opt, device,
                scaler=scaler, use_amp=use_amp,
                batch_transform=batch_transform,
                label_smoothing=label_smoothing,
            )
            va_matched_acc, va_sharp_acc = eval_val_dual(
                model, va, device, batch_transform=batch_transform, use_amp=use_amp
            )
            va_acc = va_sharp_acc
            scheduler.step()

            group_lrs = {g.get("name", f"g{i}"): g["lr"] for i, g in enumerate(opt.param_groups)}
            lr_display = " | ".join(f"{k}:{v:.2e}" for k, v in group_lrs.items())
            epoch_line = (
                f"Epoch {epoch_global:3d}/{total_epochs} | {stage:<12} | {lr_display} | "
                f"Loss {loss:.4f} | Train {tr_acc:.4f} | ValMatched {va_matched_acc:.4f} | ValSharp {va_sharp_acc:.4f}"
            )
            print(epoch_line)

            dt = time.time() - t0
            log.append({
                "epoch": epoch_global,
                "stage": stage,
                "loss": loss,
                "train_acc": tr_acc,
                "val_acc": va_sharp_acc,
                "val_matched_acc": va_matched_acc,
                "val_sharp_acc": va_sharp_acc,
                "lrs": group_lrs,
                "sec": dt,
            })
            save_training_logs(run_path, log, epoch_line=epoch_line)

            is_best = va_acc > best_acc
            if is_best:
                best_acc = va_acc

            ckpt = {
                "epoch": epoch_global,
                "model": model_name,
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
                "args": saved_meta,
                "log": log,
                "class_to_idx": class_to_idx,
            }
            torch.save(ckpt, latest_path)
            if is_best:
                torch.save(ckpt, best_path)
                print(f"⭐ New BEST: {best_path} (ValAcc: {best_acc:.4f})")
            if save_every > 0 and (epoch_global % save_every == 0):
                periodic_path = os.path.join(run_path, f"epoch_{epoch_global:03d}.pt")
                periodic_ckpt = {
                    "epoch": epoch_global,
                    "stage": stage,
                    "model": model_name,
                    "state_dict": model.state_dict(),
                    "val_acc": va_sharp_acc,
                    "val_matched_acc": va_matched_acc,
                    "val_sharp_acc": va_sharp_acc,
                    "best_acc": best_acc,
                    "args": saved_meta,
                    "class_to_idx": class_to_idx,
                }
                torch.save(periodic_ckpt, periodic_path)
                print(f"💾 Saved periodic checkpoint: {periodic_path}")

        cumulative_start_epoch = cumulative_end_epoch

    # Persist explicit last.pt alongside latest.pt and best.pt
    if os.path.exists(latest_path):
        shutil.copy2(latest_path, last_path)

    # Final evaluation on test set
    _, _, te = make_loaders(data_root, stage="mature", class_to_idx=class_to_idx, args=loader_args,
                            loader_generator=loader_generator, splits=splits)
    if hasattr(model, "set_developmental_stage"):
        model.set_developmental_stage("mature")

    test_acc_last = eval_acc(model, te, device, use_amp=use_amp)
    test_acc_best = test_acc_last
    test_details = None
    if os.path.exists(best_path):
        ckpt_best = safe_torch_load(best_path, map_location=device)
        model.load_state_dict(ckpt_best["state_dict"])
        test_acc_best, test_details = eval_acc(model, te, device, use_amp=use_amp, return_details=True)
    else:
        test_acc_last, test_details = eval_acc(model, te, device, use_amp=use_amp, return_details=True)

    print(f"🎯 DONE [{os.path.basename(run_path)}] | Best Val: {best_acc:.4f} | Test (Best): {test_acc_best:.4f} | Test (Last): {test_acc_last:.4f}")

    if save_predictions and test_details:
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        formatted = [
            {
                "sample_idx": i,
                "true_class_idx": true_idx,
                "true_class_name": idx_to_class.get(true_idx, str(true_idx)),
                "predicted_class_idx": pred_idx,
                "predicted_class_name": idx_to_class.get(pred_idx, str(pred_idx)),
                "confidence": round(float(conf), 4),
                "is_correct": bool(corr),
            }
            for i, (pred_idx, true_idx, conf, corr) in enumerate(zip(
                test_details["predictions"],
                test_details["targets"],
                test_details["confidences"],
                test_details["correct"],
            ))
        ]
        with open(os.path.join(run_path, "predictions_test.json"), "w") as f:
            json.dump(formatted, f, indent=2)

    best_val_matched = max([r.get("val_matched_acc", -1.0) for r in log], default=-1.0)
    summary = {
        "run_name": os.path.basename(run_path),
        "run_path": run_path,
        "best_ckpt": best_path,
        "last_ckpt": last_path,
        "model": model_name,
        "training_mode": training_mode,
        "strategy": strategy,
        "init_ckpt_path": init_ckpt_path,
        "seed": seed,
        "best_val_acc": best_acc,
        "best_val_sharp_acc": best_acc,
        "best_val_matched_acc": best_val_matched,
        "test_acc": test_acc_best,
        "test_acc_best": test_acc_best,
        "test_acc_last": test_acc_last,
        "epochs_total": total_epochs,
        "layer_summary": layer_summary,
        "metadata": saved_meta,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def write_pipeline_report(out_dir: str, step1_results: list, step2_results: list):
    """Write consolidated JSON summary and Markdown report for all Step 1 & Step 2 runs."""
    ensure_dir(out_dir)
    payload = {"step1_isolated": step1_results, "step2_crowding": step2_results}
    json_path = os.path.join(out_dir, "pipeline_summary.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# Two-Step Cortical Crowding Training Report\n",
        "## Step 1 — Isolated Object Pretraining\n",
        "| Run | Model | Mode | Seed | Trainable Params | Best Val Acc | Test Acc (Best) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in step1_results:
        tp = f"{r['layer_summary']['trainable_params']:,}"
        lines.append(
            f"| `{r['run_name']}` | `{r['model']}` | `{r['metadata'].get('step1_mode', r['training_mode'])}` | "
            f"`{r['seed']}` | `{tp}` | {r['best_val_acc']*100:.2f}% | **{r['test_acc_best']*100:.2f}%** |"
        )

    lines.extend([
        "\n## Step 2 — Crowding Fine-Tuning (Standard Mode Only)\n",
        "| Run | Model | Step-1 Init | Strategy | V4 LR | Early LR (V1/V2) | Trainable Params | Best Val Acc | Test Acc (Best) |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in step2_results:
        meta = r["metadata"]
        tp = f"{r['layer_summary']['trainable_params']:,}"
        v4_lr_s = f"{meta.get('v4_lr', 0.0):.1e}"
        early_lr_s = f"{meta['early_lr']:.1e}" if meta.get("early_lr") is not None else "-"
        lines.append(
            f"| `{r['run_name']}` | `{r['model']}` | `{meta.get('step1_mode', '-')}` | `{r['strategy']}` | "
            f"`{v4_lr_s}` | `{early_lr_s}` | `{tp}` | {r['best_val_acc']*100:.2f}% | **{r['test_acc_best']*100:.2f}%** |"
        )

    md_path = os.path.join(out_dir, "PIPELINE_REPORT.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n📄 Pipeline JSON  : {json_path}")
    print(f"📄 Pipeline Report: {md_path}")


def _resolve_step1_ckpt(run_dir: str, ckpt_type: str = "last") -> str:
    summary_path = os.path.join(run_dir, "summary.json")
    last_path = os.path.join(run_dir, "last.pt")
    best_path = os.path.join(run_dir, "best.pt")
    if ckpt_type == "last":
        if os.path.exists(last_path):
            return last_path
        if os.path.exists(summary_path) and os.path.exists(os.path.join(run_dir, "latest.pt")):
            return os.path.join(run_dir, "latest.pt")
        raise FileNotFoundError(
            f"Completed Step 1 checkpoint 'last.pt' not found in '{run_dir}' "
            f"(Step 1 may have been interrupted before finishing all epochs!). "
            f"Resume --phase step1 first so last.pt and summary.json are created."
        )
    if os.path.exists(best_path) and os.path.exists(summary_path):
        return best_path
    raise FileNotFoundError(
        f"Completed Step 1 checkpoint 'best.pt' (+ summary.json) not found in '{run_dir}'. "
        f"Run/resume --phase step1 first or point --step1_dir to your completed Step 1 runs."
    )


def main(argv=None):
    args = get_args(argv)
    models = [normalize_model_name(m) for m in args.models]
    early_ratio = parse_ratio(args.step2_early_lr_ratio)

    device = device_from_arg(args.device)
    is_cuda = (device.type == "cuda")
    if is_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = bool(args.amp and is_cuda)

    if args.step2_isolated_only and args.exclude_isolated_in_step2:
        raise ValueError("Cannot combine --step2_isolated_only with --exclude_isolated_in_step2!")

    step1_dir = args.step1_dir or os.path.join(args.out_dir, "step1_isolated")
    default_step2_sub = "step2_continued_isolated_control" if args.step2_isolated_only else "step2_crowding"
    step2_dir = args.step2_dir or os.path.join(args.out_dir, default_step2_sub)
    ensure_dir(args.out_dir)

    print("=" * 80)
    print("🧠 TWO-STEP CORTICAL CROWDING TRAINING PIPELINE")
    print("=" * 80)
    print(f"  Phase              : {args.phase}")
    print(f"  Models             : {models}")
    print(f"  Step 1 Modes       : {args.step1_modes} (biomimetic={args.biomimetic_mode})")
    print(f"  Step 2 Init Ckpt   : {args.step1_ckpt_type}.pt")
    print(f"  Step 2 Strategies  : {args.step2_strategies} (ALWAYS standard/mature mode)")
    if args.step2_isolated_only:
        print(f"  Step 2 Control     : CONTINUED ISOLATED CONTROL (100% isolated, 0% flankers, step-matched!)")
    print(f"  Step 2 Dataset     : {args.step2_dataset_mode} (orientation={args.orientation})")
    print(f"  Step 2 V4 LR       : {args.step2_v4_lr:.2e} | Early (V1/V2) Ratio: {args.step2_early_lr_ratio} ({args.step2_v4_lr * early_ratio:.2e})")
    step1_aug = args.augmentation if args.augmentation is not None else args.step1_augmentation
    step2_aug = args.step2_augmentation
    print(f"  Seeds              : {args.seeds}")
    print(f"  Augmentation       : Step1={step1_aug} | Step2={step2_aug}")
    print(f"  Device / AMP       : {device} | AMP={'ON' if use_amp else 'OFF'}")
    print(f"  Step 1 Output Dir  : {step1_dir}")
    print(f"  Step 2 Output Dir  : {step2_dir}")
    print("=" * 80)

    step1_results = []
    step1_ckpts = {}  # (model, step1_mode, seed) -> last.pt (or best.pt) path

    # ==================== STEP 1: ISOLATED PRETRAINING ====================
    if args.phase in ("all", "step1"):
        iso_root, iso_splits = resolve_isolated_root(args.isolated_root)
        print(f"\n📂 Step 1 Isolated Dataset: {iso_root} | splits={iso_splits}")

        for seed in args.seeds:
            for model_name in models:
                for s1_mode in args.step1_modes:
                    run_name = _step1_run_name(model_name, s1_mode, seed, args.v1_noise)
                    run_path = os.path.join(step1_dir, run_name)

                    if s1_mode == "biomimetic":
                        t_mode = args.biomimetic_mode
                        if t_mode == "continuous_curriculum":
                            stages = [("continuous", args.step1_epochs_standard)]
                        else:
                            stages = [
                                ("early", args.step1_epochs_early),
                                ("intermediate", args.step1_epochs_intermediate),
                                ("mature", args.step1_epochs_mature),
                            ]
                    else:
                        t_mode = "standard"
                        stages = [("mature", args.step1_epochs_standard)]

                    loader_args = SimpleNamespace(
                        augmentation=step1_aug,
                        dataset_mode="static",
                        scale_mode=args.isolated_scale_mode,
                        include_filter=args.isolated_include_filter,
                        exclude_isolated=False,
                        batch=args.batch,
                        num_workers=args.num_workers,
                        seed=seed,
                        orientation="isolated",
                        run_dir=step1_dir,
                        run_path=run_path,
                    )

                    print(f"\n{'#'*80}\n# STEP 1 (ISOLATED): {run_name}\n{'#'*80}")
                    res = _run_training_job(
                        run_path=run_path,
                        model_name=model_name,
                        data_root=iso_root,
                        splits=iso_splits,
                        stages_to_run=stages,
                        training_mode=t_mode,
                        strategy="step1_isolated",
                        seed=seed,
                        device=device,
                        use_amp=use_amp,
                        loader_args=loader_args,
                        opt_name=args.opt,
                        base_lr=args.step1_lr,
                        weight_decay=args.weight_decay,
                        unfreeze_level=args.step1_unfreeze_level,
                        backbone_lr_scale=args.step1_backbone_lr_scale,
                        cortical_lr_scale=args.step1_cortical_lr_scale,
                        v4_lr=args.step2_v4_lr,
                        early_lr_ratio=early_ratio,
                        dropout=args.dropout,
                        label_smoothing=args.label_smoothing,
                        v1_noise=args.v1_noise,
                        pretrained=args.pretrained,
                        resume_mode=args.resume,
                        save_predictions=args.save_predictions,
                        save_every=args.save_every,
                        maturation_epochs=args.maturation_epochs,
                        init_ckpt_path=None,
                        metadata={
                            "phase": "step1_isolated",
                            "step1_mode": s1_mode,
                            "biomimetic_mode": args.biomimetic_mode if s1_mode == "biomimetic" else None,
                            "lr": args.step1_lr,
                            "cortical_lr_scale": args.step1_cortical_lr_scale,
                        },
                    )
                    step1_results.append(res)
                    step1_ckpts[(model_name, s1_mode, seed)] = _resolve_step1_ckpt(run_path, args.step1_ckpt_type)
    else:
        # Phase == "step2": resolve existing Step 1 checkpoints from step1_dir
        for seed in args.seeds:
            for model_name in models:
                for s1_mode in args.step1_modes:
                    run_name = _step1_run_name(model_name, s1_mode, seed, args.v1_noise)
                    step1_ckpts[(model_name, s1_mode, seed)] = _resolve_step1_ckpt(
                        os.path.join(step1_dir, run_name), args.step1_ckpt_type
                    )

    # ==================== STEP 2: CROWDING FINE-TUNING (ALWAYS STANDARD) ====================
    step2_results = []
    if args.phase in ("all", "step2"):
        crowd_root = resolve_data_target(args.crowding_root, args.orientation)
        primary_crowd_root = crowd_root["vertical"] if isinstance(crowd_root, dict) else crowd_root
        crowd_splits = detect_split_names(primary_crowd_root)
        ori_note = " (50% Vertical + 50% Horizontal)" if args.orientation == "mixed" else ""
        print(f"\n📂 Step 2 Crowding Dataset: {crowd_root} | splits={crowd_splits} | orientation={args.orientation}{ori_note}")

        for seed in args.seeds:
            for model_name in models:
                for s1_mode in args.step1_modes:
                    init_ckpt_path = step1_ckpts[(model_name, s1_mode, seed)]
                    for strategy in args.step2_strategies:
                        run_name = _step2_run_name(
                            model_name=model_name,
                            step1_mode=s1_mode,
                            strategy=strategy,
                            early_ratio=early_ratio,
                            orientation=args.orientation,
                            seed=seed,
                            v1_noise=args.v1_noise,
                            isolated_only=args.step2_isolated_only,
                        )
                        run_path = os.path.join(step2_dir, run_name)

                        loader_args = SimpleNamespace(
                            augmentation=step2_aug,
                            dataset_mode=args.step2_dataset_mode,
                            raw_root=args.raw_root,
                            similarity_mode=args.similarity_mode,
                            bg_path=args.bg_path,
                            scale_mode=args.crowding_scale_mode,
                            include_filter=None,
                            exclude_isolated=args.exclude_isolated_in_step2,
                            isolated_only=args.step2_isolated_only,
                            batch=args.batch,
                            num_workers=args.num_workers,
                            seed=seed,
                            orientation=args.orientation,
                            run_dir=step2_dir,
                            run_path=run_path,
                        )

                        s2_hdr = "CONTINUED ISOLATED CONTROL — 100% ISOLATED" if args.step2_isolated_only else "CROWDING — STANDARD"
                        print(f"\n{'#'*80}\n# STEP 2 ({s2_hdr}): {run_name}\n#   Init: {init_ckpt_path}\n{'#'*80}")
                        res = _run_training_job(
                            run_path=run_path,
                            model_name=model_name,
                            data_root=crowd_root,
                            splits=crowd_splits,
                            stages_to_run=[("mature", args.step2_epochs)],  # Strictly standard/mature!
                            training_mode="standard",
                            strategy=strategy,
                            seed=seed,
                            device=device,
                            use_amp=use_amp,
                            loader_args=loader_args,
                            opt_name=args.opt,
                            base_lr=args.step2_v4_lr,
                            weight_decay=args.weight_decay,
                            unfreeze_level="none",
                            backbone_lr_scale=0.0,
                            cortical_lr_scale=1.0,
                            v4_lr=args.step2_v4_lr,
                            early_lr_ratio=early_ratio,
                            dropout=args.dropout,
                            label_smoothing=args.label_smoothing,
                            v1_noise=args.v1_noise,
                            pretrained=args.pretrained,
                            resume_mode=args.resume,
                            save_predictions=args.save_predictions,
                            save_every=args.save_every,
                            init_ckpt_path=init_ckpt_path,
                            metadata={
                                "phase": "step2_continued_isolated_control" if args.step2_isolated_only else "step2_crowding",
                                "step1_mode": s1_mode,
                                "step2_strategy": strategy,
                                "step2_isolated_only": args.step2_isolated_only,
                                "orientation": "isocontrol" if args.step2_isolated_only else args.orientation,
                                "v4_lr": args.step2_v4_lr,
                                "early_lr_ratio": early_ratio if strategy == "v1_v2_v4" else None,
                                "early_lr": (args.step2_v4_lr * early_ratio) if strategy == "v1_v2_v4" else None,
                            },
                        )
                        step2_results.append(res)

    write_pipeline_report(args.out_dir, step1_results, step2_results)
    return {"step1_isolated": step1_results, "step2_crowding": step2_results}


if __name__ == "__main__":
    main()

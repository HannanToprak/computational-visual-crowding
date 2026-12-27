#!/usr/bin/env python3
"""
analyze_rq1_layerwise_probes.py
===============================
Comprehensive, Incremental RQ1 Layer-Wise Representational Probing & Spatial Profile Suite.

Implements the complete 3-experiment RQ1 design (ZERO new backbone training required):
  - Experiment 1 (Causal Developmental Comparison):
      Compares Stage 1 (Ep 120) vs. Continued Isolated Control (Ep 160, 0% flankers)
      vs. Crowded Stage 2 (Ep 160, v4_only & v1_v2_v4) across V1, V2, V4, and Layer4/IT.
  - Experiment 2 (Layer-Wise Object Identity Decoding — 3-Way Linear Probe Protocol):
      Freezes backbone weights and trains independent L2-regularized 50-class linear probes
      on held-out `train` objects (L2 tuned on `val`, evaluated on unseen `test` objects):
        1) Iso -> Iso     : Baseline identity decodability A_{l,iso}
        2) Iso -> Crowd   : Crowding robustness of isolated readout + Normalized Crowding Cost NCC_l(s)
        3) Crowd -> Crowd : Upper-bound linear decodability under crowding (information loss vs. shift)
      Uses target-centered spatial readout (avoiding artificial V1 GAP flanker mixing) and
      optionally full-canvas 4x4 spatial grid readout (`--readout both`).
  - Experiment 3 (Overlap-Free Spacing x Similarity Sweep + 4-Parameter Spatial Profile):
      On-the-fly pixel-deterministic rendering from raw cutouts + background.png (0 MB disk bloat):
        - Scale 1.0 (64x64): spacings 64, 72, 80, 88, 96, 104, 112, 120, 128 px (ZERO overlap)
        - Scale 0.75 (48x48, optional): spacings 48..136 px with its own isolated baseline
        - Similar (same supercategory) vs. Dissimilar (different supercategory) flankers
        - 4-parameter unconstrained spatial profile (free lower asymptote; Skoczek et al., 2025):
            Crowding Magnitude, Spatial Midpoint (x0), Transition Width (w), Critical Spacing (s_c80)
      Supporting representational metrics on exact same paired test targets:
        - Layer-wise Linear CKA(Isolated, Crowded(s))
        - Layer-wise RSA (Spearman correlation of 250x250 cosine RDMs)
  - Emergence Analysis (`--ckpt_names epoch_010.pt epoch_040.pt ... last.pt`):
      Tracks V1/V2/V4 identity decoding & crowding resilience across intermediate epoch checkpoints.

Incremental Auto-Resume:
  - Reads existing `<out_dir>/rq1_probes_results.json` at startup, skips already-evaluated
    checkpoints in <1s, and writes updated JSON + Markdown report after EVERY checkpoint.
"""

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models_tinyimagenet import build_model, normalize_model_name
from train_crowding_tinyimagenet import get_autocast, safe_torch_load
from utils_tinyimagenet import device_from_arg

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CHANCE_ACC_50 = 1.0 / 50.0


# ---------------------------------------------------------------------------
# 1. Raw Cutout Loading, Supercategory Map & Fast Deterministic Tensor Canvas
# ---------------------------------------------------------------------------

def resolve_raw_root(raw_root_str: str) -> Path:
    p = Path(raw_root_str)
    for cand in [p, p / p.name, Path("/content/really_final_dataset_split/really_final_dataset_split"),
                 Path("/content/really_final_dataset_split")]:
        if cand.exists() and (cand / "train").is_dir() and (cand / "test").is_dir():
            return cand
    raise FileNotFoundError(
        f"Could not find train/test cutout directories under '{raw_root_str}'. "
        "Pass --raw_root pointing to really_final_dataset_split."
    )


def load_supercategory_map(manifest_path_str: str, class_names: list[str]) -> dict[str, str]:
    """Read target_class -> target_supercategory mapping from manifest.csv (with clean fallback)."""
    mapping = {}
    candidates = []
    if manifest_path_str:
        p = Path(manifest_path_str)
        candidates.extend([p, p / "manifest.csv", p / p.name / "manifest.csv"])
    candidates.extend([
        Path("/content/advanced_crowding_stimuli_final/advanced_crowding_stimuli_final/manifest.csv"),
        Path("/content/advanced_crowding_stimuli_final/manifest.csv"),
    ])
    for cand in candidates:
        if cand.is_file():
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        tc = (row.get("target_class") or "").strip()
                        ts = (row.get("target_supercategory") or "").strip()
                        if tc and ts and ts.lower() != "unknown":
                            mapping[tc] = ts
                        fc = (row.get("flanker_class") or "").strip()
                        fs = (row.get("flanker_supercategory") or "").strip()
                        if fc and fs and fs.lower() != "unknown":
                            mapping[fc] = fs
                if len(mapping) >= len(class_names) // 2:
                    print(f"✓ Loaded supercategory map ({len(mapping)} classes, {len(set(mapping.values()))} supercats) from {cand}")
                    return mapping
            except Exception:
                pass

    # Fallback: try dynamic_datasets_tinyimagenet if available on Colab
    try:
        from dynamic_datasets_tinyimagenet import CLASS_TO_SUPERCAT
        if CLASS_TO_SUPERCAT:
            print(f"✓ Loaded CLASS_TO_SUPERCAT ({len(CLASS_TO_SUPERCAT)} classes) from dynamic_datasets_tinyimagenet")
            return dict(CLASS_TO_SUPERCAT)
    except Exception:
        pass

    # Deterministic synthetic supercategory fallback (only for offline tests without manifest.csv)
    n_groups = max(2, min(10, len(class_names) // 2))
    for i, c in enumerate(sorted(class_names)):
        mapping[c] = f"group_{i % n_groups}"
    print(f"⚠️ manifest.csv not found; using fallback supercategory grouping ({n_groups} groups).")
    return mapping


def load_background_tensor(bg_path_str: str | None, canvas_size: int = 320) -> torch.Tensor:
    """Load RGB background template as float32 tensor (3, H, W) in [0, 1]."""
    if bg_path_str and Path(bg_path_str).is_file():
        img = Image.open(bg_path_str).convert("RGB")
        if img.size != (canvas_size, canvas_size):
            img = img.resize((canvas_size, canvas_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return torch.full((3, canvas_size, canvas_size), 0.5, dtype=torch.float32)


def load_cutouts_split(raw_root: Path, split: str, class_to_idx: dict[str, int], obj_size: int = 64):
    """Load all PNG cutouts for a split into RAM as pre-resized RGBA tensors (4, obj_size, obj_size) in [0,1]."""
    split_dir = raw_root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    items = []
    by_class = defaultdict(list)
    for cls_name in sorted(class_to_idx.keys()):
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            continue
        lbl = class_to_idx[cls_name]
        for p in sorted(cls_dir.rglob("*.png")):
            img = Image.open(p).convert("RGBA")
            if img.size != (obj_size, obj_size):
                img = img.resize((obj_size, obj_size), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # (4, S, S)
            rec = {"tensor": t, "cls": cls_name, "label": lbl, "stem": p.stem}
            idx = len(items)
            items.append(rec)
            by_class[cls_name].append(idx)
    return items, by_class


def _paste_rgba(canvas: torch.Tensor, patch_rgba: torch.Tensor, cx: int, cy: int):
    """Alpha-composite (4, s, s) onto RGB canvas (3, H, W) centered at (cx, cy) in-place."""
    _, H, W = canvas.shape
    _, s, _ = patch_rgba.shape
    x0 = int(cx - s // 2)
    y0 = int(cy - s // 2)
    x1 = x0 + s
    y1 = y0 + s
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    px0 = max(0, -x0)
    py0 = max(0, -y0)
    px1 = s - max(0, x1 - W)
    py1 = s - max(0, y1 - H)
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(W, x1), min(H, y1)

    fg = patch_rgba[:3, py0:py1, px0:px1]
    alpha = patch_rgba[3:4, py0:py1, px0:px1]
    canvas[:, y0c:y1c, x0c:x1c] = fg * alpha + canvas[:, y0c:y1c, x0c:x1c] * (1.0 - alpha)


def render_canvas_batch(
    specs: list[tuple[int, int | None, int | None, str, int]],
    items: list[dict],
    bg_tensor: torch.Tensor,
    canvas_size: int = 320,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a batch of (target_idx, flk1_idx, flk2_idx, orientation, spacing_px) specs into
    ImageNet-normalized tensors (B, 3, H, W) + labels (B,)."""
    B = len(specs)
    out = bg_tensor.unsqueeze(0).repeat(B, 1, 1, 1)
    labels = torch.empty(B, dtype=torch.long)
    cx = canvas_size // 2
    cy = canvas_size // 2

    for i, (t_idx, f1_idx, f2_idx, ori, sp) in enumerate(specs):
        t_rec = items[t_idx]
        labels[i] = t_rec["label"]
        if f1_idx is not None and f2_idx is not None and sp > 0:
            if ori == "horizontal":
                _paste_rgba(out[i], items[f1_idx]["tensor"], cx - sp, cy)
                _paste_rgba(out[i], items[f2_idx]["tensor"], cx + sp, cy)
            else:
                _paste_rgba(out[i], items[f1_idx]["tensor"], cx, cy - sp)
                _paste_rgba(out[i], items[f2_idx]["tensor"], cx, cy + sp)
        _paste_rgba(out[i], t_rec["tensor"], cx, cy)

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    out = (out - mean) / std
    return out, labels


def build_flanker_pools(by_class: dict[str, list[int]], supercat_map: dict[str, str]):
    """Build per-class similar (same supercat, different class) and dissimilar (different supercat) pools."""
    all_classes = sorted(by_class.keys())
    sim_pool = {}
    dissim_pool = {}
    for c in all_classes:
        sc = supercat_map.get(c, c)
        sim_cls = [o for o in all_classes if o != c and supercat_map.get(o, o) == sc]
        dis_cls = [o for o in all_classes if o != c and supercat_map.get(o, o) != sc]
        if not sim_cls:
            sim_cls = [o for o in all_classes if o != c]
        if not dis_cls:
            dis_cls = [o for o in all_classes if o != c]
        sim_pool[c] = [idx for o in sim_cls for idx in by_class[o]]
        dissim_pool[c] = [idx for o in dis_cls for idx in by_class[o]]
    return sim_pool, dissim_pool


def build_probe_specs(
    train_items, train_by_cls,
    val_items, val_by_cls,
    test_items, test_by_cls,
    supercat_map: dict[str, str],
    spacings: list[int],
    orientations: list[str],
    train_crowded_mult: int = 2,
    seed: int = 42,
):
    """Build deterministic, zero-leakage stimulus spec tables shared identically across ALL models."""
    rng = random.Random(seed)

    # Train specs
    tr_sim, tr_dis = build_flanker_pools(train_by_cls, supercat_map)
    train_iso_specs = [(i, None, None, "isolated", 0) for i in range(len(train_items))]
    train_crowd_specs = []
    # Cover train spacings evenly across the sweep range
    train_sp_choices = sorted(set([spacings[0], spacings[len(spacings) // 2], spacings[-1]]))
    for i, rec in enumerate(train_items):
        c = rec["cls"]
        for m in range(train_crowded_mult):
            ori = orientations[(i + m) % len(orientations)]
            sim_mode = "similar" if ((i + m) % 2 == 0) else "dissimilar"
            sp = train_sp_choices[(i + m) % len(train_sp_choices)]
            pool = tr_sim[c] if sim_mode == "similar" else tr_dis[c]
            f1 = rng.choice(pool)
            f2 = rng.choice(pool)
            train_crowd_specs.append((i, f1, f2, ori, sp))

    # Val specs
    va_sim, va_dis = build_flanker_pools(val_by_cls, supercat_map)
    val_iso_specs = [(i, None, None, "isolated", 0) for i in range(len(val_items))]
    val_crowd_specs = []
    for i, rec in enumerate(val_items):
        c = rec["cls"]
        for m in range(2):
            ori = orientations[(i + m) % len(orientations)]
            sim_mode = "similar" if ((i + m) % 2 == 0) else "dissimilar"
            sp = train_sp_choices[(i + m) % len(train_sp_choices)]
            pool = va_sim[c] if sim_mode == "similar" else va_dis[c]
            f1 = rng.choice(pool)
            f2 = rng.choice(pool)
            val_crowd_specs.append((i, f1, f2, ori, sp))

    # Test specs: Isolated + full Spacing x Similarity x Orientation grid (SAME flanker identity across spacings!)
    te_sim, te_dis = build_flanker_pools(test_by_cls, supercat_map)
    test_iso_specs = [(i, None, None, "isolated", 0) for i in range(len(test_items))]
    # Pair each test target with a FIXED (f1, f2) per (ori, sim_mode) so spacing sweep is 100% controlled!
    test_grid_specs = {}  # (ori, sim_mode, sp) -> list of 250 specs
    fixed_flankers = {}
    for ori in orientations:
        for sim_mode in ("similar", "dissimilar"):
            pairs = []
            for i, rec in enumerate(test_items):
                pool = te_sim[rec["cls"]] if sim_mode == "similar" else te_dis[rec["cls"]]
                pairs.append((rng.choice(pool), rng.choice(pool)))
            fixed_flankers[(ori, sim_mode)] = pairs
            for sp in spacings:
                test_grid_specs[(ori, sim_mode, sp)] = [
                    (i, pairs[i][0], pairs[i][1], ori, sp) for i in range(len(test_items))
                ]

    return {
        "train_iso": train_iso_specs,
        "train_crowd": train_crowd_specs,
        "val_iso": val_iso_specs,
        "val_crowd": val_crowd_specs,
        "test_iso": test_iso_specs,
        "test_grid": test_grid_specs,
    }


# ---------------------------------------------------------------------------
# 2. Layer Hooks & Spatial Readout (Target-Centered vs. 4x4 Spatial Grid)
# ---------------------------------------------------------------------------

def get_canonical_layer_hooks(model: nn.Module) -> dict[str, nn.Module]:
    """Return ordered dict of canonical ventral-hierarchy modules to probe."""
    hooks = {}
    for name in ("v1", "v2", "v4", "it"):
        if hasattr(model, name) and isinstance(getattr(model, name), nn.Module):
            hooks[name] = getattr(model, name)
    if hasattr(model, "resnet") and hasattr(model.resnet, "m"):
        res_m = model.resnet.m
        if hasattr(res_m, "layer4"):
            hooks["layer4"] = res_m.layer4
    elif hasattr(model, "m") and hasattr(model.m, "layer4"):
        # BaselineResNet18: expose layer1, layer2, layer3, layer4 as hierarchy
        for grp in ("layer1", "layer2", "layer3", "layer4"):
            if hasattr(model.m, grp):
                hooks[grp] = getattr(model.m, grp)
    return hooks


def pool_feature_map(feat: torch.Tensor, mode: str = "target_center", target_frac: float = 0.25) -> torch.Tensor:
    """Convert (B, C, H, W) feature map into a compact, spatially faithful representation (B, D).
      - 'target_center': crops central `target_frac` window covering the 64x64 target (avoiding
        artificial V1 GAP flanker mixing!), then applies AdaptiveAvgPool2d((2, 2)) (or (1, 1) if C >= 512).
      - 'spatial_grid': full-canvas AdaptiveAvgPool2d((4, 4)) (or (2, 2) if C >= 512).
    """
    if feat.ndim != 4:
        return feat.flatten(1)
    B, C, H, W = feat.shape
    if mode == "target_center":
        crop_h = max(1, int(math.ceil(H * target_frac)))
        crop_w = max(1, int(math.ceil(W * target_frac)))
        y0 = max(0, (H - crop_h) // 2)
        x0 = max(0, (W - crop_w) // 2)
        sub = feat[:, :, y0:y0 + crop_h, x0:x0 + crop_w]
        out_grid = (1, 1) if C >= 512 else (2, 2)
        return F.adaptive_avg_pool2d(sub, out_grid).flatten(1)
    elif mode == "spatial_grid":
        out_grid = (2, 2) if C >= 512 else (4, 4)
        return F.adaptive_avg_pool2d(feat, out_grid).flatten(1)
    else:
        raise ValueError(f"Unknown readout mode: {mode}")


@torch.no_grad()
def extract_features_and_fc_acc(
    model: nn.Module,
    hooks_map: dict[str, nn.Module],
    specs: list,
    items: list[dict],
    bg_tensor: torch.Tensor,
    readout_modes: list[str],
    device: torch.device,
    batch_size: int = 64,
    canvas_size: int = 320,
    target_frac: float = 0.25,
    use_amp: bool = True,
):
    """Run one forward pass over `specs`, returning:
      feats[readout_mode][layer_name] -> float32 CPU tensor (N, D)
      labels -> int64 CPU tensor (N,)
      fc_acc -> float (model's native top-1 classification accuracy)
    """
    model.eval()
    buf = {}
    handles = []

    def _make_hook(lname):
        def _fn(_mod, _inp, out):
            buf[lname] = out[0] if isinstance(out, (tuple, list)) else out
        return _fn

    for lname, mod in hooks_map.items():
        handles.append(mod.register_forward_hook(_make_hook(lname)))

    collected = {rm: {ln: [] for ln in hooks_map} for rm in readout_modes}
    all_labels = []
    correct = 0
    total = 0
    dev_type = device.type if hasattr(device, "type") else "cuda"

    try:
        for start in range(0, len(specs), batch_size):
            batch_specs = specs[start:start + batch_size]
            x, y = render_canvas_batch(batch_specs, items, bg_tensor, canvas_size=canvas_size)
            x = x.to(device, non_blocking=True)
            y_dev = y.to(device, non_blocking=True)
            buf.clear()
            with get_autocast(dev_type, enabled=use_amp):
                logits = model(x)
            preds = logits.argmax(dim=-1)
            correct += int((preds == y_dev).sum().item())
            total += len(batch_specs)
            all_labels.append(y)
            for ln in hooks_map:
                ft = buf[ln].float()
                for rm in readout_modes:
                    collected[rm][ln].append(pool_feature_map(ft, mode=rm, target_frac=target_frac).cpu())
    finally:
        for h in handles:
            h.remove()

    feats = {
        rm: {ln: torch.cat(collected[rm][ln], dim=0) for ln in hooks_map}
        for rm in readout_modes
    }
    labels = torch.cat(all_labels, dim=0)
    fc_acc = float(correct / total) if total > 0 else 0.0
    return feats, labels, fc_acc


# ---------------------------------------------------------------------------
# 3. Fast Deterministic GPU L2-Regularized Multinomial Linear Probe
# ---------------------------------------------------------------------------

def fit_linear_probe(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    num_classes: int,
    device: torch.device,
    reg_grid=(1e-2, 1e-1, 1.0, 10.0, 100.0),
    max_iter: int = 60,
):
    """Train a single linear layer (W·h + b) with L2 regularization tuned strictly on validation.
    Features are z-scored using TRAIN statistics only (zero leakage).
    Returns (W, b, mean, std, best_reg, val_acc).
    """
    X_tr = X_tr.float()
    X_va = X_va.float()
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-5)

    X_tr_n = ((X_tr - mu) / sd).to(device)
    y_tr_d = y_tr.long().to(device)
    X_va_n = ((X_va - mu) / sd).to(device)
    y_va_d = y_va.long().to(device)

    D = X_tr_n.shape[1]
    best_val = -1.0
    best_reg = reg_grid[0]
    best_state = None

    for reg in reg_grid:
        torch.manual_seed(0)
        head = nn.Linear(D, num_classes).to(device)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)

        opt = torch.optim.LBFGS(
            head.parameters(), lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe"
        )

        def closure():
            opt.zero_grad()
            logits = head(X_tr_n)
            loss = F.cross_entropy(logits, y_tr_d) + 0.5 * reg * (head.weight.pow(2).sum() / X_tr_n.shape[0])
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            va_preds = head(X_va_n).argmax(dim=-1)
            va_acc = float((va_preds == y_va_d).float().mean().item())
        if va_acc > best_val:
            best_val = va_acc
            best_reg = reg
            best_state = (head.weight.detach().cpu().clone(), head.bias.detach().cpu().clone())

    return best_state[0], best_state[1], mu.cpu(), sd.cpu(), float(best_reg), float(best_val)


@torch.no_grad()
def eval_linear_probe(W: torch.Tensor, b: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor,
                      X_te: torch.Tensor, y_te: torch.Tensor) -> float:
    Xn = (X_te.float() - mu) / sd
    logits = Xn @ W.T + b
    preds = logits.argmax(dim=-1)
    return float((preds == y_te.long()).float().mean().item())


# ---------------------------------------------------------------------------
# 4. Supporting Representational Metrics (Linear CKA & Spearman RSA)
# ---------------------------------------------------------------------------

def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Centered Linear CKA between paired activation matrices X, Y of shape (N, D)."""
    X = X.float() - X.float().mean(dim=0, keepdim=True)
    Y = Y.float() - Y.float().mean(dim=0, keepdim=True)
    cross = (X.T @ Y).pow(2).sum().item()
    nx = (X.T @ X).pow(2).sum().item()
    ny = (Y.T @ Y).pow(2).sum().item()
    denom = math.sqrt(max(nx * ny, 1e-12))
    return float(cross / denom) if denom > 0 else 0.0


def rsa_spearman(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Spearman rank correlation between upper-triangular cosine RDMs of X and Y (N, D)."""
    Xn = F.normalize(X.float() - X.float().mean(dim=0, keepdim=True), dim=-1)
    Yn = F.normalize(Y.float() - Y.float().mean(dim=0, keepdim=True), dim=-1)
    rdm_x = 1.0 - (Xn @ Xn.T)
    rdm_y = 1.0 - (Yn @ Yn.T)
    N = rdm_x.shape[0]
    iu = torch.triu_indices(N, N, offset=1)
    vx = rdm_x[iu[0], iu[1]].numpy()
    vy = rdm_y[iu[0], iu[1]].numpy()
    # Rank transform (Spearman without requiring scipy)
    rx = np.argsort(np.argsort(vx)).astype(np.float64)
    ry = np.argsort(np.argsort(vy)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# 5. 4-Parameter Unconstrained Spatial Profile (Skoczek et al., 2025 style)
# ---------------------------------------------------------------------------

def fit_spatial_profile(spacings: list[int], accs: list[float], iso_acc: float) -> dict:
    """Fit 4-parameter logistic spatial recovery profile WITHOUT forcing lower asymptote to 2%:
        f(s) = a + (b - a) / (1 + exp(-(s - x0) / w))
      where:
        a  = free lower asymptote in [0, iso_acc]
        b  = upper asymptote anchored to iso_acc (capped at max(iso_acc, max(accs)))
        x0 = spatial midpoint (px)
        w  = transition width (px)
        s_c80 = x0 + w * ln(4)  (80% recovery critical spacing)
        crowding_magnitude = b - a
    Uses fast deterministic coarse-to-fine grid + coordinate refinement (zero scipy dependency).
    """
    s_arr = np.array(spacings, dtype=np.float64)
    y_arr = np.array(accs, dtype=np.float64)
    b = max(float(iso_acc), float(y_arr.max()))

    if b - float(y_arr.min()) < 0.015:
        return {
            "iso_acc": float(iso_acc),
            "lower_asymptote": float(y_arr.mean()),
            "crowding_magnitude": float(max(0.0, b - y_arr.mean())),
            "spatial_midpoint_px": None,
            "transition_width_px": None,
            "critical_spacing_80_px": None,
            "fit_r2": 0.0,
            "flat_curve": True,
        }

    # Coarse grid search
    best_sse = float("inf")
    best_params = (float(y_arr.min()), float(np.median(s_arr)), 15.0)
    a_grid = np.linspace(max(0.0, float(y_arr.min()) - 0.05), min(b - 0.01, float(y_arr.min()) + 0.08), 8)
    x0_grid = np.linspace(float(s_arr.min()) - 8.0, float(s_arr.max()) + 32.0, 25)
    w_grid = np.array([4.0, 7.0, 11.0, 16.0, 24.0, 36.0, 50.0])

    for w in w_grid:
        sig = 1.0 / (1.0 + np.exp(-np.clip((s_arr[None, :] - x0_grid[:, None]) / w, -30.0, 30.0)))  # (X, S)
        for a in a_grid:
            pred = a + (b - a) * sig
            sse = ((pred - y_arr[None, :]) ** 2).sum(axis=1)
            j = int(np.argmin(sse))
            if sse[j] < best_sse:
                best_sse = float(sse[j])
                best_params = (float(a), float(x0_grid[j]), float(w))

    # Fine local refinement around best coarse point
    a0, x0_0, w0 = best_params
    for step_scale in (1.0, 0.3):
        a_fine = np.clip(np.linspace(a0 - 0.03 * step_scale, a0 + 0.03 * step_scale, 7), 0.0, b - 0.005)
        x_fine = np.clip(np.linspace(x0_0 - 8.0 * step_scale, x0_0 + 8.0 * step_scale, 9), s_arr.min() - 20.0, s_arr.max() + 60.0)
        w_fine = np.clip(np.linspace(w0 * (1.0 - 0.4 * step_scale), w0 * (1.0 + 0.4 * step_scale), 7), 2.0, 70.0)
        for w in w_fine:
            sig = 1.0 / (1.0 + np.exp(-np.clip((s_arr[None, :] - x_fine[:, None]) / w, -30.0, 30.0)))
            for a in a_fine:
                pred = a + (b - a) * sig
                sse = ((pred - y_arr[None, :]) ** 2).sum(axis=1)
                j = int(np.argmin(sse))
                if sse[j] < best_sse:
                    best_sse = float(sse[j])
                    a0, x0_0, w0 = float(a), float(x_fine[j]), float(w)

    ss_tot = float(((y_arr - y_arr.mean()) ** 2).sum())
    r2 = float(1.0 - best_sse / ss_tot) if ss_tot > 1e-12 else 0.0
    sc80 = float(x0_0 + w0 * math.log(4.0))
    return {
        "iso_acc": float(iso_acc),
        "lower_asymptote": float(a0),
        "crowding_magnitude": float(b - a0),
        "spatial_midpoint_px": float(x0_0),
        "transition_width_px": float(w0),
        "critical_spacing_80_px": sc80,
        "fit_r2": r2,
        "flat_curve": False,
    }


def compute_ncc(iso_acc: float, crowd_acc: float, chance: float = CHANCE_ACC_50) -> dict:
    """Normalized Crowding Cost NCC_l(s) = (A_iso - A_crowd) / (A_iso - A_chance)."""
    denom = iso_acc - chance
    reliable = bool(iso_acc >= 0.10 and denom > 0.05)
    ncc = float((iso_acc - crowd_acc) / denom) if reliable else None
    return {"ncc": ncc, "raw_cost": float(iso_acc - crowd_acc), "reliable": reliable}


# ---------------------------------------------------------------------------
# 6. Checkpoint Discovery & Markdown Report Generation
# ---------------------------------------------------------------------------

def discover_checkpoints(runs_dirs: list[str], model_filter: str, ckpt_names: list[str]) -> list[dict]:
    """Discover (run_id, run_dir, ckpt_name, ckpt_path) tuples cleanly across multiple run dirs."""
    found = []
    seen = set()
    for rroot_str in runs_dirs:
        rroot = Path(rroot_str)
        if not rroot.exists():
            print(f"⚠️ Skipping missing directory: {rroot}")
            continue
        parent_tag = "/".join(rroot.parts[-2:]) if len(rroot.parts) >= 2 else rroot.name
        for d in sorted(rroot.iterdir()):
            if not d.is_dir():
                continue
            if not fnmatch(d.name, model_filter):
                continue
            for ckpt_name in ckpt_names:
                cp = d / ckpt_name
                if not cp.exists():
                    continue
                uid = f"{parent_tag}::{d.name}@{ckpt_name}"
                if uid in seen:
                    continue
                seen.add(uid)
                found.append({
                    "uid": uid,
                    "parent_tag": parent_tag,
                    "run_name": d.name,
                    "ckpt_name": ckpt_name,
                    "ckpt_path": str(cp),
                })
    return found


def write_markdown_report(md_path: Path, results: dict, spacings: list[int], readout_modes: list[str]):
    lines = [
        "# RQ1 Layer-Wise Representational Probing & Spatial Profile Report\n",
        f"- **Checkpoints Evaluated:** {len(results)}",
        f"- **Overlap-Free Spacings (px):** {spacings}",
        f"- **Readout Modes:** {readout_modes}\n",
    ]
    primary_rm = readout_modes[0]
    sp_tight = str(spacings[0])
    sp_wide = str(spacings[-1])

    # Table 1: Layer-Wise Iso->Iso, Iso->Crowd(tight), Crowd->Crowd(tight), NCC(tight)
    lines.append(f"## 1. Layer-Wise Object Identity Decoding (`{primary_rm}`, Tight={sp_tight}px vs Wide={sp_wide}px, Pooled H+V & Sim+Dissim)\n")
    lines.append(f"| Checkpoint | Layer | Iso→Iso | Iso→Crd ({sp_tight}px) | Crd→Crd ({sp_tight}px) | NCC ({sp_tight}px) | Iso→Crd ({sp_wide}px) | CKA ({sp_tight}px) | RSA ({sp_tight}px) | Midpoint x₀ | CS₈₀ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for uid, entry in sorted(results.items()):
        rm_data = entry.get("readouts", {}).get(primary_rm, {})
        for lname, ld in rm_data.items():
            pbs = ld.get("pooled_by_spacing", {})
            if not pbs:
                continue
            sp_keys = sorted(pbs.keys(), key=lambda x: int(x))
            k_t = sp_tight if sp_tight in pbs else sp_keys[0]
            k_w = sp_wide if sp_wide in pbs else sp_keys[-1]
            iso = ld["iso_to_iso"] * 100.0
            i2c_t = pbs[k_t]["iso_to_crowd"] * 100.0
            c2c_t = pbs[k_t]["crowd_to_crowd"] * 100.0
            ncc_t = pbs[k_t]["ncc"]
            ncc_s = f"{ncc_t:.2f}" if ncc_t is not None else "n/a"
            i2c_w = pbs[k_w]["iso_to_crowd"] * 100.0
            cka_t = pbs[k_t]["cka_iso_crowd"]
            rsa_t = pbs[k_t]["rsa_iso_crowd"]
            prof = ld.get("spatial_profile_pooled", {})
            x0 = f"{prof['spatial_midpoint_px']:.1f}" if prof.get("spatial_midpoint_px") is not None else "-"
            cs80 = f"{prof['critical_spacing_80_px']:.1f}" if prof.get("critical_spacing_80_px") is not None else "-"
            short_uid = uid.split("::")[-1]
            lines.append(
                f"| `{short_uid}` | **{lname}** | {iso:.1f}% | {i2c_t:.1f}% | {c2c_t:.1f}% | "
                f"**{ncc_s}** | {i2c_w:.1f}% | {cka_t:.3f} | {rsa_t:.3f} | {x0} | {cs80} |"
            )

    # Table 2: Similarity Effect (Dissimilar - Similar) per Layer
    lines.append(f"\n## 2. Layer-Wise Similarity Effect (`Dissimilar − Similar` Iso→Crowd Acc at {sp_tight}px, `{primary_rm}`)\n")
    lines.append("| Checkpoint | Layer | Similar (tight) | Dissimilar (tight) | Δ(Dissim−Sim) | FC Behavioral Iso | FC Behavioral Tight | FC CS₈₀ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for uid, entry in sorted(results.items()):
        rm_data = entry.get("readouts", {}).get(primary_rm, {})
        fc = entry.get("fc_behavioral", {})
        fc_iso = fc.get("iso_acc", 0.0) * 100.0
        fc_pbs = fc.get("pooled_by_spacing", {})
        fc_keys = sorted(fc_pbs.keys(), key=lambda x: int(x)) if fc_pbs else []
        fc_k_t = sp_tight if sp_tight in fc_pbs else (fc_keys[0] if fc_keys else None)
        fc_t = fc_pbs.get(fc_k_t, 0.0) * 100.0 if fc_k_t is not None else 0.0
        fc_cs = fc.get("spatial_profile_pooled", {}).get("critical_spacing_80_px")
        fc_cs_s = f"{fc_cs:.1f}" if fc_cs is not None else "-"
        short_uid = uid.split("::")[-1]
        for lname, ld in rm_data.items():
            sim_dict = ld.get("by_similarity", {}).get("similar", {})
            dis_dict = ld.get("by_similarity", {}).get("dissimilar", {})
            if not sim_dict or not dis_dict:
                continue
            s_keys = sorted(sim_dict.keys(), key=lambda x: int(x))
            k_t = sp_tight if sp_tight in sim_dict else s_keys[0]
            sim_v = sim_dict[k_t]["iso_to_crowd"] * 100.0
            dis_v = dis_dict[k_t]["iso_to_crowd"] * 100.0
            lines.append(
                f"| `{short_uid}` | **{lname}** | {sim_v:.1f}% | {dis_v:.1f}% | {dis_v - sim_v:+.1f}% | "
                f"{fc_iso:.1f}% | {fc_t:.1f}% | {fc_cs_s} |"
            )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Main CLI Pipeline
# ---------------------------------------------------------------------------

def get_args(argv=None):
    p = argparse.ArgumentParser(description="RQ1 Incremental Layer-Wise Linear Probing & Spatial Profile Suite")
    p.add_argument("--runs_dirs", nargs="+", required=True,
                   help="One or more directories containing run folders (e.g. step1_isolated, step2_crowding, step2_continued_isolated_control)")
    p.add_argument("--raw_root", default="/content/really_final_dataset_split",
                   help="Root directory with train/val/test raw object PNG cutouts")
    p.add_argument("--bg_path", default="/content/background.png",
                   help="Path to 320x320 background template PNG")
    p.add_argument("--manifest_csv", default="/content/advanced_crowding_stimuli_final",
                   help="Path to manifest.csv (or its parent dir) for target_supercategory mapping")
    p.add_argument("--out_dir", required=True, help="Output directory for incremental JSON and Markdown report")
    p.add_argument("--model_filter", default="*seed0*", help="Glob pattern for run folder names (e.g. '*seed0*')")
    p.add_argument("--ckpt_names", nargs="+", default=["last.pt"],
                   help="Checkpoint filenames to evaluate per run (e.g. 'last.pt' or 'epoch_010.pt epoch_040.pt epoch_080.pt last.pt')")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Object scale (1.0 = 64x64 px -> min spacing 64px; 0.75 = 48x48 px -> min spacing 48px)")
    p.add_argument("--spacings", type=int, nargs="+", default=None,
                   help="Overlap-free center-to-center spacings in px (default: 64..128 step 8 for scale=1.0; 48..136 for scale=0.75)")
    p.add_argument("--orientations", nargs="+", default=["horizontal", "vertical"],
                   choices=["horizontal", "vertical"])
    p.add_argument("--readout", choices=["target_center", "spatial_grid", "both"], default="target_center",
                   help="Spatial feature readout mode (default: target_center to avoid artificial V1 GAP flanker mixing)")
    p.add_argument("--train_crowded_mult", type=int, default=2,
                   help="Crowded training samples per raw train object for the Crowd->Crowd probe (default: 2 -> 3600 samples)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", default=False,
                   help="Re-evaluate checkpoints even if already present in rq1_probes_results.json")
    return p.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    device = device_from_arg(args.device)
    use_amp = (device.type == "cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "rq1_probes_results.json"
    md_path = out_dir / "RQ1_LAYERWISE_PROBES_REPORT.md"

    obj_size = int(round(64 * args.scale))
    if args.spacings is None:
        if args.scale >= 0.99:
            spacings = [64, 72, 80, 88, 96, 104, 112, 120, 128]
        else:
            spacings = [48, 56, 64, 72, 84, 96, 112, 128, 136]
    else:
        spacings = sorted(args.spacings)

    # Strictly enforce overlap-free spacing invariant
    if min(spacings) < obj_size:
        raise ValueError(
            f"Minimum spacing {min(spacings)}px < object size {obj_size}px (scale={args.scale}) causes bounding-box overlap! "
            f"Use spacings >= {obj_size}px."
        )

    readout_modes = ["target_center", "spatial_grid"] if args.readout == "both" else [args.readout]
    target_frac = max(0.20, (obj_size + 16) / 320.0)  # e.g. 80/320 = 0.25 for 64px object

    discovered = discover_checkpoints(args.runs_dirs, args.model_filter, args.ckpt_names)
    if not discovered:
        raise SystemExit(f"❌ No checkpoints found matching filter='{args.model_filter}', ckpts={args.ckpt_names} in {args.runs_dirs}")

    # Load incremental progress if present
    results = {}
    if json_path.exists() and not args.force:
        try:
            results = json.loads(json_path.read_text(encoding="utf-8"))
            print(f"🔄 Loaded {len(results)} already-evaluated checkpoint(s) from {json_path}")
        except Exception as e:
            print(f"⚠️ Could not load existing {json_path} ({e}); starting fresh.")

    pending = [d for d in discovered if d["uid"] not in results]
    print(f"🔎 Discovered {len(discovered)} checkpoint(s) | Already cached: {len(discovered) - len(pending)} | Pending: {len(pending)}")
    if not pending:
        write_markdown_report(md_path, results, spacings, readout_modes)
        print(f"✅ All checkpoints already evaluated! Report refreshed: {md_path}")
        return results

    # Extract shared class_to_idx from first pending checkpoint
    first_ckpt = safe_torch_load(pending[0]["ckpt_path"], map_location="cpu")
    class_to_idx = first_ckpt.get("class_to_idx")
    if not class_to_idx:
        raise ValueError(f"Checkpoint {pending[0]['ckpt_path']} missing 'class_to_idx'!")
    num_classes = len(class_to_idx)

    # Load raw cutouts into RAM ONCE (shared across all checkpoints!)
    raw_root = resolve_raw_root(args.raw_root)
    bg_tensor = load_background_tensor(args.bg_path, canvas_size=320)
    supercat_map = load_supercategory_map(args.manifest_csv, list(class_to_idx.keys()))

    print(f"📦 Loading raw cutouts (scale={args.scale}, obj_size={obj_size}px) from {raw_root}...")
    tr_items, tr_by_cls = load_cutouts_split(raw_root, "train", class_to_idx, obj_size=obj_size)
    va_items, va_by_cls = load_cutouts_split(raw_root, "val", class_to_idx, obj_size=obj_size)
    te_items, te_by_cls = load_cutouts_split(raw_root, "test", class_to_idx, obj_size=obj_size)
    print(f"   train={len(tr_items)} | val={len(va_items)} | test={len(te_items)} cutouts ready in RAM.")

    specs = build_probe_specs(
        tr_items, tr_by_cls, va_items, va_by_cls, te_items, te_by_cls,
        supercat_map=supercat_map,
        spacings=spacings,
        orientations=args.orientations,
        train_crowded_mult=args.train_crowded_mult,
        seed=args.seed,
    )

    for idx_c, item in enumerate(pending, 1):
        t0 = time.time()
        uid = item["uid"]
        print(f"\n[{idx_c}/{len(pending)}] Evaluating: {uid}")
        ckpt = safe_torch_load(item["ckpt_path"], map_location="cpu")
        if ckpt.get("class_to_idx") and ckpt["class_to_idx"] != class_to_idx:
            raise ValueError(f"Class mapping mismatch in {item['ckpt_path']}!")

        arch_raw = ckpt["model"] if isinstance(ckpt.get("model"), str) else item["run_name"]
        arch = normalize_model_name(arch_raw)
        v1_noise = "off" if "noiseoff" in item["run_name"].lower() else "on"
        model = build_model(arch, num_classes=num_classes, dropout=0.0, pretrained=False, v1_noise=v1_noise)
        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)
        if hasattr(model, "set_developmental_stage"):
            model.set_developmental_stage("mature", progress=1.0)
        model.to(device).eval()

        hooks_map = get_canonical_layer_hooks(model)
        layer_names = list(hooks_map.keys())
        print(f"  arch={arch} | probed layers={layer_names} | readout={readout_modes}")

        # 1) Extract train/val/test isolated & train/val crowded features
        f_tr_iso, y_tr_iso, _ = extract_features_and_fc_acc(
            model, hooks_map, specs["train_iso"], tr_items, bg_tensor, readout_modes,
            device, args.batch_size, target_frac=target_frac, use_amp=use_amp,
        )
        f_va_iso, y_va_iso, _ = extract_features_and_fc_acc(
            model, hooks_map, specs["val_iso"], va_items, bg_tensor, readout_modes,
            device, args.batch_size, target_frac=target_frac, use_amp=use_amp,
        )
        f_tr_crd, y_tr_crd, _ = extract_features_and_fc_acc(
            model, hooks_map, specs["train_crowd"], tr_items, bg_tensor, readout_modes,
            device, args.batch_size, target_frac=target_frac, use_amp=use_amp,
        )
        f_va_crd, y_va_crd, _ = extract_features_and_fc_acc(
            model, hooks_map, specs["val_crowd"], va_items, bg_tensor, readout_modes,
            device, args.batch_size, target_frac=target_frac, use_amp=use_amp,
        )
        f_te_iso, y_te_iso, fc_iso_acc = extract_features_and_fc_acc(
            model, hooks_map, specs["test_iso"], te_items, bg_tensor, readout_modes,
            device, args.batch_size, target_frac=target_frac, use_amp=use_amp,
        )

        # 2) Fit 2 linear probes per (readout_mode, layer): Iso-trained & Crowd-trained
        iso_probes = {rm: {} for rm in readout_modes}
        crd_probes = {rm: {} for rm in readout_modes}
        iso_to_iso_acc = {rm: {} for rm in readout_modes}

        for rm in readout_modes:
            for ln in layer_names:
                p_iso = fit_linear_probe(f_tr_iso[rm][ln], y_tr_iso, f_va_iso[rm][ln], y_va_iso, num_classes, device)
                p_crd = fit_linear_probe(f_tr_crd[rm][ln], y_tr_crd, f_va_crd[rm][ln], y_va_crd, num_classes, device)
                iso_probes[rm][ln] = p_iso
                crd_probes[rm][ln] = p_crd
                iso_to_iso_acc[rm][ln] = eval_linear_probe(*p_iso[:4], f_te_iso[rm][ln], y_te_iso)

        # Free train/val feature tensors immediately before test sweep
        del f_tr_iso, f_va_iso, f_tr_crd, f_va_crd

        # 3) Sweep test grid: (ori, sim_mode, sp)
        fc_grid = {}
        layer_grid = {rm: {ln: {} for ln in layer_names} for rm in readout_modes}

        for (ori, sim_mode, sp), gspecs in specs["test_grid"].items():
            f_te_c, y_te_c, fc_acc = extract_features_and_fc_acc(
                model, hooks_map, gspecs, te_items, bg_tensor, readout_modes,
                device, args.batch_size, target_frac=target_frac, use_amp=use_amp,
            )
            gkey = f"{ori}|{sim_mode}|{sp}"
            fc_grid[gkey] = fc_acc
            for rm in readout_modes:
                for ln in layer_names:
                    W_i, b_i, mu_i, sd_i, _, _ = iso_probes[rm][ln]
                    W_c, b_c, mu_c, sd_c, _, _ = crd_probes[rm][ln]
                    a_i2c = eval_linear_probe(W_i, b_i, mu_i, sd_i, f_te_c[rm][ln], y_te_c)
                    a_c2c = eval_linear_probe(W_c, b_c, mu_c, sd_c, f_te_c[rm][ln], y_te_c)
                    ncc_info = compute_ncc(iso_to_iso_acc[rm][ln], a_i2c, chance=1.0 / num_classes)
                    cka_v = linear_cka(f_te_iso[rm][ln], f_te_c[rm][ln])
                    rsa_v = rsa_spearman(f_te_iso[rm][ln], f_te_c[rm][ln])
                    layer_grid[rm][ln][gkey] = {
                        "iso_to_crowd": a_i2c,
                        "crowd_to_crowd": a_c2c,
                        "ncc": ncc_info["ncc"],
                        "raw_cost": ncc_info["raw_cost"],
                        "ncc_reliable": ncc_info["reliable"],
                        "cka_iso_crowd": cka_v,
                        "rsa_iso_crowd": rsa_v,
                    }

        # 4) Aggregate pooled, by-similarity, by-orientation & fit 4-parameter spatial profiles
        fc_pooled_sp = {
            str(sp): float(np.mean([fc_grid[f"{o}|{s}|{sp}"] for o in args.orientations for s in ("similar", "dissimilar")]))
            for sp in spacings
        }
        fc_by_ori = {
            o: {str(sp): float(np.mean([fc_grid[f"{o}|{s}|{sp}"] for s in ("similar", "dissimilar")])) for sp in spacings}
            for o in args.orientations
        }
        fc_by_sim = {
            s: {str(sp): float(np.mean([fc_grid[f"{o}|{s}|{sp}"] for o in args.orientations])) for sp in spacings}
            for s in ("similar", "dissimilar")
        }
        fc_behavioral = {
            "iso_acc": fc_iso_acc,
            "pooled_by_spacing": fc_pooled_sp,
            "by_orientation": fc_by_ori,
            "by_similarity": fc_by_sim,
            "spatial_profile_pooled": fit_spatial_profile(spacings, [fc_pooled_sp[str(sp)] for sp in spacings], fc_iso_acc),
            "spatial_profile_by_sim": {
                s: fit_spatial_profile(spacings, [fc_by_sim[s][str(sp)] for sp in spacings], fc_iso_acc)
                for s in ("similar", "dissimilar")
            },
            "spatial_profile_by_ori": {
                o: fit_spatial_profile(spacings, [fc_by_ori[o][str(sp)] for sp in spacings], fc_iso_acc)
                for o in args.orientations
            },
        }

        readouts_out = {}
        for rm in readout_modes:
            readouts_out[rm] = {}
            for ln in layer_names:
                iso_a = iso_to_iso_acc[rm][ln]
                pooled_sp = {}
                for sp in spacings:
                    cells = [layer_grid[rm][ln][f"{o}|{s}|{sp}"] for o in args.orientations for s in ("similar", "dissimilar")]
                    i2c_m = float(np.mean([c["iso_to_crowd"] for c in cells]))
                    c2c_m = float(np.mean([c["crowd_to_crowd"] for c in cells]))
                    ncc_info = compute_ncc(iso_a, i2c_m, chance=1.0 / num_classes)
                    pooled_sp[str(sp)] = {
                        "iso_to_crowd": i2c_m,
                        "crowd_to_crowd": c2c_m,
                        "ncc": ncc_info["ncc"],
                        "raw_cost": ncc_info["raw_cost"],
                        "ncc_reliable": ncc_info["reliable"],
                        "cka_iso_crowd": float(np.mean([c["cka_iso_crowd"] for c in cells])),
                        "rsa_iso_crowd": float(np.mean([c["rsa_iso_crowd"] for c in cells])),
                    }
                by_sim = {}
                for s in ("similar", "dissimilar"):
                    by_sim[s] = {}
                    for sp in spacings:
                        cells = [layer_grid[rm][ln][f"{o}|{s}|{sp}"] for o in args.orientations]
                        i2c_m = float(np.mean([c["iso_to_crowd"] for c in cells]))
                        c2c_m = float(np.mean([c["crowd_to_crowd"] for c in cells]))
                        ncc_info = compute_ncc(iso_a, i2c_m, chance=1.0 / num_classes)
                        by_sim[s][str(sp)] = {
                            "iso_to_crowd": i2c_m,
                            "crowd_to_crowd": c2c_m,
                            "ncc": ncc_info["ncc"],
                            "cka_iso_crowd": float(np.mean([c["cka_iso_crowd"] for c in cells])),
                            "rsa_iso_crowd": float(np.mean([c["rsa_iso_crowd"] for c in cells])),
                        }
                by_ori = {}
                for o in args.orientations:
                    by_ori[o] = {}
                    for sp in spacings:
                        cells = [layer_grid[rm][ln][f"{o}|{s}|{sp}"] for s in ("similar", "dissimilar")]
                        by_ori[o][str(sp)] = {
                            "iso_to_crowd": float(np.mean([c["iso_to_crowd"] for c in cells])),
                            "crowd_to_crowd": float(np.mean([c["crowd_to_crowd"] for c in cells])),
                        }
                readouts_out[rm][ln] = {
                    "iso_to_iso": iso_a,
                    "iso_probe_val_acc": iso_probes[rm][ln][5],
                    "iso_probe_reg": iso_probes[rm][ln][4],
                    "crowd_probe_val_acc": crd_probes[rm][ln][5],
                    "crowd_probe_reg": crd_probes[rm][ln][4],
                    "pooled_by_spacing": pooled_sp,
                    "by_similarity": by_sim,
                    "by_orientation": by_ori,
                    "spatial_profile_pooled": fit_spatial_profile(
                        spacings, [pooled_sp[str(sp)]["iso_to_crowd"] for sp in spacings], iso_a
                    ),
                    "spatial_profile_by_sim": {
                        s: fit_spatial_profile(spacings, [by_sim[s][str(sp)]["iso_to_crowd"] for sp in spacings], iso_a)
                        for s in ("similar", "dissimilar")
                    },
                }

        results[uid] = {
            "uid": uid,
            "arch": arch,
            "run_name": item["run_name"],
            "ckpt_name": item["ckpt_name"],
            "parent_tag": item["parent_tag"],
            "scale": args.scale,
            "obj_size": obj_size,
            "spacings": spacings,
            "fc_behavioral": fc_behavioral,
            "readouts": readouts_out,
        }

        # Incremental checkpoint save after EVERY evaluated model!
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        write_markdown_report(md_path, results, spacings, readout_modes)

        # Print compact live summary
        dt = time.time() - t0
        prim = readouts_out[readout_modes[0]]
        sp_t = str(spacings[0])
        layer_str = " | ".join(
            f"{ln}: Iso {prim[ln]['iso_to_iso']*100:.1f}% / I2C({sp_t}) {prim[ln]['pooled_by_spacing'][sp_t]['iso_to_crowd']*100:.1f}% / C2C {prim[ln]['pooled_by_spacing'][sp_t]['crowd_to_crowd']*100:.1f}%"
            for ln in layer_names
        )
        print(f"  ✅ Done in {dt:.1f}s | FC Iso={fc_iso_acc*100:.1f}% | {layer_str}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n🎉 Saved incremental JSON  : {json_path}")
    print(f"📄 Saved Markdown Report  : {md_path}")
    return results


if __name__ == "__main__":
    main()

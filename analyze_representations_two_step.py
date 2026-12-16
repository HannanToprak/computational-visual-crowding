"""
analyze_representations_two_step.py
===================================
Zero-retraining mechanistic & representational analysis suite for Two-Step Cortical
Visual Crowding models (Extended VOneNet & CORnet-Z / CORnet-S) using existing checkpoints
and evaluation outputs.

Implements 6 publication-ready analyses (all selectable via --analyses):
  1. weight_change       : A1 — Module-wise relative weight change (Step 1 -> Step 2)
  2. frozen_audit        : A1 — Bit-for-bit frozen parameter & BatchNorm stats audit
  3. v1_filters          : A1 — V1 7x7 RGB filter visualization & Step 1->2 delta heatmaps
  4. v1_sf_ori           : A1 — 2D FFT spatial frequency, orientation selectivity (OSI),
                                and color-vs-luminance chromaticity analysis of V1 filters
  5. flanker_substitution: A2 — Flanker substitution error analysis from 15,250-sample
                                predictions_*.json + manifest.csv
  6. layer_cka           : Layer-wise representational analysis (V1, V2, V4, Adapter,
                           ResNet layer1..4, avgpool):
                             - Step 1 -> Step 2 Linear CKA per layer
                             - Isolated vs Crowded (64/96/128px) representational invariance
                             - Target-vs-Flanker linear readout / 1-NN separability per layer
                             - Cross-architecture (Extended VOneNet vs CORnet-Z) 9x9 CKA matrix

Outputs:
  - <out_dir>/mechanistic_analysis.json
  - <out_dir>/MECHANISTIC_ANALYSIS_REPORT.md
  - <out_dir>/figures/*.png (300 DPI publication figures)
"""

import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models_tinyimagenet import build_model, normalize_model_name
from train_crowding_tinyimagenet import safe_torch_load
from utils_tinyimagenet import device_from_arg

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


CANONICAL_MODULES = [
    "v1",
    "v2",
    "v4",
    "it",
    "fc",
    "adapter",
    "adapter_bn",
    "resnet.layer1",
    "resnet.layer2",
    "resnet.layer3",
    "resnet.layer4",
    "resnet.fc",
]

CKA_LAYERS = [
    "v1",
    "v2",
    "v4",
    "it",
    "adapter",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
    "avgpool",
]


# ---------------------------------------------------------------------------
# Helpers: Run Discovery & Step 1 <-> Step 2 Pairing
# ---------------------------------------------------------------------------

def _module_bucket(param_key: str) -> str:
    if param_key.startswith("v1."):
        return "v1"
    if param_key.startswith("v2."):
        return "v2"
    if param_key.startswith("v4."):
        return "v4"
    if param_key.startswith("it."):
        return "it"
    if param_key.startswith("fc."):
        return "fc"
    if param_key.startswith("adapter_bn."):
        return "adapter_bn"
    if param_key.startswith("adapter."):
        return "adapter"
    for grp in ("layer1", "layer2", "layer3", "layer4", "fc"):
        if param_key.startswith(f"resnet.m.{grp}.") or param_key.startswith(f"m.{grp}."):
            return f"resnet.{grp}"
    if param_key.startswith("resnet.m.conv1.") or param_key.startswith("resnet.m.bn1."):
        return "resnet.stem"
    return "other"


def _parse_run_meta(run_dir: Path, root_tag: str, ckpt_name: str):
    name = run_dir.name
    ckpt_path = run_dir / ckpt_name
    if not ckpt_path.exists():
        return None
    summary_path = run_dir / "summary.json"
    summary = {}
    if summary_path.exists():
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
        except Exception:
            summary = {}

    arch_raw = summary.get("model", name)
    try:
        arch = normalize_model_name(arch_raw)
    except ValueError:
        return None

    is_step2 = ("_s2" in name) or (run_dir.parent.name == "step2_crowding")
    stage = "step2" if is_step2 else "step1"

    m_seed = re.search(r"seed(\d+)", name)
    seed = int(m_seed.group(1)) if m_seed else 0

    if "biomimetic" in name:
        s1_mode = "biomimetic"
    elif "standard" in name:
        s1_mode = "standard"
    else:
        s1_mode = "unknown"

    if "v4only" in name:
        s2_strategy = "v4_only"
    elif "v1v2v4" in name:
        s2_strategy = "v1_v2_v4"
    else:
        s2_strategy = "step1"

    mat_tag = "mat80" if "mat80" in root_tag else ("mat120" if s1_mode == "biomimetic" else "std")
    if s1_mode == "standard":
        mat_tag = "std"

    short_label = f"{arch}|{mat_tag}|{s2_strategy}|s{seed}"
    return {
        "run_id": f"{root_tag}::{name}",
        "short_label": short_label,
        "run_name": name,
        "run_dir": str(run_dir),
        "ckpt_path": str(ckpt_path),
        "root_tag": root_tag,
        "arch": arch,
        "stage": stage,
        "s1_mode": s1_mode,
        "mat_tag": mat_tag,
        "s2_strategy": s2_strategy,
        "seed": seed,
        "summary": summary,
    }


def discover_all_runs(exp_roots, model_filter="*seed0*", ckpt_name="last.pt"):
    """Discover Step 1 and Step 2 runs across one or more experiment root directories
    (e.g. final_step1_aug_mat80, final_step1_aug)."""
    runs = []
    seen = set()
    for eroot in exp_roots:
        ep = Path(eroot)
        if not ep.exists():
            continue
        root_tag = ep.name
        sub_candidates = [ep / "step1_isolated", ep / "step2_crowding", ep]
        for sub in sub_candidates:
            if not sub.exists() or not sub.is_dir():
                continue
            for d_str in sorted(glob.glob(str(sub / model_filter))):
                d = Path(d_str)
                if not d.is_dir():
                    continue
                abs_d = str(d.resolve())
                if abs_d in seen:
                    continue
                meta = _parse_run_meta(d, root_tag, ckpt_name)
                if meta is not None:
                    seen.add(abs_d)
                    runs.append(meta)
    # Disambiguate any duplicate short_labels (e.g. standard run present in both mat80 & mat120 roots)
    seen_labels = {}
    for r in runs:
        lbl = r["short_label"]
        if lbl in seen_labels:
            r["short_label"] = f"{lbl}@{r['root_tag']}"
        else:
            seen_labels[lbl] = r["root_tag"]
    return runs


def pair_step2_to_step1(runs):
    """Match each Step 2 run to its exact Step 1 init checkpoint."""
    s1_by_key = {}
    s1_by_path = {}
    for r in runs:
        if r["stage"] == "step1":
            key = (r["root_tag"], r["arch"], r["s1_mode"], r["seed"])
            s1_by_key[key] = r
            s1_by_path[str(Path(r["ckpt_path"]).resolve())] = r

    pairs = []
    for r2 in runs:
        if r2["stage"] != "step2":
            continue
        init_p = r2["summary"].get("init_ckpt_path")
        r1 = None
        if init_p and Path(init_p).exists():
            r1 = s1_by_path.get(str(Path(init_p).resolve()))
            if r1 is None:
                # Build synthetic metadata directly from init_ckpt_path
                p_init = Path(init_p)
                r1 = _parse_run_meta(p_init.parent, r2["root_tag"], p_init.name)
        if r1 is None:
            key = (r2["root_tag"], r2["arch"], r2["s1_mode"], r2["seed"])
            r1 = s1_by_key.get(key)
        if r1 is not None:
            pairs.append((r1, r2))
    return pairs


def _load_state_dict(ckpt_path: str):
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    return ckpt, sd


# ---------------------------------------------------------------------------
# A1.1 & A1.2: Relative Weight Change + Frozen Parameter & BatchNorm Audit
# ---------------------------------------------------------------------------

def run_weight_change_and_frozen_audit(pairs, fig_dir: Path):
    weight_results = {}
    audit_results = {}

    for r1, r2 in pairs:
        _, sd1 = _load_state_dict(r1["ckpt_path"])
        _, sd2 = _load_state_dict(r2["ckpt_path"])
        arch = r2["arch"]
        strat = r2["s2_strategy"]
        label = r2["short_label"]

        # Which buckets MUST be strictly frozen?
        if strat == "v4_only":
            frozen_buckets = {"v1", "v2", "it", "fc", "adapter", "adapter_bn",
                              "resnet.stem", "resnet.layer1", "resnet.layer2",
                              "resnet.layer3", "resnet.layer4", "resnet.fc"}
        elif strat == "v1_v2_v4":
            frozen_buckets = {"it", "fc", "adapter", "adapter_bn",
                              "resnet.stem", "resnet.layer1", "resnet.layer2",
                              "resnet.layer3", "resnet.layer4", "resnet.fc"}
            if arch == "extended_vonenet":
                frozen_buckets.add("v1")
        else:
            frozen_buckets = set()

        mod_w1 = defaultdict(list)
        mod_w2 = defaultdict(list)
        frozen_param_max_diff = 0.0
        frozen_bn_max_diff = 0.0
        frozen_bn_num_batches_diff = 0
        frozen_violations = []
        trainable_bn_changed = []

        for k in sd1:
            if k not in sd2:
                continue
            t1 = sd1[k]
            t2 = sd2[k]
            bucket = _module_bucket(k)
            is_bn_stat = any(s in k for s in ("running_mean", "running_var", "num_batches_tracked"))

            if bucket in frozen_buckets:
                if t1.dtype == torch.long or "num_batches_tracked" in k:
                    diff_int = int((t2.long() - t1.long()).abs().max().item())
                    if diff_int > frozen_bn_num_batches_diff:
                        frozen_bn_num_batches_diff = diff_int
                    if diff_int > 0:
                        frozen_violations.append({"key": k, "max_diff": diff_int})
                else:
                    diff = float((t2.float() - t1.float()).abs().max().item())
                    if is_bn_stat:
                        frozen_bn_max_diff = max(frozen_bn_max_diff, diff)
                    else:
                        frozen_param_max_diff = max(frozen_param_max_diff, diff)
                    if diff > 0.0:
                        frozen_violations.append({"key": k, "max_diff": diff})
            else:
                if is_bn_stat and not torch.equal(t1, t2):
                    trainable_bn_changed.append(k)

            # Collect learnable floating tensors (exclude BN buffers) for weight delta
            if not is_bn_stat and t1.is_floating_point():
                mod_w1[bucket].append(t1.float().reshape(-1))
                mod_w2[bucket].append(t2.float().reshape(-1))

        per_mod = {}
        for mod in CANONICAL_MODULES:
            if mod not in mod_w1:
                continue
            w1 = torch.cat(mod_w1[mod])
            w2 = torch.cat(mod_w2[mod])
            dw = w2 - w1
            n1 = float(w1.norm().item())
            ndw = float(dw.norm().item())
            rel = (ndw / n1) if n1 > 1e-12 else 0.0
            cos = float(F.cosine_similarity(w1.unsqueeze(0), w2.unsqueeze(0)).item()) if (n1 > 1e-12 and w2.norm().item() > 1e-12) else 1.0
            per_mod[mod] = {
                "rel_l2_change": rel,
                "l2_delta": ndw,
                "l2_init": n1,
                "cosine_sim": cos,
                "num_params": int(w1.numel()),
            }

        weight_results[label] = {
            "arch": arch,
            "mat_tag": r2["mat_tag"],
            "s1_mode": r2["s1_mode"],
            "s2_strategy": strat,
            "seed": r2["seed"],
            "s1_run": r1["run_name"],
            "s2_run": r2["run_name"],
            "modules": per_mod,
        }

        passed = (len(frozen_violations) == 0)
        audit_results[label] = {
            "passed": passed,
            "frozen_param_max_abs_diff": frozen_param_max_diff,
            "frozen_bn_stat_max_abs_diff": frozen_bn_max_diff,
            "frozen_bn_batches_tracked_diff": frozen_bn_num_batches_diff,
            "num_violations": len(frozen_violations),
            "violations": frozen_violations[:10],
            "trainable_bn_updated_count": len(trainable_bn_changed),
        }

    # Plot Figure 1: Relative weight change across V1, V2, V4
    if HAS_MPL and weight_results:
        labels = sorted(weight_results.keys())
        v1_vals = [weight_results[l]["modules"].get("v1", {}).get("rel_l2_change", 0.0) * 100 for l in labels]
        v2_vals = [weight_results[l]["modules"].get("v2", {}).get("rel_l2_change", 0.0) * 100 for l in labels]
        v4_vals = [weight_results[l]["modules"].get("v4", {}).get("rel_l2_change", 0.0) * 100 for l in labels]

        x = np.arange(len(labels))
        w = 0.26
        fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.15), 5.2))
        ax.bar(x - w, v1_vals, w, label="V1", color="#4C78A8")
        ax.bar(x,     v2_vals, w, label="V2", color="#F58518")
        ax.bar(x + w, v4_vals, w, label="V4", color="#E45756")
        ax.set_ylabel("Relative Weight Change  ||W_S2 - W_S1|| / ||W_S1||  (%)")
        ax.set_title("Step 1 → Step 2 Cortical Relative Weight Change (V1 / V2 / V4)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_relative_weight_change.png", dpi=300)
        plt.close(fig)

    return weight_results, audit_results


# ---------------------------------------------------------------------------
# A1.3 & A1.4: V1 Filter Visualization + 2D FFT SF, Orientation & Color
# ---------------------------------------------------------------------------

def _analyze_v1_filter_bank(weight_np: np.ndarray, fft_size: int = 64):
    """Analyze a [N, 3, K, K] V1 filter bank:
      - Radial spatial frequency power spectrum (cycles/pixel)
      - Mean SF, Low-SF (<0.15 cyc/px) vs High-SF (>=0.25 cyc/px) energy fractions
      - Orientation Selectivity Index (OSI in [0, 1]) via 2*theta circular resultant
      - Preferred orientation angle in [0, 180)
      - Chromaticity (Color vs Luminance energy ratio in [0, 1])
    """
    N, C, K, _ = weight_np.shape
    freqs = np.fft.fftshift(np.fft.fftfreq(fft_size))  # cycles/pixel in [-0.5, 0.5)
    fy, fx = np.meshgrid(freqs, freqs, indexing="ij")
    fr = np.sqrt(fx ** 2 + fy ** 2)
    theta = np.mod(np.arctan2(fy, fx), np.pi)  # orientation in [0, pi)

    # Radial bins from 0.02 to 0.50 cycles/pixel
    radial_edges = np.linspace(0.0, 0.5, 26)
    radial_centers = 0.5 * (radial_edges[:-1] + radial_edges[1:])
    radial_profiles = np.zeros((N, len(radial_centers)), dtype=np.float64)

    mean_sfs = []
    low_sf_fracs = []
    high_sf_fracs = []
    osis = []
    pref_oris = []
    color_ratios = []

    valid_mask = fr > 1e-6

    for i in range(N):
        w = weight_np[i].astype(np.float64)  # (3, K, K)
        # Remove per-channel mean (DC) for spectral & color analysis
        w_zm = w - w.mean(axis=(1, 2), keepdims=True)
        total_energy = float(np.sum(w_zm ** 2))
        if total_energy < 1e-12:
            continue

        # Color vs Luminance decomposition:
        # Luminance component = projection onto (1,1,1)/sqrt(3)
        lum = w_zm.mean(axis=0, keepdims=True)  # (1, K, K)
        e_lum = float(3.0 * np.sum(lum ** 2))
        e_col = max(0.0, total_energy - e_lum)
        color_ratios.append(e_col / (total_energy + 1e-12))

        # 2D FFT power averaged across RGB channels
        power = np.zeros((fft_size, fft_size), dtype=np.float64)
        for ch in range(C):
            pad = np.zeros((fft_size, fft_size), dtype=np.float64)
            pad[:K, :K] = w_zm[ch]
            F2 = np.fft.fftshift(np.fft.fft2(pad))
            power += (np.abs(F2) ** 2)
        power_valid = power[valid_mask]
        psum = float(power_valid.sum())
        if psum < 1e-12:
            continue

        fr_v = fr[valid_mask]
        th_v = theta[valid_mask]
        p_norm = power_valid / psum

        mean_sfs.append(float(np.sum(p_norm * fr_v)))
        low_sf_fracs.append(float(np.sum(p_norm[fr_v < 0.15])))
        high_sf_fracs.append(float(np.sum(p_norm[fr_v >= 0.25])))

        # Circular resultant at 2*theta (since theta in [0, pi))
        res = np.sum(p_norm * np.exp(1j * 2.0 * th_v))
        osis.append(float(np.abs(res)))
        pref_angle = float(0.5 * np.mod(np.angle(res), 2.0 * np.pi) * 180.0 / np.pi)
        pref_oris.append(pref_angle)

        for b in range(len(radial_centers)):
            m = (fr >= radial_edges[b]) & (fr < radial_edges[b + 1])
            radial_profiles[i, b] = float(power[m].sum() / psum)

    return {
        "num_filters": int(N),
        "kernel_size": int(K),
        "mean_sf_cyc_per_px": float(np.mean(mean_sfs)) if mean_sfs else 0.0,
        "std_sf_cyc_per_px": float(np.std(mean_sfs)) if mean_sfs else 0.0,
        "low_sf_energy_frac": float(np.mean(low_sf_fracs)) if low_sf_fracs else 0.0,
        "high_sf_energy_frac": float(np.mean(high_sf_fracs)) if high_sf_fracs else 0.0,
        "mean_osi": float(np.mean(osis)) if osis else 0.0,
        "std_osi": float(np.std(osis)) if osis else 0.0,
        "mean_color_ratio": float(np.mean(color_ratios)) if color_ratios else 0.0,
        "std_color_ratio": float(np.std(color_ratios)) if color_ratios else 0.0,
        "radial_freqs": radial_centers.tolist(),
        "radial_power_mean": radial_profiles.mean(axis=0).tolist(),
        "per_filter_sf": mean_sfs,
        "per_filter_osi": osis,
        "per_filter_color": color_ratios,
        "per_filter_pref_ori": pref_oris,
    }


def _extract_v1_weight(sd: dict, arch: str):
    if arch in ("cornet_z", "cornet_z_dn", "cornet_z_orig"):
        if "v1.conv.weight" in sd:
            return sd["v1.conv.weight"].float().cpu().numpy()
    elif arch in ("cornet_s", "cornet_s_orig"):
        if "v1.conv1.weight" in sd:
            return sd["v1.conv1.weight"].float().cpu().numpy()
    elif arch in ("extended_vonenet", "vonenet"):
        if "v1.simple_conv_q0.weight" in sd:
            return sd["v1.simple_conv_q0.weight"].float().cpu().numpy()
    return None


def _normalize_rgb_filter(f: np.ndarray) -> np.ndarray:
    """Map a (3, K, K) filter cleanly to [0, 1] for RGB display."""
    arr = np.transpose(f, (1, 2, 0))  # (K, K, 3)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-8:
        return np.full_like(arr, 0.5)
    return (arr - lo) / (hi - lo)


def _render_filter_mosaic(weight_np: np.ndarray, max_filters: int = 64, pad: int = 1):
    N, _, K, _ = weight_np.shape
    n_show = min(N, max_filters)
    # Sort by L2 energy descending so strongest filters appear top-left
    energies = np.sum(weight_np[:N] ** 2, axis=(1, 2, 3))
    order = np.argsort(-energies)[:n_show]
    grid_n = int(math.ceil(math.sqrt(n_show)))
    canvas = np.ones((grid_n * (K + pad) + pad, grid_n * (K + pad) + pad, 3), dtype=np.float32) * 0.88
    for idx, fi in enumerate(order):
        r, c = divmod(idx, grid_n)
        y0 = pad + r * (K + pad)
        x0 = pad + c * (K + pad)
        canvas[y0:y0 + K, x0:x0 + K] = _normalize_rgb_filter(weight_np[fi])
    return canvas


def run_v1_filter_and_spectral_analysis(runs, pairs, fig_dir: Path):
    spectral_results = {}
    filter_banks = {}

    # Deduplicate Extended VOneNet fixed Gabor bank (only need one reference entry)
    seen_extvone_gabor = False

    for r in runs:
        arch = r["arch"]
        # Skip v4_only in V1 analysis (V1 is identical to Step 1)
        if r["stage"] == "step2" and r["s2_strategy"] == "v4_only":
            continue
        if arch == "extended_vonenet":
            if seen_extvone_gabor:
                continue
            seen_extvone_gabor = True
            key_label = "extended_vonenet|fixed_gabor_v1"
        else:
            key_label = r["short_label"]

        _, sd = _load_state_dict(r["ckpt_path"])
        w = _extract_v1_weight(sd, arch)
        if w is None:
            continue
        filter_banks[key_label] = w
        spectral_results[key_label] = _analyze_v1_filter_bank(w)

    # Figure 2: Side-by-side V1 filter grids (Step 1 CORnet-Z + Extended VOneNet Gabor)
    if HAS_MPL and filter_banks:
        s1_keys = [k for k in sorted(filter_banks.keys()) if ("|step1|" in k or "fixed_gabor" in k)]
        if not s1_keys:
            s1_keys = sorted(filter_banks.keys())[:4]
        ncols = len(s1_keys)
        fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.4))
        if ncols == 1:
            axes = [axes]
        for ax, k in zip(axes, s1_keys):
            mosaic = _render_filter_mosaic(filter_banks[k], max_filters=64)
            ax.imshow(mosaic, interpolation="nearest")
            sp = spectral_results[k]
            ax.set_title(
                f"{k}\nSF={sp['mean_sf_cyc_per_px']:.3f} | OSI={sp['mean_osi']:.2f} | Col={sp['mean_color_ratio']:.2f}",
                fontsize=8.5,
            )
            ax.axis("off")
        fig.suptitle("V1 Filter Banks (Sorted by L2 Norm)", fontsize=12, y=0.98)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_v1_filters_grid.png", dpi=300)
        plt.close(fig)

    # Figure 3: Step 1 -> Step 2 V1 filter delta heatmaps for CORnet-Z v1_v2_v4
    delta_pairs = [(r1, r2) for (r1, r2) in pairs if r2["arch"] in ("cornet_z", "cornet_z_orig", "cornet_z_dn", "cornet_s", "cornet_s_orig") and r2["s2_strategy"] == "v1_v2_v4"]
    if HAS_MPL and delta_pairs:
        ncols = len(delta_pairs)
        fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.2))
        if ncols == 1:
            axes = [axes]
        for ax, (r1, r2) in zip(axes, delta_pairs):
            _, sd1 = _load_state_dict(r1["ckpt_path"])
            _, sd2 = _load_state_dict(r2["ckpt_path"])
            w1 = _extract_v1_weight(sd1, r2["arch"])
            w2 = _extract_v1_weight(sd2, r2["arch"])
            if w1 is None or w2 is None:
                continue
            # Per-filter relative L2 change arranged in 8x8 heatmap
            n = w1.shape[0]
            rel_f = np.linalg.norm((w2 - w1).reshape(n, -1), axis=1) / (np.linalg.norm(w1.reshape(n, -1), axis=1) + 1e-12) * 100.0
            g = int(math.ceil(math.sqrt(n)))
            grid = np.zeros((g * g,), dtype=np.float64)
            grid[:n] = rel_f
            im = ax.imshow(grid.reshape(g, g), cmap="magma", vmin=0, vmax=max(5.0, float(np.percentile(rel_f, 98))))
            ax.set_title(f"{r2['short_label']}\nMean ΔW={rel_f.mean():.2f}% | Max={rel_f.max():.2f}%", fontsize=8.5)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% ΔW")
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("Per-Filter V1 Weight Shift (Step 1 → Step 2 v1_v2_v4)", fontsize=12, y=0.98)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_v1_filter_deltas.png", dpi=300)
        plt.close(fig)

    # Figure 4: 3-panel SF profile, OSI, and Color vs Luminance comparison
    if HAS_MPL and spectral_results:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
        keys = sorted(spectral_results.keys())
        # Panel A: Radial SF curves
        for k in keys:
            sp = spectral_results[k]
            axes[0].plot(sp["radial_freqs"], sp["radial_power_mean"], marker="o", markersize=2.5, linewidth=1.6, label=k)
        axes[0].set_xlabel("Spatial Frequency (cycles / pixel)")
        axes[0].set_ylabel("Normalized Power")
        axes[0].set_title("V1 Radial Spatial Frequency Spectrum")
        axes[0].grid(True, linestyle="--", alpha=0.35)
        axes[0].legend(fontsize=7)

        # Panel B: Low-SF fraction vs High-SF fraction
        x = np.arange(len(keys))
        lows = [spectral_results[k]["low_sf_energy_frac"] * 100 for k in keys]
        highs = [spectral_results[k]["high_sf_energy_frac"] * 100 for k in keys]
        axes[1].bar(x - 0.18, lows, 0.35, label="Low-SF (<0.15 cyc/px)", color="#4C78A8")
        axes[1].bar(x + 0.18, highs, 0.35, label="High-SF (>=0.25 cyc/px)", color="#E45756")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(keys, rotation=32, ha="right", fontsize=7.5)
        axes[1].set_ylabel("Spectral Energy (%)")
        axes[1].set_title("Low-SF vs High-SF Energy Distribution")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
        axes[1].legend(fontsize=8)

        # Panel C: OSI vs Chromaticity (Color Ratio)
        osis = [spectral_results[k]["mean_osi"] for k in keys]
        cols = [spectral_results[k]["mean_color_ratio"] for k in keys]
        axes[2].bar(x - 0.18, osis, 0.35, label="Orientation Selectivity (OSI)", color="#54A24B")
        axes[2].bar(x + 0.18, cols, 0.35, label="Color Chromaticity Ratio", color="#B279A2")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(keys, rotation=32, ha="right", fontsize=7.5)
        axes[2].set_ylim(0, 1.05)
        axes[2].set_title("Orientation Selectivity & Color Tuning")
        axes[2].grid(axis="y", linestyle="--", alpha=0.35)
        axes[2].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_v1_sf_ori_color.png", dpi=300)
        plt.close(fig)

    # Strip per-filter lists from JSON summary? Keep compact summary + radial curve
    compact_spectral = {}
    for k, v in spectral_results.items():
        compact_spectral[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("per_filter_")}
    return compact_spectral


# ---------------------------------------------------------------------------
# A2: Flanker Substitution Error Analysis (from predictions_*.json + manifest.csv)
# ---------------------------------------------------------------------------

def _locate_manifest(crowding_dir: str):
    p = Path(crowding_dir)
    if (p / p.name).is_dir():
        p = p / p.name
    matches = list(p.glob("**/manifest.csv"))
    if not matches:
        return None, []
    mpath = matches[0]
    with open(mpath, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return mpath, rows


def _get_row_relpath(row: dict) -> str:
    for col in ("relative_path", "relpath", "filepath", "image_path", "path"):
        val = row.get(col)
        if val:
            return str(val).replace("\\", "/")
    return ""


def _extract_flanker_classes_from_row(row: dict, image_path_str: str, known_classes: set):
    """Extract set of flanker class names from manifest row (supports multiple naming conventions)
    and falls back to filename parsing (e.g., flk_<class_name>_...)."""
    flankers = set()

    # 1. Inspect manifest columns mentioning 'flanker'
    for col, val in row.items():
        cl = col.lower()
        if "flanker" not in cl or not val:
            continue
        if any(skip in cl for skip in ("mode", "dist", "spacing", "count", "num", "pos", "ecc", "sigma", "supercategory", "img_id")):
            continue
        sval = str(val).strip()
        if not sval or sval.lower() in ("none", "nan", "null", "[]"):
            continue
        # Try JSON list / pipe / comma / semicolon separated
        if sval.startswith("["):
            try:
                parsed = json.loads(sval.replace("'", '"'))
                for item in parsed:
                    it = str(item).strip()
                    if it in known_classes:
                        flankers.add(it)
            except Exception:
                pass
        for tok in re.split(r"[|,;/]+", sval):
            tok = tok.strip()
            if tok in known_classes:
                flankers.add(tok)
            else:
                # Could be a filepath like .../teddy_bear/0090.png
                for part in Path(tok).parts:
                    if part in known_classes:
                        flankers.add(part)

    # 2. Fallback: filename convention "..._flk_<class_name>_..."
    if not flankers and image_path_str:
        fname = Path(image_path_str).name
        if "_flk_" in fname:
            after = fname.split("_flk_", 1)[1]
            # Longest known class prefix match
            for cls in sorted(known_classes, key=len, reverse=True):
                if after.startswith(cls + "_") or after.startswith(cls + "."):
                    flankers.add(cls)
                    break
    return flankers


def run_flanker_substitution_analysis(pred_dirs, crowding_dir: str, fig_dir: Path):
    mpath, rows = _locate_manifest(crowding_dir)
    if not rows:
        print(f"⚠️ Flanker substitution skipped: manifest.csv not found under '{crowding_dir}'.")
        return {}

    print(f"📄 Manifest loaded ({len(rows)} rows, columns={list(rows[0].keys())})")

    # Build lookup by normalized relative path / filename / sample_idx
    row_by_name = {}
    row_by_rel = {}
    for idx, row in enumerate(rows):
        rp = _get_row_relpath(row)
        if rp:
            row_by_rel[rp] = row
            row_by_name[Path(rp).name] = row

    pred_files = []
    seen = set()
    for pd in pred_dirs:
        pp = Path(pd)
        if not pp.exists():
            continue
        for jf in sorted(pp.glob("**/predictions_*.json")):
            # Skip training-split test predictions (not 15,250 psychophysical suite)
            if jf.name == "predictions_test.json":
                continue
            abs_j = str(jf.resolve())
            if abs_j not in seen:
                seen.add(abs_j)
                pred_files.append(jf)

    if not pred_files:
        print(f"⚠️ No predictions_*.json files found in {pred_dirs}.")
        return {}

    sub_results = {}
    for jf in pred_files:
        with open(jf, "r", encoding="utf-8") as f:
            preds = json.load(f)
        if not preds or not isinstance(preds, list):
            continue

        known_classes = {p["true_class_name"] for p in preds if isinstance(p, dict) and "true_class_name" in p}
        n_classes = max(len(known_classes), 50)

        tag = f"{jf.parent.parent.name}/{jf.parent.name}::{jf.stem.replace('predictions_', '')}"
        overall = {"total": 0, "correct": 0, "errors": 0, "sub_errors": 0, "chance_sum": 0.0}
        by_spacing = defaultdict(lambda: {"total": 0, "correct": 0, "errors": 0, "sub_errors": 0, "chance_sum": 0.0})
        by_cond = defaultdict(lambda: {"total": 0, "correct": 0, "errors": 0, "sub_errors": 0, "chance_sum": 0.0})

        matched_flankers = 0
        for p in preds:
            sp = int(p.get("spacing_px", 0))
            if sp <= 0:
                continue
            sidx = int(p.get("sample_idx", -1))
            img_p = str(p.get("image_path", "")).replace("\\", "/")

            row = None
            if 0 <= sidx < len(rows):
                cand = rows[sidx]
                cand_rp = _get_row_relpath(cand)
                if not cand_rp or Path(cand_rp).name == Path(img_p).name:
                    row = cand
            if row is None:
                row = row_by_name.get(Path(img_p).name, {})

            true_cls = p.get("true_class_name", "")
            pred_cls = p.get("predicted_class_name", "")
            flankers = _extract_flanker_classes_from_row(row, img_p, known_classes)
            # Exclude same-class flankers from substitution accounting (would be correct, not error)
            diff_flankers = {fc for fc in flankers if fc != true_cls}
            if not diff_flankers:
                continue

            matched_flankers += 1
            is_corr = bool(p.get("is_correct", pred_cls == true_cls))
            is_sub = (not is_corr) and (pred_cls in diff_flankers)
            chance = len(diff_flankers) / float(n_classes - 1)
            cond = p.get("condition", "unknown")

            for bucket in (overall, by_spacing[sp], by_cond[cond]):
                bucket["total"] += 1
                if is_corr:
                    bucket["correct"] += 1
                else:
                    bucket["errors"] += 1
                    bucket["chance_sum"] += chance
                    if is_sub:
                        bucket["sub_errors"] += 1

        if matched_flankers == 0:
            print(f"⚠️ Could not extract flanker classes for {jf.name} — check manifest.csv columns!")
            continue

        def _fmt(b):
            tot = b["total"]
            errs = b["errors"]
            acc = b["correct"] / tot if tot else 0.0
            raw_sub = b["sub_errors"] / tot if tot else 0.0
            cond_sub = b["sub_errors"] / errs if errs else 0.0
            chance = b["chance_sum"] / errs if errs else 0.0
            lift = (cond_sub / chance) if chance > 1e-12 else 0.0
            return {
                "total": tot,
                "acc": acc,
                "raw_sub_rate": raw_sub,
                "cond_sub_rate": cond_sub,
                "chance_sub_rate": chance,
                "sub_lift_over_chance": lift,
            }

        sub_results[tag] = {
            "overall": _fmt(overall),
            "by_spacing": {str(sp): _fmt(v) for sp, v in sorted(by_spacing.items())},
            "by_condition": {c: _fmt(v) for c, v in sorted(by_cond.items())},
        }

    # Plot Figure 5: Conditional Flanker Substitution Rate at 64 / 96 / 128 px
    if HAS_MPL and sub_results:
        keys = sorted(sub_results.keys())
        fig, ax = plt.subplots(figsize=(max(10, len(keys) * 0.85), 5.2))
        x = np.arange(len(keys))
        w = 0.25
        for idx, (sp, col) in enumerate([("64", "#E45756"), ("96", "#F58518"), ("128", "#4C78A8")]):
            vals = [sub_results[k]["by_spacing"].get(sp, {}).get("cond_sub_rate", 0.0) * 100 for k in keys]
            ax.bar(x + (idx - 1) * w, vals, w, label=f"{sp}px", color=col)
        # Chance reference line
        chances = [sub_results[k]["overall"]["chance_sub_rate"] * 100 for k in keys]
        if chances:
            ax.axhline(float(np.mean(chances)), color="black", linestyle="--", linewidth=1.2,
                       label=f"Chance ({np.mean(chances):.1f}%)")
        short_names = [f"{'mat80' if 'mat80' in k else 'mat120'}:{k.split('::')[-1]}" for k in keys]
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=7.5)
        ax.set_ylabel("Conditional Flanker Substitution Rate (%)")
        ax.set_title("Flanker Substitution Errors Given Misclassification (by Spacing)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_flanker_substitution.png", dpi=300)
        plt.close(fig)

    return sub_results


# ---------------------------------------------------------------------------
# Layer-wise Representational Analysis & Linear CKA
# ---------------------------------------------------------------------------

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Unbiased-style centered Linear CKA (Kornblith et al., 2019) between (N, D1) and (N, D2)."""
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    # Use Gram-free O(N*D1*D2) when D small or Gram O(N^2*D) when N <= D
    if X.shape[0] <= min(X.shape[1], Y.shape[1]):
        K = X @ X.T
        L = Y @ Y.T
        num = float(np.sum(K * L))
        den = float(np.linalg.norm(K) * np.linalg.norm(L))
    else:
        XtY = X.T @ Y
        XtX = X.T @ X
        YtY = Y.T @ Y
        num = float(np.sum(XtY ** 2))
        den = float(np.linalg.norm(XtX) * np.linalg.norm(YtY))
    return (num / den) if den > 1e-12 else 0.0


def mean_paired_cosine(X: np.ndarray, Y: np.ndarray) -> float:
    """Mean per-sample cosine similarity between paired (N, D) matrices."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    return float(np.mean(np.sum(Xn * Yn, axis=1)))


def nearest_centroid_loo_acc(X: np.ndarray, labels: np.ndarray) -> float:
    """Fast leave-one-out cosine nearest-centroid classification accuracy (measures linear class separability)."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    classes = np.unique(labels)
    if len(classes) < 2:
        return 0.0
    sums = {c: Xn[labels == c].sum(axis=0) for c in classes}
    counts = {c: int((labels == c).sum()) for c in classes}
    cls_list = list(classes)
    cls_to_pos = {c: i for i, c in enumerate(cls_list)}
    base_centroids = np.stack([sums[c] / max(counts[c], 1) for c in cls_list], axis=0)
    base_centroids /= (np.linalg.norm(base_centroids, axis=1, keepdims=True) + 1e-12)

    correct = 0
    for i in range(len(labels)):
        c = labels[i]
        pos = cls_to_pos[c]
        sims = base_centroids @ Xn[i]
        # Replace own class centroid with leave-one-out centroid
        if counts[c] > 1:
            loo = (sums[c] - Xn[i]) / (counts[c] - 1)
            loo /= (np.linalg.norm(loo) + 1e-12)
            sims[pos] = float(np.dot(loo, Xn[i]))
        else:
            sims[pos] = -2.0
        if cls_list[int(np.argmax(sims))] == c:
            correct += 1
    return correct / float(len(labels))


class _SimpleImageDataset(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths = paths
        self.labels = labels
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with open(self.paths[idx], "rb") as f:
            img = Image.open(f).convert("RGB")
        return self.tf(img), self.labels[idx]


def _build_paired_crowding_probe(crowding_dir: str, class_to_idx: dict, max_targets: int = 250):
    """Build 1-to-1 target-paired probe sets from advanced_crowding_stimuli_final:
      - 'isolated' : ecc0_isolated (up to max_targets unique targets)
      - 'H64', 'H96', 'H128' : ecc0_horizontal_random at 64/96/128px matched to the EXACT same target IDs!
      - 'V64', 'V96', 'V128' : ecc0_vertical_random at 64/96/128px matched to the EXACT same target IDs!
    """
    mpath, rows = _locate_manifest(crowding_dir)
    if not rows:
        return None
    stim_root = mpath.parent

    def _target_id(row):
        # Extract unique target stem (e.g. target_img_id, target_id, or filename prefix)
        for col in ("target_img_id", "target_id", "target_image", "target_filename", "target_stem"):
            if row.get(col):
                return f"{row.get('target_class', '')}::{Path(str(row[col])).stem}"
        rp = _get_row_relpath(row)
        stem = Path(rp).stem
        stem = re.split(r"(_flk_|_sp\d+|_iso)", stem)[0]
        cls = row.get("target_class") or row.get("class") or Path(rp).parent.name
        return f"{cls}::{stem}"

    def _resolve_img(row):
        rp = _get_row_relpath(row)
        if not rp:
            return None
        p = stim_root / rp
        if p.exists():
            return p
        return None

    # Index by (probe_key, target_id)
    buckets = defaultdict(dict)
    for row in rows:
        cond = (row.get("condition") or "").lower()
        try:
            sp = int(float(row.get("spacing_px", 0)))
        except Exception:
            sp = 0
        cls = row.get("target_class") or row.get("class") or ""
        if cls not in class_to_idx:
            continue
        p = _resolve_img(row)
        if p is None:
            continue
        tid = _target_id(row)
        lbl = class_to_idx[cls]

        if cond == "ecc0_isolated" or ("ecc0" in cond and "isolated" in cond):
            buckets["isolated"].setdefault(tid, (str(p), lbl))
        elif "ecc0_horizontal_random" in cond or ("ecc0" in cond and "horizontal" in cond and "random" in cond):
            if sp in (64, 96, 128):
                buckets[f"H{sp}"].setdefault(tid, (str(p), lbl))
        elif "ecc0_vertical_random" in cond or ("ecc0" in cond and "vertical" in cond and "random" in cond):
            if sp in (64, 96, 128):
                buckets[f"V{sp}"].setdefault(tid, (str(p), lbl))

    iso_tids = sorted(buckets["isolated"].keys())
    if not iso_tids:
        return None

    # Find common target IDs across isolated and available crowding conditions
    probe_keys = ["isolated"] + [k for k in ("H64", "H96", "H128", "V64", "V96", "V128") if len(buckets[k]) > 0]
    common_tids = set(iso_tids)
    for k in probe_keys[1:]:
        inter = common_tids & set(buckets[k].keys())
        if len(inter) >= 20:
            common_tids = inter

    common_tids = sorted(common_tids)[:max_targets]
    paired = {}
    for k in probe_keys:
        if all(t in buckets[k] for t in common_tids):
            paths = [buckets[k][t][0] for t in common_tids]
            labels = np.array([buckets[k][t][1] for t in common_tids], dtype=np.int64)
            paired[k] = (paths, labels)

    return paired if "isolated" in paired else None


def _get_hook_modules(model: nn.Module):
    """Map canonical layer names to PyTorch submodules for Extended VOneNet, CORnet-Z, CORnet-S, CORnet-S Original."""
    hooks_map = {}
    for name in ("v1", "v2", "v4", "it"):
        if hasattr(model, name):
            hooks_map[name] = getattr(model, name)
    if hasattr(model, "adapter_bn"):
        hooks_map["adapter"] = model.adapter_bn
    elif hasattr(model, "adapter"):
        hooks_map["adapter"] = model.adapter

    backend = model.resnet.m if hasattr(model, "resnet") else getattr(model, "m", None)
    if backend is not None:
        for lname in ("layer1", "layer2", "layer3", "layer4", "avgpool"):
            if hasattr(backend, lname):
                hooks_map[lname] = getattr(backend, lname)
    elif hasattr(model, "avgpool"):
        hooks_map["avgpool"] = model.avgpool
    return hooks_map


@torch.no_grad()
def _extract_layer_activations(model: nn.Module, paths, labels, device, batch_size=64, num_workers=2):
    """Extract global-average-pooled activation matrices (N, C) for all hooked layers."""
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = _SimpleImageDataset(paths, labels, tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=(device.type == "cuda"))

    hooks_map = _get_hook_modules(model)
    storage = {k: [] for k in hooks_map}
    handles = []

    def _make_hook(lname):
        def _hook(_mod, _inp, out):
            t = out.detach().float()
            if t.ndim == 4:
                # Global average pool -> (B, C)
                t = t.mean(dim=(2, 3))
            elif t.ndim > 2:
                t = t.flatten(1)
            storage[lname].append(t.cpu().numpy())
        return _hook

    for lname, mod in hooks_map.items():
        handles.append(mod.register_forward_hook(_make_hook(lname)))

    model.eval()
    use_amp = (device.type == "cuda")
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            _ = model(x)

    for h in handles:
        h.remove()

    return {k: np.concatenate(v, axis=0) for k, v in storage.items() if v}


def run_layer_cka_analysis(runs, pairs, crowding_dir: str, device, fig_dir: Path,
                           max_targets=250, batch_size=64, num_workers=2):
    # Extract shared class_to_idx from first available checkpoint
    class_to_idx = None
    for r in runs:
        ckpt, _ = _load_state_dict(r["ckpt_path"])
        if isinstance(ckpt, dict) and "class_to_idx" in ckpt:
            class_to_idx = ckpt["class_to_idx"]
            break
    if class_to_idx is None:
        print("⚠️ Layer CKA skipped: no class_to_idx found in checkpoints.")
        return {}

    paired = _build_paired_crowding_probe(crowding_dir, class_to_idx, max_targets=max_targets)
    if paired is None:
        print(f"⚠️ Layer CKA skipped: could not build paired isolated/crowded probe from '{crowding_dir}'.")
        return {}

    n_probe = len(paired["isolated"][0])
    print(f"🔬 Layer-wise CKA Probe: {n_probe} target-paired images across conditions {list(paired.keys())}")

    # Extract activations once per run across all probe conditions
    acts_by_label = {}
    for r in runs:
        if r["arch"] == "baseline":
            continue
        ckpt, sd = _load_state_dict(r["ckpt_path"])
        args_meta = ckpt.get("args", {}) if isinstance(ckpt, dict) and isinstance(ckpt.get("args"), dict) else {}
        dropout = float(args_meta.get("dropout", 0.3))
        v1_noise = args_meta.get("v1_noise", "on")
        model = build_model(r["arch"], num_classes=len(class_to_idx), dropout=dropout,
                            pretrained=False, v1_noise=v1_noise)
        if hasattr(model, "set_developmental_stage"):
            model.set_developmental_stage("mature")
        model.load_state_dict(sd, strict=True)
        model.to(device)
        model.eval()

        cond_acts = {}
        for ck, (paths, labels) in paired.items():
            cond_acts[ck] = _extract_layer_activations(model, paths, labels, device,
                                                       batch_size=batch_size, num_workers=num_workers)
        acts_by_label[r["short_label"]] = cond_acts
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 1. Step 1 -> Step 2 Layer-wise CKA (on isolated and on crowded H96+V96)
    s1_to_s2_cka = {}
    for r1, r2 in pairs:
        l1, l2 = r1["short_label"], r2["short_label"]
        if l1 not in acts_by_label or l2 not in acts_by_label:
            continue
        iso_cka = {}
        crowd_cka = {}
        crowd_keys = [k for k in ("H96", "V96", "H64", "V64") if k in paired]
        for lname in CKA_LAYERS:
            if lname not in acts_by_label[l1]["isolated"] or lname not in acts_by_label[l2]["isolated"]:
                continue
            iso_cka[lname] = linear_cka(acts_by_label[l1]["isolated"][lname],
                                        acts_by_label[l2]["isolated"][lname])
            if crowd_keys:
                X1 = np.concatenate([acts_by_label[l1][ck][lname] for ck in crowd_keys], axis=0)
                X2 = np.concatenate([acts_by_label[l2][ck][lname] for ck in crowd_keys], axis=0)
                crowd_cka[lname] = linear_cka(X1, X2)
        s1_to_s2_cka[l2] = {"isolated": iso_cka, "crowded": crowd_cka}

    # 2. Isolated vs Crowded Invariance (CKA + Paired Cosine) + Target Separability (LOO 1-NN centroid) per layer
    invariance_by_model = {}
    separability_by_model = {}
    iso_labels = paired["isolated"][1]
    for lbl, cond_acts in acts_by_label.items():
        inv = {}
        sep = {}
        for lname in CKA_LAYERS:
            if lname not in cond_acts["isolated"]:
                continue
            X_iso = cond_acts["isolated"][lname]
            sep[lname] = {"isolated": nearest_centroid_loo_acc(X_iso, iso_labels)}
            inv[lname] = {}
            for sp in ("64", "96", "128"):
                ck_list = [f"H{sp}", f"V{sp}"]
                ck_list = [ck for ck in ck_list if ck in cond_acts]
                if not ck_list:
                    continue
                ckas = [linear_cka(X_iso, cond_acts[ck][lname]) for ck in ck_list]
                coss = [mean_paired_cosine(X_iso, cond_acts[ck][lname]) for ck in ck_list]
                seps = [nearest_centroid_loo_acc(cond_acts[ck][lname], paired[ck][1]) for ck in ck_list]
                inv[lname][f"sp{sp}_cka"] = float(np.mean(ckas))
                inv[lname][f"sp{sp}_cos"] = float(np.mean(coss))
                sep[lname][f"sp{sp}"] = float(np.mean(seps))
        invariance_by_model[lbl] = inv
        separability_by_model[lbl] = sep

    # 3. Cross-Architecture 9x9 CKA Matrix (Extended VOneNet vs CORnet-Z on matched conditions)
    cross_arch_cka = {}
    ext_labels = sorted([l for l in acts_by_label if l.startswith("extended_vonenet|")])
    cor_labels = sorted([l for l in acts_by_label if l.startswith("cornet_z|")])
    for el in ext_labels:
        suffix = el.split("|", 1)[1]
        cl = f"cornet_z|{suffix}"
        if cl not in acts_by_label:
            continue
        layers_present = [ln for ln in CKA_LAYERS if ln in acts_by_label[el]["isolated"] and ln in acts_by_label[cl]["isolated"]]
        mat_iso = np.zeros((len(layers_present), len(layers_present)), dtype=np.float64)
        for i, li in enumerate(layers_present):
            for j, lj in enumerate(layers_present):
                mat_iso[i, j] = linear_cka(acts_by_label[el]["isolated"][li],
                                           acts_by_label[cl]["isolated"][lj])
        cross_arch_cka[suffix] = {
            "layers": layers_present,
            "diagonal": {layers_present[i]: float(mat_iso[i, i]) for i in range(len(layers_present))},
            "matrix": mat_iso.tolist(),
        }

    # --- Figures ---
    if HAS_MPL and s1_to_s2_cka:
        # Figure 6: Step 1 -> Step 2 CKA by layer
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
        for ax, cond_name, title in [(axes[0], "isolated", "Step 1 → Step 2 CKA (Isolated Probes)"),
                                     (axes[1], "crowded", "Step 1 → Step 2 CKA (Crowded Probes)")]:
            for lbl in sorted(s1_to_s2_cka.keys()):
                d = s1_to_s2_cka[lbl][cond_name]
                if not d:
                    continue
                ys = [d[ln] for ln in CKA_LAYERS if ln in d]
                xs = [ln for ln in CKA_LAYERS if ln in d]
                ls = "--" if "v4_only" in lbl else "-"
                ax.plot(xs, ys, marker="o", linestyle=ls, linewidth=1.8, label=lbl)
            ax.set_title(title)
            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("Linear CKA (1.0 = Unchanged)")
            ax.tick_params(axis="x", rotation=30)
            ax.grid(True, linestyle="--", alpha=0.35)
        axes[1].legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig6_step1_to_step2_cka.png", dpi=300)
        plt.close(fig)

    if HAS_MPL and invariance_by_model:
        # Figure 7: Isolated-vs-Crowded (96px) CKA & Target Separability by Layer
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        for lbl in sorted(invariance_by_model.keys()):
            inv = invariance_by_model[lbl]
            sep = separability_by_model[lbl]
            xs = [ln for ln in CKA_LAYERS if ln in inv and "sp96_cka" in inv[ln]]
            if not xs:
                continue
            ys_inv = [inv[ln]["sp96_cka"] for ln in xs]
            ys_sep = [sep[ln].get("sp96", 0.0) * 100 for ln in xs]
            ls = ":" if "|step1|" in lbl else ("--" if "v4_only" in lbl else "-")
            axes[0].plot(xs, ys_inv, marker="o", linestyle=ls, linewidth=1.6, label=lbl)
            axes[1].plot(xs, ys_sep, marker="s", linestyle=ls, linewidth=1.6, label=lbl)
        axes[0].set_title("Crowding Invariance: Isolated vs 96px Crowded CKA")
        axes[0].set_ylabel("Linear CKA (Isolated ↔ Crowded 96px)")
        axes[0].tick_params(axis="x", rotation=30)
        axes[0].grid(True, linestyle="--", alpha=0.35)

        axes[1].set_title("Target Linear Separability (96px Crowded, LOO Centroid Acc)")
        axes[1].set_ylabel("Target Readout Accuracy (%)")
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].grid(True, linestyle="--", alpha=0.35)
        axes[1].legend(fontsize=6.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig7_crowding_invariance_by_layer.png", dpi=300)
        plt.close(fig)

    if HAS_MPL and cross_arch_cka:
        # Figure 8: Cross-Architecture 9x9 CKA Heatmaps (up to 4 matched conditions)
        pick = [k for k in sorted(cross_arch_cka.keys()) if "mat80" in k or "std" in k][:4]
        if not pick:
            pick = sorted(cross_arch_cka.keys())[:4]
        ncols = len(pick)
        fig, axes = plt.subplots(1, ncols, figsize=(4.3 * ncols, 4.2))
        if ncols == 1:
            axes = [axes]
        for ax, cond_k in zip(axes, pick):
            entry = cross_arch_cka[cond_k]
            mat = np.array(entry["matrix"])
            layers = entry["layers"]
            im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(len(layers))); ax.set_xticklabels(layers, rotation=45, ha="right", fontsize=7.5)
            ax.set_yticks(range(len(layers))); ax.set_yticklabels(layers, fontsize=7.5)
            ax.set_xlabel("CORnet-Z Layer")
            ax.set_ylabel("Extended VOneNet Layer")
            ax.set_title(f"Cross-Arch CKA\n{cond_k}", fontsize=8.5)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig8_cross_arch_cka_matrix.png", dpi=300)
        plt.close(fig)

    return {
        "n_paired_targets": n_probe,
        "probe_conditions": list(paired.keys()),
        "step1_to_step2_cka": s1_to_s2_cka,
        "crowding_invariance": invariance_by_model,
        "target_separability": separability_by_model,
        "cross_architecture_cka": cross_arch_cka,
    }


# ---------------------------------------------------------------------------
# Markdown Report Writer
# ---------------------------------------------------------------------------

def write_report(out_path: Path, results: dict):
    lines = ["# 🔬 Mechanistic & Layer-Wise Representational Analysis Report\n"]

    # 1. Frozen Audit
    if results.get("frozen_audit"):
        lines.append("## 1. Frozen Parameter & BatchNorm Audit (Step 1 → Step 2)\n")
        lines.append("| Run | Audit | Max Frozen Param Diff | Max Frozen BN Stat Diff | BN Batches Diff | Trainable BNs Updated |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for lbl, a in sorted(results["frozen_audit"].items()):
            st = "✅ PASS" if a["passed"] else f"❌ FAIL ({a['num_violations']})"
            lines.append(
                f"| **{lbl}** | {st} | {a['frozen_param_max_abs_diff']:.2e} | "
                f"{a['frozen_bn_stat_max_abs_diff']:.2e} | {a['frozen_bn_batches_tracked_diff']} | "
                f"{a['trainable_bn_updated_count']} |"
            )
        lines.append("")

    # 2. Relative Weight Change
    if results.get("weight_change"):
        lines.append("## 2. Relative Weight Change `||W_S2 - W_S1|| / ||W_S1||` (%)\n")
        lines.append("| Run | V1 (%) | V2 (%) | V4 (%) | Adapter (%) | ResNet L4 (%) | FC (%) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for lbl, w in sorted(results["weight_change"].items()):
            m = w["modules"]
            def _g(k): return f"{m[k]['rel_l2_change']*100:.2f}%" if k in m else "-"
            lines.append(f"| **{lbl}** | {_g('v1')} | {_g('v2')} | {_g('v4')} | {_g('adapter')} | {_g('resnet.layer4')} | {_g('resnet.fc')} |")
        lines.append("")

    # 3. V1 Spectral & Orientation Analysis
    if results.get("v1_sf_ori"):
        lines.append("## 3. V1 Filter Spatial Frequency, Orientation Selectivity & Color Tuning\n")
        lines.append("| Model / Stage | Kernel | Mean SF (cyc/px) | Low-SF (<0.15) | High-SF (>=0.25) | Mean OSI | Color Ratio |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for lbl, s in sorted(results["v1_sf_ori"].items()):
            lines.append(
                f"| **{lbl}** | {s['kernel_size']}×{s['kernel_size']} | "
                f"{s['mean_sf_cyc_per_px']:.4f} | {s['low_sf_energy_frac']*100:.1f}% | "
                f"{s['high_sf_energy_frac']*100:.1f}% | {s['mean_osi']:.3f} | {s['mean_color_ratio']*100:.1f}% |"
            )
        lines.append("")

    # 4. Flanker Substitution
    if results.get("flanker_substitution"):
        lines.append("## 4. Flanker Substitution Error Analysis (Given Misclassification)\n")
        lines.append("| Run | 64px CondSub | 96px CondSub | 128px CondSub | Overall CondSub | Chance | Lift (×Chance) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for tag, d in sorted(results["flanker_substitution"].items()):
            ov = d["overall"]
            bs = d["by_spacing"]
            def _s(sp): return f"{bs[sp]['cond_sub_rate']*100:.2f}%" if sp in bs else "-"
            disp = f"{'mat80' if 'mat80' in tag else 'mat120'}::{tag.split('::')[-1]}"
            lines.append(
                f"| **{disp}** | {_s('64')} | {_s('96')} | {_s('128')} | "
                f"**{ov['cond_sub_rate']*100:.2f}%** | {ov['chance_sub_rate']*100:.2f}% | **{ov['sub_lift_over_chance']:.2f}×** |"
            )
        lines.append("")

    # 5. Layer-wise CKA
    lcka = results.get("layer_cka", {})
    if lcka.get("step1_to_step2_cka"):
        lines.append("## 5A. Step 1 → Step 2 Layer-Wise Linear CKA (Crowded Probes)\n")
        lines.append("| Run | " + " | ".join(CKA_LAYERS) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(CKA_LAYERS)) + " |")
        for lbl, entry in sorted(lcka["step1_to_step2_cka"].items()):
            d = entry.get("crowded") or entry.get("isolated") or {}
            vals = [f"{d[ln]:.3f}" if ln in d else "-" for ln in CKA_LAYERS]
            lines.append(f"| **{lbl}** | " + " | ".join(vals) + " |")
        lines.append("")

    if lcka.get("crowding_invariance"):
        lines.append("## 5B. Crowding Invariance by Layer — Isolated ↔ 96px Crowded Linear CKA\n")
        lines.append("| Model | " + " | ".join(CKA_LAYERS) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(CKA_LAYERS)) + " |")
        for lbl, inv in sorted(lcka["crowding_invariance"].items()):
            vals = [f"{inv[ln]['sp96_cka']:.3f}" if (ln in inv and "sp96_cka" in inv[ln]) else "-" for ln in CKA_LAYERS]
            lines.append(f"| **{lbl}** | " + " | ".join(vals) + " |")
        lines.append("")

    if lcka.get("target_separability"):
        lines.append("## 5C. Target Linear Separability by Layer (96px Crowded LOO Centroid Acc)\n")
        lines.append("| Model | " + " | ".join(CKA_LAYERS) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(CKA_LAYERS)) + " |")
        for lbl, sep in sorted(lcka["target_separability"].items()):
            vals = [f"{sep[ln]['sp96']*100:.1f}%" if (ln in sep and "sp96" in sep[ln]) else "-" for ln in CKA_LAYERS]
            lines.append(f"| **{lbl}** | " + " | ".join(vals) + " |")
        lines.append("")

    if lcka.get("cross_architecture_cka"):
        lines.append("## 5D. Cross-Architecture Diagonal CKA (Extended VOneNet ↔ CORnet-Z, Isolated)\n")
        lines.append("| Condition | " + " | ".join(CKA_LAYERS) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(CKA_LAYERS)) + " |")
        for cond, entry in sorted(lcka["cross_architecture_cka"].items()):
            diag = entry["diagonal"]
            vals = [f"{diag[ln]:.3f}" if ln in diag else "-" for ln in CKA_LAYERS]
            lines.append(f"| **{cond}** | " + " | ".join(vals) + " |")
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description="Mechanistic & Layer-Wise Representational Analysis Suite")
    p.add_argument("--exp_roots", nargs="+", required=True,
                   help="Experiment roots (e.g. .../final_step1_aug_mat80 .../final_step1_aug)")
    p.add_argument("--pred_dirs", nargs="*", default=[],
                   help="Directories containing predictions_*.json from evaluate_crowding_suite.py")
    p.add_argument("--crowding_dir", default="/content/advanced_crowding_stimuli_final",
                   help="Root directory of advanced_crowding_stimuli_final (with manifest.csv)")
    p.add_argument("--out_dir", required=True, help="Output directory for JSON, Markdown report, and figures")
    p.add_argument("--model_filter", default="*seed0*", help="Glob pattern for run folder names")
    p.add_argument("--ckpt_name", default="last.pt", help="Checkpoint filename (default: last.pt)")
    p.add_argument("--analyses", nargs="+",
                   default=["all"],
                   choices=["all", "weight_change", "frozen_audit", "v1_filters", "v1_sf_ori",
                            "flanker_substitution", "layer_cka"])
    p.add_argument("--max_probe_targets", type=int, default=250,
                   help="Max target-paired stimuli per condition for CKA (default: 250 = all test targets)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    active = set(args.analyses)
    if "all" in active:
        active = {"weight_change", "frozen_audit", "v1_filters", "v1_sf_ori",
                  "flanker_substitution", "layer_cka"}

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = device_from_arg(args.device)

    runs = discover_all_runs(args.exp_roots, model_filter=args.model_filter, ckpt_name=args.ckpt_name)
    pairs = pair_step2_to_step1(runs)
    print(f"🔎 Discovered {len(runs)} checkpoints ({len(pairs)} Step 1 → Step 2 pairs) across {args.exp_roots}")
    for r in runs:
        print(f"  • [{r['stage']}] {r['short_label']:<42} <- {r['run_name']}")

    results = {}

    if "weight_change" in active or "frozen_audit" in active:
        print("\n=== [A1] Running Weight Change & Frozen Parameter/BN Audit ===")
        w_res, a_res = run_weight_change_and_frozen_audit(pairs, fig_dir)
        if "weight_change" in active:
            results["weight_change"] = w_res
        if "frozen_audit" in active:
            results["frozen_audit"] = a_res

    if "v1_filters" in active or "v1_sf_ori" in active:
        print("\n=== [A1] Running V1 Filter Visualization + 2D FFT SF/Orientation/Color Analysis ===")
        results["v1_sf_ori"] = run_v1_filter_and_spectral_analysis(runs, pairs, fig_dir)

    if "flanker_substitution" in active:
        print("\n=== [A2] Running Flanker Substitution Error Analysis ===")
        pdirs = list(args.pred_dirs) if args.pred_dirs else list(args.exp_roots)
        results["flanker_substitution"] = run_flanker_substitution_analysis(pdirs, args.crowding_dir, fig_dir)

    if "layer_cka" in active:
        print("\n=== [CKA] Running Layer-Wise Representational Analysis & Linear CKA ===")
        results["layer_cka"] = run_layer_cka_analysis(
            runs, pairs, args.crowding_dir, device, fig_dir,
            max_targets=args.max_probe_targets,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    json_path = out_dir / "mechanistic_analysis.json"
    md_path = out_dir / "MECHANISTIC_ANALYSIS_REPORT.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    write_report(md_path, results)

    print(f"\n✅ Saved JSON   : {json_path}")
    print(f"✅ Saved Report : {md_path}")
    print(f"✅ Saved Figures: {fig_dir}\n")
    print(md_path.read_text(encoding="utf-8"))
    return results


if __name__ == "__main__":
    main()

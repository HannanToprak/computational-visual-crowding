"""
evaluate_crowding_suite.py
==========================
Comprehensive Psychophysical Crowding & Cross-Orientation Evaluation Suite.

Evaluates trained models on the controlled, symmetric psychophysical crowding benchmark:
- Reads directly from manifest.csv in the crowding stimuli dataset.
- Supports all 3 architectures: BaselineResNet18, VOneResNet18 (Biomimetic), PureVOneResNet18.
- Analyzes:
  1. Cardinal Anisotropy & Cross-Orientation Transfer (Vertical-Trained on Vertical vs Horizontal).
  2. Semantic / Feature Similarity Effect (Similar vs Dissimilar vs Random).
  3. Bouma's Law Spacing Curves (64px vs 96px vs 128px vs Isolated).
  4. Crowding Cost (Isolated - Crowded drop).
  5. Feature Relief / Pop-Out Effect (Grayscale Flankers vs Color Flankers).

Usage:
    python code_tinyimagenet/evaluate_crowding_suite.py \
        --runs_dir /content/drive/MyDrive/runs_finetuned_crowding \
        --crowding_dir /content/advanced_crowding_stimuli_final \
        --out_dir /content/drive/MyDrive/runs_finetuned_crowding/evaluation_summary \
        --model_filter "*seed0*"
"""

import os
import csv
import json
import glob
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

import re
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models_tinyimagenet import (
    BaselineResNet18,
    CORnetSResNet18,
    ExtendedVOneResNet18,
    VOneNetResNet18,
    VOneResNet18,
    PureVOneResNet18,
    build_model,
    normalize_model_name,
)
from utils_tinyimagenet import device_from_arg


# -----------------------------------------------------------------------------
# 1. MANIFEST-DRIVEN FAST DATASET
# -----------------------------------------------------------------------------

class ManifestCrowdingDataset(Dataset):
    """Loads images indexed directly from manifest.csv for exact psychophysical analysis."""
    def __init__(self, manifest_rows, crowding_root, class_to_idx, transform=None):
        self.samples = []
        self.crowding_root = Path(crowding_root)
        self.transform = transform
        
        for row in manifest_rows:
            rel_path = row["relative_path"]
            img_path = Path(rel_path) if Path(rel_path).is_absolute() else (self.crowding_root / rel_path)
            if not img_path.exists():
                alt_path = self.crowding_root / Path(rel_path).name
                if alt_path.exists():
                    img_path = alt_path
            target_cls = row["target_class"]
            if target_cls not in class_to_idx:
                continue
            label = class_to_idx[target_cls]
            self.samples.append((img_path, label, row))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, meta = self.samples[idx]
        with open(img_path, "rb") as f:
            img = Image.open(f).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, idx


FastManifestDataset = ManifestCrowdingDataset


# -----------------------------------------------------------------------------
# 2. MODEL FACTORY & INFERENCE
# -----------------------------------------------------------------------------

def instantiate_model(model_name, num_classes=50, dropout=0.3):
    canon = normalize_model_name(model_name)
    return build_model(canon, num_classes=num_classes, dropout=dropout, pretrained=False)


@torch.no_grad()
def evaluate_model_on_manifest(model, loader, device):
    """Runs batch inference and returns per-sample prediction details including class, probabilities, top-5, and entropy."""
    model.eval()
    results = {}
    for imgs, labels, idxs in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=-1)
        confs, preds = torch.max(probs, dim=-1)

        # True-class probability, top-5 predictions, and Shannon entropy
        true_probs = probs.gather(1, labels.view(-1, 1)).squeeze(1)
        k = min(5, probs.shape[-1])
        top5_p, top5_i = torch.topk(probs, k=k, dim=-1)
        entropies = -(probs * torch.clamp(probs, min=1e-12).log()).sum(dim=-1)

        corrects = (preds == labels).cpu().numpy().tolist()
        preds_list = preds.cpu().numpy().tolist()
        confs_list = confs.cpu().numpy().tolist()
        true_probs_list = true_probs.cpu().numpy().tolist()
        entropies_list = entropies.cpu().numpy().tolist()
        top5_p_list = top5_p.cpu().numpy().tolist()
        top5_i_list = top5_i.cpu().numpy().tolist()
        labels_list = labels.cpu().numpy().tolist()
        idxs_list = idxs.numpy().tolist()
        for idx, corr, pred, conf, true_lbl, t_prob, ent, t5_i, t5_p in zip(
            idxs_list, corrects, preds_list, confs_list, labels_list,
            true_probs_list, entropies_list, top5_i_list, top5_p_list
        ):
            results[idx] = {
                "correct": bool(corr),
                "predicted_label": int(pred),
                "true_label": int(true_lbl),
                "confidence": float(conf),
                "true_class_prob": float(t_prob),
                "entropy": float(ent),
                "top5_labels": [int(x) for x in t5_i],
                "top5_probs": [float(x) for x in t5_p],
            }
    return results


# -----------------------------------------------------------------------------
# 3. STATISTICAL ANALYSIS AGGREGATOR
# -----------------------------------------------------------------------------

def analyze_model_results(dataset_samples, results_dict):
    """
    Computes all fine-grained psychophysical crowding metrics.
    """
    # 1. Per-condition accuracy
    cond_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    # 2. Per-condition x Spacing accuracy
    cond_sp_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    # 3. Orientation stats overall
    ori_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    # 4. Orientation x Spacing breakdown (Horizontal vs Vertical at 64, 96, 128 px)
    ori_sp_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    # 5. Similarity stats (Similar vs Dissimilar vs Random)
    sim_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    # 6. Spacing stats overall
    sp_stats = defaultdict(lambda: {"correct": 0, "total": 0})

    for idx, (img_path, label, meta) in enumerate(dataset_samples):
        res = results_dict.get(idx, 0)
        corr = int(res["correct"]) if isinstance(res, dict) else int(res)
        c_name = meta["condition"]
        sp = int(meta["spacing_px"])
        sim_mode = meta.get("similarity_mode", "none")
        flanker_mode = meta.get("flanker_mode", "none")

        # Condition
        cond_stats[c_name]["correct"] += corr
        cond_stats[c_name]["total"] += 1

        # Condition x Spacing
        cond_sp_stats[(c_name, sp)]["correct"] += corr
        cond_sp_stats[(c_name, sp)]["total"] += 1

        # Spacing overall
        sp_stats[sp]["correct"] += corr
        sp_stats[sp]["total"] += 1

        # Orientation & Spacing breakdown (for crowded foveal ecc0 conditions)
        if "vertical" in flanker_mode:
            ori_stats["vertical"]["correct"] += corr
            ori_stats["vertical"]["total"] += 1
            ori_sp_stats[("vertical", sp)]["correct"] += corr
            ori_sp_stats[("vertical", sp)]["total"] += 1
            if sim_mode in ["similar", "dissimilar", "random"]:
                sim_stats[f"vertical_{sim_mode}"]["correct"] += corr
                sim_stats[f"vertical_{sim_mode}"]["total"] += 1
        elif "horizontal" in flanker_mode:
            ori_stats["horizontal"]["correct"] += corr
            ori_stats["horizontal"]["total"] += 1
            ori_sp_stats[("horizontal", sp)]["correct"] += corr
            ori_sp_stats[("horizontal", sp)]["total"] += 1
            if sim_mode in ["similar", "dissimilar", "random"]:
                sim_stats[f"horizontal_{sim_mode}"]["correct"] += corr
                sim_stats[f"horizontal_{sim_mode}"]["total"] += 1

        if sim_mode in ["similar", "dissimilar", "random"]:
            sim_stats[sim_mode]["correct"] += corr
            sim_stats[sim_mode]["total"] += 1

    def calc_acc(stat_dict):
        return {k: (v["correct"] / v["total"] if v["total"] > 0 else 0.0) for k, v in stat_dict.items()}

    acc_by_cond = calc_acc(cond_stats)
    acc_by_cond_sp = {f"{k[0]}_sp{k[1]}": (v["correct"] / v["total"] if v["total"] > 0 else 0.0) for k, v in cond_sp_stats.items()}
    acc_by_ori = calc_acc(ori_stats)
    acc_by_ori_sp = {f"{k[0]}_sp{k[1]}": (v["correct"] / v["total"] if v["total"] > 0 else 0.0) for k, v in ori_sp_stats.items()}
    acc_by_sim = calc_acc(sim_stats)
    acc_by_sp = calc_acc(sp_stats)

    # Isolated Baseline (0px)
    iso_acc = acc_by_cond.get("ecc0_isolated", 0.0)

    # Discrete Spacing Accuracies per Orientation
    horiz_64 = acc_by_ori_sp.get("horizontal_sp64", 0.0)
    horiz_96 = acc_by_ori_sp.get("horizontal_sp96", 0.0)
    horiz_128 = acc_by_ori_sp.get("horizontal_sp128", 0.0)

    vert_64 = acc_by_ori_sp.get("vertical_sp64", 0.0)
    vert_96 = acc_by_ori_sp.get("vertical_sp96", 0.0)
    vert_128 = acc_by_ori_sp.get("vertical_sp128", 0.0)

    # Spacing Recovery (Bouma recovery from 64px to 128px)
    rec_h = horiz_128 - horiz_64
    rec_v = vert_128 - vert_64

    # Crowding Costs per Spacing (Drop from Isolated)
    cost_h_64 = iso_acc - horiz_64
    cost_h_96 = iso_acc - horiz_96
    cost_h_128 = iso_acc - horiz_128

    cost_v_64 = iso_acc - vert_64
    cost_v_96 = iso_acc - vert_96
    cost_v_128 = iso_acc - vert_128

    # Per-Spacing Anisotropy Index (CAI)
    def calc_cai(v, h):
        return (v - h) / (v + h) if (v + h) > 0 else 0.0

    cai_64 = calc_cai(vert_64, horiz_64)
    cai_96 = calc_cai(vert_96, horiz_96)
    cai_128 = calc_cai(vert_128, horiz_128)

    # Vertical & Horizontal Overall Means (kept as reference)
    vert_keys = [k for k in acc_by_cond if "ecc0_vertical" in k]
    vert_crowd_mean = np.mean([acc_by_cond[k] for k in vert_keys]) if vert_keys else 0.0

    horiz_keys = [k for k in acc_by_cond if "ecc0_horizontal" in k]
    horiz_crowd_mean = np.mean([acc_by_cond[k] for k in horiz_keys]) if horiz_keys else 0.0

    anisotropy_index = calc_cai(vert_crowd_mean, horiz_crowd_mean)

    # Similarity Cost (Dissimilar - Similar); fall back to by_condition if similarity_mode column used non-standard labels
    sim_acc = acc_by_sim.get("similar", 0.0)
    dissim_acc = acc_by_sim.get("dissimilar", 0.0)
    if dissim_acc == 0.0:
        sim_cond_vals = [v for k, v in acc_by_cond.items() if "ecc0" in k and "_similar" in k and "dissimilar" not in k]
        dis_cond_vals = [v for k, v in acc_by_cond.items() if "ecc0" in k and "dissimilar" in k]
        if sim_cond_vals and dis_cond_vals:
            sim_acc = float(np.mean(sim_cond_vals))
            dissim_acc = float(np.mean(dis_cond_vals))
    sim_interference = dissim_acc - sim_acc

    # Pop-out Effect: Popout Grayscale Acc - Standard Random Acc per orientation
    popout_acc = acc_by_cond.get("popout_grayscale_flanker", 0.0)
    rand_horiz_acc = acc_by_cond.get("ecc0_horizontal_random", 0.0)
    popout_gain = popout_acc - rand_horiz_acc

    popout_v_acc = acc_by_cond.get("popout_grayscale_vertical", 0.0)
    rand_vert_acc = acc_by_cond.get("ecc0_vertical_random", 0.0)
    popout_v_gain = popout_v_acc - rand_vert_acc

    popout_cross_acc = acc_by_cond.get("popout_grayscale_cross4", 0.0)
    rand_cross_acc = acc_by_cond.get("ecc0_cross4_random", 0.0)
    popout_cross_gain = popout_cross_acc - rand_cross_acc

    # Crowding Cost (Drop from Isolated to tight 64px crowding)
    crowd_64_keys = [k for k in acc_by_cond_sp if "sp64" in k and "isolated" not in k]
    mean_64_acc = np.mean([acc_by_cond_sp[k] for k in crowd_64_keys]) if crowd_64_keys else 0.0
    crowding_cost = iso_acc - mean_64_acc

    def get_cond_val(keys, default=0.0):
        for k in keys:
            if k in acc_by_cond:
                return acc_by_cond[k]
        for cond_name, val in acc_by_cond.items():
            for k in keys:
                if k in cond_name:
                    return val
        return default

    # --- ADVANCED PSYCHOPHYSICAL DIMENSIONS ---
    # 1. Foveal & Peripheral Isolated Accuracies (Visual Acuity under Gaussian Blur)
    iso_fovea = get_cond_val(["ecc0_isolated"], iso_acc)
    iso_periph_blur = get_cond_val(["ecc1.6_sigma5_isolated", "ecc1.6_isolated", "sigma5_isolated"], 0.0)
    blur_cost = iso_fovea - iso_periph_blur

    # 2. 4-Flanker Surround (Cross-4) vs 2-Flanker Crowding
    cross4_mean = get_cond_val(["ecc0_cross4_random", "cross4_random"], 0.0)
    cross4_64 = acc_by_cond_sp.get(("ecc0_cross4_random", 64), cross4_mean)
    surround_cost_64 = horiz_64 - cross4_64  # Extra drop when 4 flankers surround instead of 2

    # 3. Flanker Position Asymmetry: Inner vs Outer Flankers (Inward-Outward Asymmetry)
    inner_mean = get_cond_val(["ecc1.6_sigma5_inner_only", "ecc1.6_inner_only", "inner_only", "inner"], 0.0)
    outer_mean = get_cond_val(["ecc1.6_sigma5_outer_only", "ecc1.6_outer_only", "outer_only", "outer"], 0.0)
    inward_outward_diff = inner_mean - outer_mean

    # 4. Eccentricity Comparison (Fovea 0.0° vs Periphery 1.6° at 64px)
    periph_horiz_64 = get_cond_val(["ecc1.6_sigma5_horizontal_random", "ecc1.6_horizontal_random", "periph_horiz"], 0.0)
    periph_vert_64 = get_cond_val(["ecc1.6_sigma5_vertical_random", "ecc1.6_vertical_random", "periph_vert"], 0.0)
    periph_cross4_64 = get_cond_val(["ecc1.6_sigma5_cross4_random", "ecc1.6_cross4_random", "periph_cross4"], 0.0)

    return {
        "isolated_acc": iso_acc,
        "iso_fovea": iso_fovea,
        "iso_periph_blur": iso_periph_blur,
        "blur_cost": blur_cost,
        "horiz_64": horiz_64,
        "horiz_96": horiz_96,
        "horiz_128": horiz_128,
        "vert_64": vert_64,
        "vert_96": vert_96,
        "vert_128": vert_128,
        "cross4_64": cross4_64,
        "cross4_mean": cross4_mean,
        "surround_cost_64": surround_cost_64,
        "inner_mean": inner_mean,
        "outer_mean": outer_mean,
        "inward_outward_diff": inward_outward_diff,
        "periph_horiz_64": periph_horiz_64,
        "periph_vert_64": periph_vert_64,
        "periph_cross4_64": periph_cross4_64,
        "rec_h": rec_h,
        "rec_v": rec_v,
        "cost_h_64": cost_h_64,
        "cost_h_96": cost_h_96,
        "cost_h_128": cost_h_128,
        "cost_v_64": cost_v_64,
        "cost_v_96": cost_v_96,
        "cost_v_128": cost_v_128,
        "cai_64": cai_64,
        "cai_96": cai_96,
        "cai_128": cai_128,
        "vertical_crowd_mean": vert_crowd_mean,
        "horizontal_crowd_mean": horiz_crowd_mean,
        "anisotropy_index": anisotropy_index,
        "similar_acc": sim_acc,
        "dissimilar_acc": dissim_acc,
        "similarity_interference": sim_interference,
        "popout_gain": popout_gain,
        "popout_v_gain": popout_v_gain,
        "popout_cross_gain": popout_cross_gain,
        "crowding_cost_64px": crowding_cost,
        "mean_confidence": float(np.mean([res["confidence"] for res in results_dict.values() if isinstance(res, dict) and "confidence" in res])) if any(isinstance(res, dict) for res in results_dict.values()) else 0.0,
        "mean_correct_confidence": float(np.mean([res["confidence"] for res in results_dict.values() if isinstance(res, dict) and res.get("correct")])) if any(isinstance(res, dict) and res.get("correct") for res in results_dict.values()) else 0.0,
        "mean_misclassified_confidence": float(np.mean([res["confidence"] for res in results_dict.values() if isinstance(res, dict) and not res.get("correct")])) if any(isinstance(res, dict) and not res.get("correct") for res in results_dict.values()) else 0.0,
        "by_condition": acc_by_cond,
        "by_condition_spacing": acc_by_cond_sp,
        "by_orientation": acc_by_ori,
        "by_orientation_spacing": acc_by_ori_sp,
        "by_similarity": acc_by_sim,
        "by_spacing": acc_by_sp,
    }


def discover_or_synthesize_manifest(crowd_dir):
    """
    Locates the stimulus dataset across candidate paths, loads manifest.csv if present,
    or dynamically synthesizes the manifest by scanning folder structures.
    """
    crowd_path = Path(crowd_dir)
    
    # 1. Search candidate directories if provided path doesn't exist
    if not crowd_path.exists():
        candidates = [
            Path("/content/advanced_crowding_stimuli_final"),
            Path("/content/advanced_crowding_stimuli"),
            Path("/content/crowding_test_stimuli"),
            Path("/content/canvas_stimuli_test_320"),
            Path("/content/drive/MyDrive/advanced_crowding_stimuli_final"),
            Path("/content/drive/MyDrive/advanced_crowding_stimuli"),
            Path("/content/drive/MyDrive/crowding_test_stimuli"),
            Path("/content/drive/MyDrive/canvas_stimuli_test_320"),
        ]
        found = False
        for c in candidates:
            if c.exists():
                print(f"ℹ️ Original stimulus path '{crowd_dir}' not found.")
                print(f"   ✓ Auto-detected existing stimulus dataset at: {c}")
                crowd_path = c
                found = True
                break
        
        if not found:
            # Check for unextracted zip archives
            zip_candidates = [
                Path("/content/advanced_crowding_stimuli_final.zip"),
                Path("/content/advanced_crowding_stimuli.zip"),
                Path("/content/crowding_test_stimuli.zip"),
                Path("/content/drive/MyDrive/advanced_crowding_stimuli_final.zip"),
                Path("/content/drive/MyDrive/advanced_crowding_stimuli.zip"),
                Path("/content/drive/MyDrive/crowding_test_stimuli.zip"),
            ]
            zip_hint = ""
            for z in zip_candidates:
                if z.exists():
                    zip_hint = (
                        f"\n📦 Found unextracted zip file at: {z}\n"
                        f"   Please extract it in Colab using:\n"
                        f"   !unzip -q {z} -d /content/advanced_crowding_stimuli_final\n"
                    )
                    break
            
            raise FileNotFoundError(
                f"Stimulus directory not found at '{crowd_dir}'!\n{zip_hint}"
                f"Please ensure the crowding dataset is unzipped or provide --crowding_dir <path>."
            )

    # 2. Handle nested single-subfolder case (e.g. dir/dir)
    if (crowd_path / crowd_path.name).exists() and (crowd_path / crowd_path.name).is_dir():
        crowd_path = crowd_path / crowd_path.name

    # 3. Check for existing manifest.csv
    manifest_matches = list(crowd_path.glob("**/manifest.csv"))
    if manifest_matches:
        manifest_path = manifest_matches[0]
        actual_root = manifest_path.parent
        with open(manifest_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"✓ Found manifest.csv with {len(rows)} samples at {manifest_path}")
        return actual_root, rows

    # 4. If no manifest.csv found, auto-synthesize from folder structure!
    print(f"\nℹ️ manifest.csv not found inside {crowd_path}.")
    print(f"🔍 Auto-scanning directory structure to construct test conditions dynamically...")
    rows = []
    
    subdirs = [d for d in crowd_path.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name != "__MACOSX"]
    
    for sdir in sorted(subdirs):
        cond_name = sdir.name
        for img_p in sdir.rglob("*.png"):
            if img_p.name.startswith("."):
                continue
            rel_p = str(img_p.relative_to(crowd_path))
            parts = img_p.relative_to(sdir).parts
            
            target_cls = parts[0] if len(parts) >= 2 else sdir.name
            
            # Infer spacing
            sp = 0
            if "spacing_64" in rel_p or "_sp64" in img_p.name or "sp64" in rel_p:
                sp = 64
            elif "spacing_96" in rel_p or "_sp96" in img_p.name or "sp96" in rel_p:
                sp = 96
            elif "spacing_128" in rel_p or "_sp128" in img_p.name or "sp128" in rel_p:
                sp = 128
            elif "isolated" in rel_p or "iso" in rel_p:
                sp = 0
                
            # Infer flanker orientation
            f_mode = "none"
            if "vertical" in cond_name.lower():
                f_mode = "vertical"
            elif "horizontal" in cond_name.lower():
                f_mode = "horizontal"
            elif "cross4" in cond_name.lower():
                f_mode = "cross4"
                
            # Infer similarity mode (check 'dissimilar' BEFORE 'similar'!)
            s_mode = "none"
            if "dissimilar" in cond_name.lower():
                s_mode = "dissimilar"
            elif "similar" in cond_name.lower():
                s_mode = "similar"
            elif "random" in cond_name.lower():
                s_mode = "random"
                
            popout = "popout" in cond_name.lower() or "grayscale" in cond_name.lower()
            ecc = 1.6 if "ecc1.6" in cond_name.lower() else 0.0

            rows.append({
                "condition": cond_name,
                "target_class": target_cls,
                "target_supercategory": "unknown",
                "target_img_id": img_p.stem,
                "flanker_class": "unknown",
                "flanker_supercategory": "unknown",
                "flanker_img_id": "unknown",
                "is_same_supercategory": s_mode == "similar",
                "eccentricity_deg": ecc,
                "eccentricity_px": int(round(ecc * 40.0)),
                "spacing_px": sp,
                "flanker_mode": f_mode,
                "similarity_mode": s_mode,
                "popout_mode": popout,
                "foveated_blur_sigma": 0.0,
                "relative_path": rel_p
            })

    if not rows:
        raise FileNotFoundError(
            f"No image stimuli (.png) found under {crowd_path}!\n"
            f"Please verify that the test stimuli are properly extracted."
        )

    print(f"✓ Successfully indexed {len(rows)} images across {len(subdirs)} conditions.")
    try:
        cache_manifest = crowd_path / "manifest.csv"
        with open(cache_manifest, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"✓ Cached manifest.csv to {cache_manifest} for instant future runs.")
    except Exception:
        pass

    return crowd_path, rows


# -----------------------------------------------------------------------------
# 4. MAIN PIPELINE
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate Crowding Models on Symmetric Psychophysical Stimuli")
    parser.add_argument("--runs_dir", "--runs_root", default="/content/drive/MyDrive/runs_finetuned_crowding", dest="runs_dir", help="Directory of runs")
    parser.add_argument("--crowding_dir", "--stimuli_root", default="/content/advanced_crowding_stimuli_final", dest="crowding_dir", help="Stimulus directory")
    parser.add_argument("--out_dir", "--output_dir", default="/content/drive/MyDrive/runs_finetuned_crowding/evaluation_summary", dest="out_dir", help="Output summary directory")
    parser.add_argument("--model_filter", default="*seed0*", help="Glob filter for run directories (e.g. '*seed0*')")
    parser.add_argument("--ckpt_name", default="best.pt", help="Checkpoint filename to load per run dir (e.g. 'last.pt' or 'best.pt'; default: best.pt)")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = device_from_arg(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("⚠️ CUDA requested but torch.cuda.is_available() is False. Gracefully falling back to CPU.")
        device = torch.device("cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  PSYCHOPHYSICAL CROWDING BENCHMARK EVALUATION SUITE")
    print("=" * 80)
    print(f"Device: {device}")
    if device.type == "cpu":
        print("⚠️ Running on CPU mode.")
    print(f"Runs Root: {args.runs_dir}")
    print(f"Stimuli Target: {args.crowding_dir}")
    print(f"Output Directory: {out_dir}")
    print(f"Model Filter: {args.model_filter}")

    crowd_dir, manifest_rows = discover_or_synthesize_manifest(args.crowding_dir)
    print(f"Stimuli Verified Root: {crowd_dir}")
    print(f"Total stimulus entries to evaluate: {len(manifest_rows)}")

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Find matching run directories
    run_pattern = os.path.join(args.runs_dir, args.model_filter)
    candidate_dirs = sorted(glob.glob(run_pattern))
    
    # Group runs by condition prefix (strip optional _YYYYMMDD_HHMMSS timestamp suffix) and keep latest completed
    runs_by_group = defaultdict(list)
    for d in candidate_dirs:
        if not os.path.isdir(d):
            continue
        ckpt_path = os.path.join(d, args.ckpt_name)
        if not os.path.exists(ckpt_path) and args.ckpt_name == "last.pt":
            for fallback in ("latest.pt", "best.pt"):
                fb_path = os.path.join(d, fallback)
                if os.path.exists(fb_path):
                    ckpt_path = fb_path
                    break
        if os.path.exists(ckpt_path):
            basename = os.path.basename(d)
            group_key = re.sub(r"_\d{8}_\d{6}$", "", basename)
            runs_by_group[group_key].append((d, ckpt_path))

    valid_runs = []
    for g_key, rlist in sorted(runs_by_group.items()):
        # rlist is sorted chronologically by folder name
        latest_run = rlist[-1]
        valid_runs.append(latest_run)

    print(f"\nFound {len(valid_runs)} canonical run checkpoints (picked latest completed per condition):")
    for rdir, _ in valid_runs:
        print(f"  • {os.path.basename(rdir)}")

    if not valid_runs:
        print("❌ No matching completed checkpoints found. Exiting.")
        return

    # Extract class_to_idx from first checkpoint (PyTorch 2.6 compatible)
    first_ckpt = torch.load(valid_runs[0][1], map_location="cpu", weights_only=False)
    class_to_idx = first_ckpt.get("class_to_idx", None)
    if class_to_idx is None:
        raise ValueError("Checkpoint does not contain 'class_to_idx' mapping!")
    print(f"\nExtracted class mapping ({len(class_to_idx)} classes).")

    # Build DataLoader once
    dataset = ManifestCrowdingDataset(manifest_rows, crowd_dir, class_to_idx, transform=eval_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    print(f"DataLoader prepared with {len(dataset)} valid samples.")

    all_eval_summaries = {}

    for rdir, ckpt_path in valid_runs:
        run_name = os.path.basename(rdir)
        print(f"\n--- Evaluating: {run_name} ---")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        # In train_crowding_tinyimagenet.py / train_two_step_crowding.py, weights are saved in 'state_dict'
        # while 'model' is the architecture name string
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt

        # Determine architecture name (ckpt metadata first, then folder name fallback)
        if "model" in ckpt and isinstance(ckpt["model"], str):
            arch_type = normalize_model_name(ckpt["model"])
        else:
            arch_type = normalize_model_name(run_name)

        dropout = ckpt.get("args", {}).get("dropout", 0.3) if isinstance(ckpt.get("args"), dict) else 0.3
        model = instantiate_model(arch_type, num_classes=len(class_to_idx), dropout=dropout)
        if hasattr(model, "set_developmental_stage"):
            model.set_developmental_stage("mature")
        model.load_state_dict(state_dict)
        model.to(device)

        # Run inference
        results_dict = evaluate_model_on_manifest(model, loader, device)
        summary = analyze_model_results(dataset.samples, results_dict)
        summary["run_name"] = run_name
        summary["architecture"] = arch_type
        all_eval_summaries[run_name] = summary

        print(f"  • Isolated Acc (0px) : {summary['isolated_acc']*100:6.2f}%")
        print(f"  • Mean Confidence    : All: {summary['mean_confidence']*100:5.2f}% | Correct: {summary['mean_correct_confidence']*100:5.2f}% | Error: {summary['mean_misclassified_confidence']*100:5.2f}%")
        print(f"  • Horizontal Spacing : 64px: {summary['horiz_64']*100:5.2f}% | 96px: {summary['horiz_96']*100:5.2f}% | 128px: {summary['horiz_128']*100:5.2f}% (Recovery: {summary['rec_h']*100:+5.2f}%)")
        print(f"  • Vertical Spacing   : 64px: {summary['vert_64']*100:5.2f}% | 96px: {summary['vert_96']*100:5.2f}% | 128px: {summary['vert_128']*100:5.2f}% (Recovery: {summary['rec_v']*100:+5.2f}%)")
        print(f"  • Horiz Crowding Cost: 64px: {summary['cost_h_64']*100:5.2f}% | 96px: {summary['cost_h_96']*100:5.2f}% | 128px: {summary['cost_h_128']*100:5.2f}%")
        print(f"  • Vert Crowding Cost : 64px: {summary['cost_v_64']*100:5.2f}% | 96px: {summary['cost_v_96']*100:5.2f}% | 128px: {summary['cost_v_128']*100:5.2f}%")
        print(f"  • Anisotropy (CAI)   : 64px: {summary['cai_64']:+.3f} | 96px: {summary['cai_96']:+.3f} | 128px: {summary['cai_128']:+.3f} (Overall: {summary['anisotropy_index']:+.3f})")
        print(f"  • Pop-out Gain (Horiz): {summary['popout_gain']*100:+6.2f}%")
        print(f"  • Pop-out Gain (Vert) : {summary['popout_v_gain']*100:+6.2f}%")
        print(f"  • Pop-out Gain (Cross): {summary['popout_cross_gain']*100:+6.2f}%")
        print(f"  • Similarity Cost    : {summary['similarity_interference']*100:+6.2f}% (Dissim - Sim)")

        # Export detailed sample predictions (including true-class prob, top-5 probs, entropy)
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        formatted_predictions = []
        for idx, (img_path, label, meta) in enumerate(dataset.samples):
            res = results_dict.get(idx, {})
            t5_lbls = res.get("top5_labels", [])
            t5_probs = res.get("top5_probs", [])
            entry = {
                "sample_idx": idx,
                "image_path": str(img_path),
                "condition": meta.get("condition", "unknown"),
                "spacing_px": meta.get("spacing_px", 0),
                "flanker_class": meta.get("flanker_class", ""),
                "true_class_idx": res.get("true_label", int(label)),
                "true_class_name": idx_to_class.get(res.get("true_label", int(label)), str(label)),
                "predicted_class_idx": res.get("predicted_label", -1),
                "predicted_class_name": idx_to_class.get(res.get("predicted_label", -1), "unknown"),
                "confidence": round(float(res.get("confidence", 0.0)), 4),
                "true_class_prob": round(float(res.get("true_class_prob", 0.0)), 4),
                "entropy": round(float(res.get("entropy", 0.0)), 4),
                "top5_classes": [idx_to_class.get(i, str(i)) for i in t5_lbls],
                "top5_probs": [round(float(p), 4) for p in t5_probs],
                "is_correct": bool(res.get("correct", False)),
            }
            formatted_predictions.append(entry)

        preds_file = out_dir / f"predictions_{run_name}.json"
        with open(preds_file, "w", encoding="utf-8") as f:
            json.dump(formatted_predictions, f, separators=(",", ":"))
        print(f"  • Predictions Saved  : {preds_file.name} ({len(formatted_predictions)} samples)")

    # Save full JSON results
    json_path = out_dir / "crowding_evaluation_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_eval_summaries, f, indent=2)

    # Generate Markdown Summary Table
    md_path = out_dir / "CROWDING_EVALUATION_REPORT.md"
    generate_markdown_report(all_eval_summaries, md_path)

    print("\n" + "=" * 80)
    print(f"🎉 Evaluation Complete!")
    print(f"📄 JSON results: {json_path}")
    print(f"📄 Markdown Report: {md_path}")
    print("=" * 80)


def generate_markdown_report(summaries, out_file):
    """Formats psychophysical crowding results into publication-ready tables with un-pooled spacings."""
    import re
    lines = []
    lines.append("# 🔬 Psychophysical Crowding & Cross-Orientation Evaluation Report\n")
    lines.append(f"Generated across {len(summaries)} canonical models on symmetric 320x320 TinyImageNet Crowding Stimuli.\n")

    # Table 0: Multi-Seed Aggregated Summary (Mean ± SD across Seeds)
    condition_groups = defaultdict(list)
    for name, s in summaries.items():
        base_cond = re.sub(r'_seed[0-9]+_', '_', name)
        base_cond = re.sub(r'_[0-9]{8}_[0-9]{6}', '', base_cond)
        condition_groups[base_cond].append(s)

    lines.append("## 0. Multi-Seed Aggregated Summary (Mean ± SD across Seeds)\n")
    lines.append("| Model Condition | N | Isolated (0px) | Horiz 64px | Horiz 128px | Vert 64px | Vert 128px | CAI (Anisotropy) | Horiz Recovery |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def fmt_stat(vals):
        if len(vals) == 1:
            return f"{vals[0]*100:.2f}%"
        return f"{np.mean(vals)*100:.2f} ± {np.std(vals)*100:.2f}%"

    def fmt_raw(vals):
        if len(vals) == 1:
            return f"{vals[0]:+.3f}"
        return f"{np.mean(vals):+.3f} ± {np.std(vals):.3f}"

    for cond_name, s_list in sorted(condition_groups.items()):
        n = len(s_list)
        iso_str = fmt_stat([s['isolated_acc'] for s in s_list])
        h64_str = fmt_stat([s['horiz_64'] for s in s_list])
        h128_str = fmt_stat([s['horiz_128'] for s in s_list])
        v64_str = fmt_stat([s['vert_64'] for s in s_list])
        v128_str = fmt_stat([s['vert_128'] for s in s_list])
        cai_str = fmt_raw([s['anisotropy_index'] for s in s_list])
        rech_str = fmt_stat([s['rec_h'] for s in s_list])
        lines.append(f"| **{cond_name}** | `{n}` | {iso_str} | **{h64_str}** | {h128_str} | {v64_str} | {v128_str} | `{cai_str}` | `{rech_str}` |")

    lines.append("\n---\n")

    # Table 1: Grand Overview (Separated Horizontal & Vertical Spacings)
    lines.append("## 1. Full Spacing Breakdown: Horizontal vs. Vertical (No Pooled Means)\n")
    lines.append("| Model Run | Isolated (0px) | Horiz 64px | Horiz 96px | Horiz 128px | Vert 64px | Vert 96px | Vert 128px | Horiz Recovery | Vert Recovery |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, s in summaries.items():
        iso = f"{s['isolated_acc']*100:.2f}%"
        h64 = f"{s['horiz_64']*100:.2f}%"
        h96 = f"{s['horiz_96']*100:.2f}%"
        h128 = f"{s['horiz_128']*100:.2f}%"
        v64 = f"{s['vert_64']*100:.2f}%"
        v96 = f"{s['vert_96']*100:.2f}%"
        v128 = f"{s['vert_128']*100:.2f}%"
        rec_h = f"{s['rec_h']*100:+.2f}%"
        rec_v = f"{s['rec_v']*100:+.2f}%"
        lines.append(f"| **{name}** | {iso} | **{h64}** | {h96} | {h128} | {v64} | {v96} | {v128} | `{rec_h}` | `{rec_v}` |")

    lines.append("\n---\n")

    # Table 2: Crowding Cost Matrix (Drop from Isolated across all 3 spacings)
    lines.append("## 2. Crowding Cost Matrix (Drop from Isolated: $Acc_{iso} - Acc_{crw}$)\n")
    lines.append("| Model Run | Horiz Cost 64px | Horiz Cost 96px | Horiz Cost 128px | Vert Cost 64px | Vert Cost 96px | Vert Cost 128px |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, s in summaries.items():
        ch64 = f"{s['cost_h_64']*100:.2f}%"
        ch96 = f"{s['cost_h_96']*100:.2f}%"
        ch128 = f"{s['cost_h_128']*100:.2f}%"
        cv64 = f"{s['cost_v_64']*100:.2f}%"
        cv96 = f"{s['cost_v_96']*100:.2f}%"
        cv128 = f"{s['cost_v_128']*100:.2f}%"
        lines.append(f"| **{name}** | **{ch64}** | {ch96} | {ch128} | {cv64} | {cv96} | {cv128} |")

    lines.append("\n---\n")

    # Table 3: Orientation Anisotropy by Spacing (CAI)
    lines.append("## 3. Cardinal Anisotropy by Spacing (CAI: $(Vert - Horiz) / (Vert + Horiz)$)\n")
    lines.append("| Model Run | CAI @ 64px | CAI @ 96px | CAI @ 128px | Overall CAI | Pop-Out (Horiz) | Pop-Out (Vert) | Pop-Out (Cross) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, s in summaries.items():
        c64 = f"{s['cai_64']:+.3f}"
        c96 = f"{s['cai_96']:+.3f}"
        c128 = f"{s['cai_128']:+.3f}"
        c_all = f"{s['anisotropy_index']:+.3f}"
        pop_h = f"{s.get('popout_gain', 0.0)*100:+.2f}%"
        pop_v = f"{s.get('popout_v_gain', 0.0)*100:+.2f}%"
        pop_c = f"{s.get('popout_cross_gain', 0.0)*100:+.2f}%"
        lines.append(f"| **{name}** | `{c64}` | `{c96}` | `{c128}` | `{c_all}` | **{pop_h}** | **{pop_v}** | **{pop_c}** |")

    lines.append("\n---\n")

    # Table 4: Semantic Similarity Breakdown
    lines.append("## 4. Semantic / Feature Similarity Breakdown\n")
    lines.append(r"| Model Run | Similar Flankers | Dissimilar Flankers | Random Flankers | Similarity Interference ($\Delta \text{Dissim}-\text{Sim}$) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")

    for name, s in summaries.items():
        bsim = s["by_similarity"]
        sim = f"{bsim.get('similar', 0.0)*100:.2f}%"
        dissim = f"{bsim.get('dissimilar', 0.0)*100:.2f}%"
        rand = f"{bsim.get('random', 0.0)*100:.2f}%"
        interf = f"{(bsim.get('dissimilar', 0.0) - bsim.get('similar', 0.0))*100:+.2f}%"
        lines.append(f"| **{name}** | {sim} | {dissim} | {rand} | **{interf}** |")

    lines.append("\n---\n")

    # Table 5: Flanker Positions & Surround Configuration
    lines.append("## 5. Flanker Positions & Surround Configuration\n")
    lines.append("| Model Run | Radial (Horiz 64px) | Tangential (Vert 64px) | Inner Flanker | Outer Flanker | Inward-Outward Diff | 4-Flanker Surround | Surround Cost (2flk - 4flk) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, s in summaries.items():
        rad = f"{s['horiz_64']*100:.2f}%"
        tang = f"{s['vert_64']*100:.2f}%"
        inn = f"{s['inner_mean']*100:.2f}%"
        out = f"{s['outer_mean']*100:.2f}%"
        in_out = f"{s['inward_outward_diff']*100:+.2f}%"
        cr4 = f"{s['cross4_64']*100:.2f}%"
        surr_cost = f"{s['surround_cost_64']*100:+.2f}%"
        lines.append(f"| **{name}** | {rad} | {tang} | {inn} | {out} | `{in_out}` | {cr4} | **{surr_cost}** |")

    lines.append("\n---\n")

    # Table 6: Foveated Blur & Visual Acuity Degradation
    lines.append("## 6. Foveated Blur & Visual Acuity Degradation\n")
    lines.append("| Model Run | Foveal Sharp ($\\sigma=0.0$) | Peripheral Blurred ($\\sigma=5.0$) | Visual Acuity Loss ($\\Delta \\text{Blur}$) |")
    lines.append("| :--- | :---: | :---: | :---: |")

    for name, s in summaries.items():
        s0 = f"{s['iso_fovea']*100:.2f}%"
        s_blur = f"{s['iso_periph_blur']*100:.2f}%"
        drop = f"{s['blur_cost']*100:.2f}%"
        lines.append(f"| **{name}** | **{s0}** | {s_blur} | `{drop}` |")

    lines.append("\n---\n")

    # Table 7: Eccentricity Scaling (Fovea 0.0° vs. Periphery 1.6°)
    lines.append("## 7. Eccentricity Scaling (Fovea $0.0^\\circ$ vs. Periphery $1.6^\\circ$ @ 64px Spacing)\n")
    lines.append("| Model Run | Foveal 64px ($0.0^\\circ$) | Peripheral 64px ($1.6^\\circ$) | Eccentricity Drop ($0.0^\\circ \\to 1.6^\\circ$) |")
    lines.append("| :--- | :---: | :---: | :---: |")

    for name, s in summaries.items():
        fov = f"{s['horiz_64']*100:.2f}%"
        per = f"{s['periph_horiz_64']*100:.2f}%"
        ecc_cost = f"{(s['horiz_64'] - s['periph_horiz_64'])*100:+.2f}%"
        lines.append(f"| **{name}** | **{fov}** | {per} | `{ecc_cost}` |")

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()

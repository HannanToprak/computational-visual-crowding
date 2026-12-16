#!/usr/bin/env python3
"""
Detailed Misclassification & Softmax Probability Analysis Suite.

Reads `predictions_*.json` files produced by `evaluate_crowding_suite.py` (works with both
standard top-1 prediction files and enriched files containing `true_class_prob`, `top5_classes`,
`top5_probs`, and `entropy`) and generates:
  1. Per-model probability & calibration overview (correct vs error confidence, high-conf errors,
     top-5 accuracy, mean P(true) on errors, Shannon entropy, flanker-in-top5 rate).
  2. Per-class misclassification rates (Isolated vs Crowded 64/96/128 px) & CSV matrix.
  3. Top confusion pairs (True -> Predicted) with counts, mean P(pred), and mean P(true).
  4. Crowding attractor / bias analysis (which labels models collapse onto under crowding).
  5. Concrete high-confidence misclassification examples with full probability breakdown.

Zero GPU required — runs purely on saved JSON predictions in seconds.
"""

import argparse
import csv
import fnmatch
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _load_manifest_flankers(crowding_dir: Optional[str]) -> Dict[str, dict]:
    """Optional lookup from normalized relative_path / basename -> manifest metadata."""
    if not crowding_dir:
        return {}
    root = Path(crowding_dir)
    candidates = [
        root / "manifest.csv",
        root / root.name / "manifest.csv",
    ]
    manifest_path = next((c for c in candidates if c.exists()), None)
    if manifest_path is None:
        found = list(root.rglob("manifest.csv"))
        manifest_path = found[0] if found else None
    if manifest_path is None:
        return {}

    lookup = {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = (row.get("relative_path") or "").replace("\\", "/")
            meta = {
                "flanker_class": row.get("flanker_class", ""),
                "target_supercategory": row.get("target_supercategory", ""),
                "flanker_supercategory": row.get("flanker_supercategory", ""),
                "is_same_supercategory": row.get("is_same_supercategory", ""),
            }
            if rel:
                lookup[rel] = meta
                lookup[Path(rel).name] = meta
    return lookup


def _resolve_flanker(rec: dict, manifest_lookup: Dict[str, dict]) -> str:
    flk = rec.get("flanker_class") or ""
    if flk:
        return flk
    img_path = (rec.get("image_path") or "").replace("\\", "/")
    if not img_path or not manifest_lookup:
        return ""
    # Try matching suffix or basename
    parts = img_path.split("/")
    for k in range(1, min(5, len(parts) + 1)):
        suffix = "/".join(parts[-k:])
        if suffix in manifest_lookup:
            return manifest_lookup[suffix].get("flanker_class", "")
    return ""


def _discover_pred_files(pred_dirs: List[str], model_filter: str) -> List[Tuple[str, Path]]:
    discovered = []
    seen = set()
    for pdir in pred_dirs:
        root = Path(pdir)
        if not root.exists():
            continue
        for p in sorted(root.rglob("predictions_*.json")):
            if p.name == "predictions_test.json":
                continue
            run_name = p.stem[len("predictions_"):]
            if model_filter and not fnmatch.fnmatch(run_name, model_filter):
                continue
            parent_tag = p.parent.name
            label = f"{parent_tag}::{run_name}"
            if label in seen:
                label = f"{p.parent.parent.name}/{parent_tag}::{run_name}"
            seen.add(label)
            discovered.append((label, p))
    return discovered


def _is_isolated(rec: dict) -> bool:
    cond = (rec.get("condition") or "").lower()
    sp = rec.get("spacing_px", 0)
    try:
        sp_int = int(float(sp))
    except Exception:
        sp_int = 0
    return "isolated" in cond or sp_int == 0


def _shannon_entropy_from_counts(counter: Counter) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counter.values():
        if c > 0:
            p = c / total
            ent -= p * math.log(p)
    return ent


def analyze_single_model(
    label: str,
    preds_path: Path,
    manifest_lookup: Dict[str, dict],
    top_k_pairs: int = 15,
    top_k_examples: int = 10,
) -> dict:
    with open(preds_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    n = len(records)
    has_enriched = bool(records and "true_class_prob" in records[0] and "top5_classes" in records[0])

    # Buckets
    all_confs, corr_confs, err_confs = [], [], []
    err_true_probs, all_entropies, corr_entropies, err_entropies = [], [], [], []
    iso_correct, iso_total = 0, 0
    crd_correct, crd_total = 0, 0
    top5_correct_all, top5_correct_crd, top5_total_crd = 0, 0, 0
    flanker_top1_hits, flanker_top5_hits, flanker_err_total = 0, 0, 0
    high_conf_err_50, high_conf_err_80 = 0, 0

    # Per-class stats
    cls_iso = defaultdict(lambda: [0, 0])  # [correct, total]
    cls_crd = defaultdict(lambda: [0, 0])
    cls_sp = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    cls_err_confs = defaultdict(list)
    cls_err_true_probs = defaultdict(list)

    # Confusion pairs & attractors (Crowded errors vs Isolated errors)
    crd_pair_counts = Counter()
    crd_pair_confs = defaultdict(list)
    crd_pair_tprobs = defaultdict(list)
    iso_pair_counts = Counter()
    iso_pair_confs = defaultdict(list)

    crd_pred_wrong_counts = Counter()
    crd_pred_wrong_confs = defaultdict(list)
    crd_pred_all_counts = Counter()
    sp64_pred_wrong_counts = Counter()

    high_conf_examples = []

    for rec in records:
        t_cls = rec.get("true_class_name", "unknown")
        p_cls = rec.get("predicted_class_name", "unknown")
        conf = float(rec.get("confidence", 0.0))
        is_corr = bool(rec.get("is_correct", t_cls == p_cls))
        is_iso = _is_isolated(rec)
        try:
            sp = int(float(rec.get("spacing_px", 0)))
        except Exception:
            sp = 0
        flk = _resolve_flanker(rec, manifest_lookup)

        all_confs.append(conf)
        if is_corr:
            corr_confs.append(conf)
        else:
            err_confs.append(conf)
            if conf >= 0.50:
                high_conf_err_50 += 1
            if conf >= 0.80:
                high_conf_err_80 += 1

        if has_enriched:
            t_prob = float(rec.get("true_class_prob", 0.0))
            ent = float(rec.get("entropy", 0.0))
            t5_cls = rec.get("top5_classes", [])
            t5_prb = rec.get("top5_probs", [])
            all_entropies.append(ent)
            if is_corr:
                corr_entropies.append(ent)
            else:
                err_entropies.append(ent)
                err_true_probs.append(t_prob)
            if t_cls in t5_cls:
                top5_correct_all += 1
                if not is_iso:
                    top5_correct_crd += 1
            if not is_iso:
                top5_total_crd += 1
        else:
            t_prob, ent, t5_cls, t5_prb = None, None, [], []

        if is_iso:
            iso_total += 1
            cls_iso[t_cls][1] += 1
            if is_corr:
                iso_correct += 1
                cls_iso[t_cls][0] += 1
            else:
                iso_pair_counts[(t_cls, p_cls)] += 1
                iso_pair_confs[(t_cls, p_cls)].append(conf)
        else:
            crd_total += 1
            cls_crd[t_cls][1] += 1
            cls_sp[t_cls][sp][1] += 1
            crd_pred_all_counts[p_cls] += 1
            if is_corr:
                crd_correct += 1
                cls_crd[t_cls][0] += 1
                cls_sp[t_cls][sp][0] += 1
            else:
                cls_err_confs[t_cls].append(conf)
                if t_prob is not None:
                    cls_err_true_probs[t_cls].append(t_prob)
                crd_pair_counts[(t_cls, p_cls)] += 1
                crd_pair_confs[(t_cls, p_cls)].append(conf)
                if t_prob is not None:
                    crd_pair_tprobs[(t_cls, p_cls)].append(t_prob)
                crd_pred_wrong_counts[p_cls] += 1
                crd_pred_wrong_confs[p_cls].append(conf)
                if sp == 64:
                    sp64_pred_wrong_counts[p_cls] += 1
                if flk and flk != t_cls:
                    flanker_err_total += 1
                    if p_cls == flk:
                        flanker_top1_hits += 1
                    if has_enriched and flk in t5_cls:
                        flanker_top5_hits += 1
                high_conf_examples.append({
                    "true_class": t_cls,
                    "predicted_class": p_cls,
                    "flanker_class": flk,
                    "confidence": round(conf, 4),
                    "true_class_prob": round(t_prob, 4) if t_prob is not None else None,
                    "top5": list(zip(t5_cls, t5_prb)) if has_enriched else None,
                    "condition": rec.get("condition", ""),
                    "spacing_px": sp,
                    "is_flanker_sub": bool(flk and p_cls == flk),
                })

    n_err = len(err_confs)
    n_crd_err = crd_total - crd_correct

    # Per-class summary
    all_classes = sorted(set(cls_iso.keys()) | set(cls_crd.keys()))
    per_class = {}
    for c in all_classes:
        ic, it = cls_iso[c]
        cc, ct = cls_crd[c]
        iso_acc = ic / it if it else 0.0
        crd_acc = cc / ct if ct else 0.0
        sp_accs = {
            str(sp): round(cls_sp[c][sp][0] / cls_sp[c][sp][1], 4)
            for sp in sorted(cls_sp[c].keys()) if cls_sp[c][sp][1] > 0
        }
        per_class[c] = {
            "iso_acc": round(iso_acc, 4),
            "crd_acc": round(crd_acc, 4),
            "crd_error_rate": round(1.0 - crd_acc, 4),
            "crowding_drop": round(iso_acc - crd_acc, 4),
            "sp_accs": sp_accs,
            "mean_err_conf": round(float(np.mean(cls_err_confs[c])), 4) if cls_err_confs[c] else 0.0,
            "mean_err_true_prob": round(float(np.mean(cls_err_true_probs[c])), 4) if cls_err_true_probs[c] else None,
        }

    # Top confusion pairs (crowded)
    top_crd_pairs = []
    for (t_cls, p_cls), cnt in crd_pair_counts.most_common(top_k_pairs):
        t_errs = cls_crd[t_cls][1] - cls_crd[t_cls][0]
        top_crd_pairs.append({
            "true_class": t_cls,
            "predicted_class": p_cls,
            "count": cnt,
            "pct_of_target_errors": round(cnt / t_errs * 100.0, 1) if t_errs else 0.0,
            "mean_pred_prob": round(float(np.mean(crd_pair_confs[(t_cls, p_cls)])), 4),
            "mean_true_prob": round(float(np.mean(crd_pair_tprobs[(t_cls, p_cls)])), 4) if crd_pair_tprobs[(t_cls, p_cls)] else None,
        })

    # Top confusion pairs (isolated)
    top_iso_pairs = []
    for (t_cls, p_cls), cnt in iso_pair_counts.most_common(10):
        top_iso_pairs.append({
            "true_class": t_cls,
            "predicted_class": p_cls,
            "count": cnt,
            "mean_pred_prob": round(float(np.mean(iso_pair_confs[(t_cls, p_cls)])), 4),
        })

    # Attractor / over-predicted wrong classes under crowding
    top_attractors = []
    for p_cls, cnt in crd_pred_wrong_counts.most_common(10):
        top_attractors.append({
            "predicted_class": p_cls,
            "wrong_count": cnt,
            "pct_of_all_crd_errors": round(cnt / n_crd_err * 100.0, 2) if n_crd_err else 0.0,
            "sp64_wrong_count": sp64_pred_wrong_counts[p_cls],
            "mean_pred_prob": round(float(np.mean(crd_pred_wrong_confs[p_cls])), 4),
        })

    max_ent = math.log(max(len(all_classes), 1))
    pred_dist_ent_norm = (_shannon_entropy_from_counts(crd_pred_all_counts) / max_ent) if max_ent > 0 else 0.0

    # Top high-confidence crowding misclassification examples (diverse targets)
    high_conf_examples.sort(key=lambda x: x["confidence"], reverse=True)
    diverse_examples = []
    seen_t = set()
    for ex in high_conf_examples:
        if ex["true_class"] not in seen_t or len(diverse_examples) < top_k_examples // 2:
            diverse_examples.append(ex)
            seen_t.add(ex["true_class"])
        if len(diverse_examples) >= top_k_examples:
            break

    return {
        "label": label,
        "num_samples": n,
        "has_enriched_probs": has_enriched,
        "iso_acc": round(iso_correct / iso_total, 4) if iso_total else 0.0,
        "crd_acc": round(crd_correct / crd_total, 4) if crd_total else 0.0,
        "mean_conf_all": round(float(np.mean(all_confs)), 4) if all_confs else 0.0,
        "mean_conf_correct": round(float(np.mean(corr_confs)), 4) if corr_confs else 0.0,
        "mean_conf_error": round(float(np.mean(err_confs)), 4) if err_confs else 0.0,
        "high_conf_err_50_rate": round(high_conf_err_50 / n_err, 4) if n_err else 0.0,
        "high_conf_err_80_rate": round(high_conf_err_80 / n_err, 4) if n_err else 0.0,
        "top5_acc_all": round(top5_correct_all / n, 4) if (has_enriched and n) else None,
        "top5_acc_crd": round(top5_correct_crd / top5_total_crd, 4) if (has_enriched and top5_total_crd) else None,
        "mean_err_true_prob": round(float(np.mean(err_true_probs)), 4) if err_true_probs else None,
        "mean_entropy_correct": round(float(np.mean(corr_entropies)), 4) if corr_entropies else None,
        "mean_entropy_error": round(float(np.mean(err_entropies)), 4) if err_entropies else None,
        "flanker_sub_top1_rate": round(flanker_top1_hits / flanker_err_total, 4) if flanker_err_total else None,
        "flanker_sub_top5_rate": round(flanker_top5_hits / flanker_err_total, 4) if (has_enriched and flanker_err_total) else None,
        "pred_diversity_norm_entropy": round(pred_dist_ent_norm, 4),
        "per_class": per_class,
        "top_crd_confusion_pairs": top_crd_pairs,
        "top_iso_confusion_pairs": top_iso_pairs,
        "top_crowding_attractors": top_attractors,
        "high_conf_misclassifications": diverse_examples,
    }


def write_outputs(results: List[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Full JSON
    json_path = out_dir / "misclassification_analysis.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 2) Per-class accuracy CSV matrix (Crowded + Isolated)
    all_classes = sorted({c for r in results for c in r["per_class"].keys()})
    for mode_key, fname in [("crd_acc", "per_class_crowded_accuracy.csv"), ("iso_acc", "per_class_isolated_accuracy.csv")]:
        csv_path = out_dir / fname
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class_name", "mean_across_models"] + [r["label"] for r in results])
            rows_to_write = []
            for c in all_classes:
                vals = [r["per_class"][c][mode_key] for r in results if c in r["per_class"]]
                mean_v = float(np.mean(vals)) if vals else 0.0
                row = [c, f"{mean_v:.4f}"] + [
                    f"{r['per_class'][c][mode_key]:.4f}" if c in r["per_class"] else ""
                    for r in results
                ]
                rows_to_write.append((mean_v, row))
            rows_to_write.sort(key=lambda x: x[0])  # Hardest classes first
            for _, row in rows_to_write:
                writer.writerow(row)

    # 3) Confusion pairs CSV
    pairs_csv = out_dir / "top_confusion_pairs.csv"
    with open(pairs_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "true_class", "predicted_class", "count", "pct_of_target_errors", "mean_pred_prob", "mean_true_prob"])
        for r in results:
            for p in r["top_crd_confusion_pairs"]:
                writer.writerow([
                    r["label"], p["true_class"], p["predicted_class"], p["count"],
                    p["pct_of_target_errors"], p["mean_pred_prob"],
                    "" if p["mean_true_prob"] is None else p["mean_true_prob"],
                ])

    # 4) Markdown Report
    md_lines = [
        "# 🔍 Misclassification & Softmax Probability Analysis Report\n",
        f"Analyzed **{len(results)}** models.\n",
        "## 1. Probability, Calibration & Top-5 Overview\n",
    ]
    any_enriched = any(r["has_enriched_probs"] for r in results)
    if any_enriched:
        md_lines.append(
            "| Model | Iso Acc | Crd Acc | Crd Top-5 | Conf (Corr) | Conf (Err) | Err ≥50% | P(true) on Err | Ent (Err) | Flanker Sub (Top-1 / Top-5) | Pred Diversity |"
        )
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        md_lines.append(
            "| Model | Iso Acc | Crd Acc | Conf (Corr) | Conf (Err) | Err ≥50% | Err ≥80% | Flanker Sub (Top-1) | Pred Diversity |"
        )
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for r in results:
        flk1 = f"{r['flanker_sub_top1_rate']*100:.1f}%" if r["flanker_sub_top1_rate"] is not None else "-"
        if any_enriched:
            t5 = f"{r['top5_acc_crd']*100:.1f}%" if r["top5_acc_crd"] is not None else "-"
            pt = f"{r['mean_err_true_prob']*100:.2f}%" if r["mean_err_true_prob"] is not None else "-"
            ee = f"{r['mean_entropy_error']:.2f}" if r["mean_entropy_error"] is not None else "-"
            flk5 = f"{r['flanker_sub_top5_rate']*100:.1f}%" if r["flanker_sub_top5_rate"] is not None else "-"
            md_lines.append(
                f"| **{r['label']}** | {r['iso_acc']*100:.1f}% | {r['crd_acc']*100:.1f}% | {t5} | "
                f"{r['mean_conf_correct']*100:.1f}% | {r['mean_conf_error']*100:.1f}% | "
                f"{r['high_conf_err_50_rate']*100:.1f}% | {pt} | {ee} | {flk1} / {flk5} | {r['pred_diversity_norm_entropy']:.3f} |"
            )
        else:
            md_lines.append(
                f"| **{r['label']}** | {r['iso_acc']*100:.1f}% | {r['crd_acc']*100:.1f}% | "
                f"{r['mean_conf_correct']*100:.1f}% | {r['mean_conf_error']*100:.1f}% | "
                f"{r['high_conf_err_50_rate']*100:.1f}% | {r['high_conf_err_80_rate']*100:.1f}% | "
                f"{flk1} | {r['pred_diversity_norm_entropy']:.3f} |"
            )

    # Section 2: Hardest & Easiest Classes Aggregated Across All Models
    md_lines.append("\n## 2. Hardest & Easiest Target Labels (Aggregated Across Models)\n")
    cls_agg = []
    for c in all_classes:
        iso_vals = [r["per_class"][c]["iso_acc"] for r in results if c in r["per_class"]]
        crd_vals = [r["per_class"][c]["crd_acc"] for r in results if c in r["per_class"]]
        err_confs = [r["per_class"][c]["mean_err_conf"] for r in results if c in r["per_class"]]
        err_tprobs = [r["per_class"][c]["mean_err_true_prob"] for r in results if c in r["per_class"] and r["per_class"][c]["mean_err_true_prob"] is not None]
        cls_agg.append({
            "cls": c,
            "iso": float(np.mean(iso_vals)),
            "crd": float(np.mean(crd_vals)),
            "drop": float(np.mean(iso_vals) - np.mean(crd_vals)),
            "err_conf": float(np.mean(err_confs)),
            "err_tprob": float(np.mean(err_tprobs)) if err_tprobs else None,
        })
    cls_agg.sort(key=lambda x: x["crd"])

    md_lines.append("### Top 15 Hardest Labels Under Crowding (Highest Misclassification Rate)\n")
    md_lines.append("| Rank | Target Label | Mean Iso Acc | Mean Crd Acc | Mean Error Rate | Crowding Drop | Mean Wrong-Pred Prob | Mean P(true) on Err |")
    md_lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for idx, row in enumerate(cls_agg[:15], 1):
        pt_s = f"{row['err_tprob']*100:.2f}%" if row["err_tprob"] is not None else "-"
        md_lines.append(
            f"| {idx} | `{row['cls']}` | {row['iso']*100:.1f}% | {row['crd']*100:.1f}% | "
            f"**{(1-row['crd'])*100:.1f}%** | {row['drop']*100:+.1f} pp | {row['err_conf']*100:.1f}% | {pt_s} |"
        )

    md_lines.append("\n### Top 10 Easiest Labels Under Crowding (Lowest Misclassification Rate)\n")
    md_lines.append("| Rank | Target Label | Mean Iso Acc | Mean Crd Acc | Crowding Drop |")
    md_lines.append("| :---: | :--- | :---: | :---: | :---: |")
    for idx, row in enumerate(reversed(cls_agg[-10:]), 1):
        md_lines.append(
            f"| {idx} | `{row['cls']}` | {row['iso']*100:.1f}% | **{row['crd']*100:.1f}%** | {row['drop']*100:+.1f} pp |"
        )

    # Section 3: Global Most Frequent Confusion Pairs & Attractors
    md_lines.append("\n## 3. Per-Model Top Confusion Pairs & Crowding Attractor Labels\n")
    for r in results:
        md_lines.append(f"### `{r['label']}`")
        top_att = ", ".join(
            f"`{a['predicted_class']}` ({a['pct_of_all_crd_errors']:.1f}% err, P={a['mean_pred_prob']*100:.0f}%)"
            for a in r["top_crowding_attractors"][:5]
        )
        md_lines.append(f"- **Top Crowding Attractor Labels (yanlış tahmin yığılması):** {top_att}")
        top_p = ", ".join(
            f"`{p['true_class']} → {p['predicted_class']}` ({p['count']}x, P={p['mean_pred_prob']*100:.0f}%)"
            for p in r["top_crd_confusion_pairs"][:6]
        )
        md_lines.append(f"- **Top Confusion Pairs (Crowded):** {top_p}")
        if r["high_conf_misclassifications"]:
            ex = r["high_conf_misclassifications"][0]
            flk_tag = " [FLANKER SUB!]" if ex["is_flanker_sub"] else ""
            pt_str = f", P(true)={ex['true_class_prob']*100:.2f}%" if ex["true_class_prob"] is not None else ""
            md_lines.append(
                f"- **Highest-Conf Crowded Error:** true=`{ex['true_class']}` vs pred=`{ex['predicted_class']}` "
                f"(P={ex['confidence']*100:.1f}%{pt_str}, flanker=`{ex['flanker_class']}`, sp={ex['spacing_px']}px){flk_tag}"
            )
        md_lines.append("")

    md_path = out_dir / "MISCLASSIFICATION_REPORT.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path, pairs_csv


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyze per-class misclassifications, confusion pairs, attractors & softmax probabilities.")
    p.add_argument("--pred_dirs", nargs="+", required=True, help="Directories containing predictions_*.json")
    p.add_argument("--crowding_dir", default="/content/advanced_crowding_stimuli_final",
                   help="Optional crowding stimuli dir with manifest.csv for flanker metadata")
    p.add_argument("--model_filter", default="*", help="Glob filter on run_name (e.g. '*seed0*')")
    p.add_argument("--out_dir", required=True, help="Output directory for report, JSON, and CSVs")
    p.add_argument("--top_k_pairs", type=int, default=15)
    p.add_argument("--top_k_examples", type=int, default=10)
    args = p.parse_args(argv)

    manifest_lookup = _load_manifest_flankers(args.crowding_dir)
    pred_files = _discover_pred_files(args.pred_dirs, args.model_filter)
    if not pred_files:
        raise SystemExit(f"❌ No predictions_*.json found under {args.pred_dirs} matching '{args.model_filter}'.")

    print(f"🔎 Found {len(pred_files)} prediction files. Analyzing misclassifications & probabilities...")
    results = []
    for label, ppath in pred_files:
        res = analyze_single_model(
            label, ppath, manifest_lookup,
            top_k_pairs=args.top_k_pairs,
            top_k_examples=args.top_k_examples,
        )
        results.append(res)
        enr = "enriched(top5+P_true+H)" if res["has_enriched_probs"] else "top1-only"
        print(f"  • {label:<65} | Crd {res['crd_acc']*100:5.1f}% | ErrConf {res['mean_conf_error']*100:5.1f}% | {enr}")

    json_path, md_path, pairs_csv = write_outputs(results, Path(args.out_dir))
    print(f"\n✅ Saved Report : {md_path}")
    print(f"✅ Saved JSON   : {json_path}")
    print(f"✅ Saved CSVs   : {pairs_csv.parent}/per_class_*.csv & {pairs_csv.name}")


if __name__ == "__main__":
    main()

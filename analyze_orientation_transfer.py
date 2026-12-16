"""
analyze_orientation_transfer.py
===============================
Cross-Orientation Transfer Analysis & 6-Panel Transfer Matrix Suite
(Visual Perceptual Learning + Transfer Learning Metrics).

Reads evaluation outputs (`crowding_evaluation_results.json`) produced by
`evaluate_crowding_suite.py` for single-stage oriented trainings
(Vertical-trained, Horizontal-trained, and optional Isolated pre-training
baselines / Mixed controls) across architectures and training regimes.

Default 6-panel layout:
  3 Architectures : Baseline ResNet-18, Extended VOneNet, VOneNet
  2 Regimes       : Standard, Continuous Curriculum / Biomimetic

Computed Metrics (Overall AND Per-Spacing: 64px, 96px, 128px):
  1. Transfer Index (TI)         : TI_{V->H} = (A_{V,H} - A_{0,H}) / (A_{V,V} - A_{0,V})
                                   TI_{H->V} = (A_{H,V} - A_{0,V}) / (A_{H,H} - A_{0,H})
  2. Specificity Index (SI)      : SI = 1 - TI  (complementary to TI)
  3. Forward Transfer (FWT / ΔA) : FWT_{V->H} = A_{V,H} - A_{0,H}  (in pp)
                                   FWT_{H->V} = A_{H,V} - A_{0,V}  (in pp)
  4. Transfer Asymmetry (TA)     : TA = TI_{V->H} - TI_{H->V}
  5. Direct Retention Ratio (R)  : R_{V->H} = A_{V,H} / A_{V,V},  R_{H->V} = A_{H,V} / A_{H,H}
  6. Crowding Cost Reduction     : ΔCost = Cost_0 - Cost_trained (and Cost-TI)
  7. Anisotropy Shift (ΔCAI)     : Shift in Cardinal Anisotropy Index from baseline

Outputs:
  - <out_dir>/figures/fig1_transfer_matrix_6panel_TI.png
  - <out_dir>/figures/fig2_accuracy_matrix_6panel_with_baseline.png
  - <out_dir>/figures/fig3_spacing_transfer_matrix_6panel.png
  - <out_dir>/figures/fig4_transfer_summary_comparison.png
  - <out_dir>/orientation_transfer_metrics.json
  - <out_dir>/orientation_transfer_table.csv
  - <out_dir>/ORIENTATION_TRANSFER_REPORT.md

Usage Examples:
  # 1. All runs in one merged crowding_evaluation_results.json:
  python analyze_orientation_transfer.py \\
      --eval_jsons /content/drive/MyDrive/eval_summary/crowding_evaluation_results.json \\
      --out_dir /content/drive/MyDrive/eval_summary/orientation_transfer

  # 2. Separate evaluation JSONs for Isolated, Vertical, and Horizontal models:
  python analyze_orientation_transfer.py \\
      --isolated_jsons /path/to/isolated_eval/crowding_evaluation_results.json \\
      --vertical_jsons /path/to/vertical_eval/crowding_evaluation_results.json \\
      --horizontal_jsons /path/to/horizontal_eval/crowding_evaluation_results.json \\
      --out_dir /path/to/orientation_transfer_out

  # 3. Multiple JSONs or directories auto-scanned + custom architectures/regimes:
  python analyze_orientation_transfer.py \\
      --eval_jsons /path/to/eval_dir1 /path/to/eval_dir2 \\
      --architectures baseline extended_vonenet vonenet \\
      --regimes standard biomimetic \\
      --out_dir /path/to/orientation_transfer_out
"""

import argparse
import csv
import fnmatch
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Matplotlib (headless Agg backend)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# -----------------------------------------------------------------------------
# 1. ARCHITECTURE & REGIME NORMALIZATION (ZERO TORCH DEPENDENCY)
# -----------------------------------------------------------------------------

ARCH_DISPLAY_NAMES = {
    "baseline": "Baseline ResNet-18",
    "extended_vonenet": "Extended VOneNet",
    "vonenet": "VOneNet",
    "cornet_z": "CORnet-Z",
    "cornet_z_dn": "CORnet-Z + DN",
    "cornet_s": "CORnet-S",
}

ARCH_ALIASES = {
    "extended_vonenet": "extended_vonenet",
    "extended_vonenet_resnet18": "extended_vonenet",
    "biomimetic_vone_resnet18": "extended_vonenet",
    "biomimetic_vone": "extended_vonenet",
    "vonenet": "vonenet",
    "vonenet_resnet18": "vonenet",
    "pure_vone_resnet18": "vonenet",
    "pure_vone": "vonenet",
    "cornet_s": "cornet_s",
    "cornet": "cornet_s",
    "cornet_s_resnet18": "cornet_s",
    "cornet_z": "cornet_z",
    "cornetz": "cornet_z",
    "cornet_z_resnet18": "cornet_z",
    "cornet_z_dn": "cornet_z_dn",
    "cornetz_dn": "cornet_z_dn",
    "cornet_z_divisive": "cornet_z_dn",
    "cornet_z_divisivenorm": "cornet_z_dn",
    "baseline": "baseline",
    "baseline_resnet18": "baseline",
    "resnet18": "baseline",
}

# Longest prefixes first so we strip model tokens cleanly before parsing regime
ARCH_PREFIX_PATTERNS = sorted(ARCH_ALIASES.keys(), key=len, reverse=True)

REGIME_DISPLAY_NAMES = {
    "standard": "Standard",
    "biomimetic": "Biomimetic Training",
    "continuous_curriculum": "Biomimetic Training (Continuous)",
    "curriculum": "Biomimetic Training (Discrete)",
    "developmental": "Developmental",
}


def format_regime_ylabel(label: str) -> str:
    """Wrap parenthetical suffix onto a second line for clean vertical y-axis labels."""
    if " (" in label:
        return label.replace(" (", "\n(", 1)
    return label

DEV_REGIME_TOKENS = ("continuous_curriculum", "curriculum", "biomimetic", "developmental")


def normalize_arch(name: str) -> Optional[str]:
    """Map canonical or legacy architecture/run name to canonical arch identifier."""
    if not name:
        return None
    key = str(name).strip().lower()
    if key in ARCH_ALIASES:
        return ARCH_ALIASES[key]
    if "cornet_z_dn" in key or "cornetz_dn" in key or "cornet_z_divisive" in key:
        return "cornet_z_dn"
    if "cornet_z" in key or "cornetz" in key:
        return "cornet_z"
    if "cornet_s" in key or re.search(r"(^|[_\-/])cornet($|[_\-/])", key):
        return "cornet_s"
    if "extended_vonenet" in key or "biomimetic_vone" in key:
        return "extended_vonenet"
    if "pure_vone" in key or "vonenet" in key:
        return "vonenet"
    if "baseline" in key or "resnet18" in key:
        return "baseline"
    # Legacy fallback if "biomimetic" appears as arch name without standard/vonenet
    if "biomimetic" in key and "vone" in key:
        return "extended_vonenet"
    return None


def strip_arch_tokens(run_name: str) -> str:
    """Remove model prefix tokens so e.g. 'biomimetic_vone_resnet18_standard_...'
    does not misidentify the training regime as 'biomimetic'."""
    s = run_name.lower()
    for pat in ARCH_PREFIX_PATTERNS:
        s = re.sub(rf"(^|[_\-/]){re.escape(pat)}(?=$|[_\-/])", r"\1", s)
    return s


def parse_regime(run_name: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (fine_regime, canonical_regime_group):
      - fine_regime: 'standard' | 'continuous_curriculum' | 'curriculum' | 'biomimetic' | None
      - canonical_regime_group: 'standard' | 'biomimetic' | None
    """
    rem = strip_arch_tokens(run_name)
    if re.search(r"(^|[_\-/])(continuous[_\-]?curriculum|cont[_\-]?curr)($|[_\-/])", rem):
        return "continuous_curriculum", "biomimetic"
    if re.search(r"(^|[_\-/])(discrete[_\-]?curriculum|curriculum|curr)($|[_\-/])", rem):
        return "curriculum", "biomimetic"
    if re.search(r"(^|[_\-/])(biomimetic|bio|developmental|dev)($|[_\-/])", rem):
        return "biomimetic", "biomimetic"
    if re.search(r"(^|[_\-/])(standard|std)($|[_\-/])", rem):
        return "standard", "standard"
    return None, None


def parse_orientation(run_name: str, treat_angled_as_cardinal: bool = False) -> Optional[str]:
    """Parse training orientation from run name."""
    rem = strip_arch_tokens(run_name)
    if re.search(r"(^|[_\-/])(vertical[_\-]?angled|vert[_\-]?angled)($|[_\-/])", rem):
        return "vertical" if treat_angled_as_cardinal else "vertical_angled"
    if re.search(r"(^|[_\-/])(horizontal[_\-]?angled|horiz[_\-]?angled)($|[_\-/])", rem):
        return "horizontal" if treat_angled_as_cardinal else "horizontal_angled"
    if re.search(r"(^|[_\-/])(vertical|vert)($|[_\-/])", rem):
        return "vertical"
    if re.search(r"(^|[_\-/])(horizontal|horiz)($|[_\-/])", rem):
        return "horizontal"
    if re.search(r"(^|[_\-/])(isolated|iso|step1[_\-]?isolated|pretrain)($|[_\-/])", rem):
        return "isolated"
    if re.search(r"(^|[_\-/])mixed($|[_\-/])", rem):
        return "mixed"
    return None


def parse_seed(run_name: str) -> int:
    m = re.search(r"seed[_\-]?(\d+)", run_name.lower())
    return int(m.group(1)) if m else 0


# -----------------------------------------------------------------------------
# 2. LOADING & STRUCTURING EVALUATION JSONS
# -----------------------------------------------------------------------------

def expand_json_inputs(paths: Optional[List[str]]) -> List[Path]:
    """Expand file paths, globs, and directories into concrete JSON files."""
    if not paths:
        return []
    found: List[Path] = []
    seen = set()
    for raw in paths:
        matches = glob.glob(raw, recursive=True)
        candidates = [Path(m) for m in matches] if matches else [Path(raw)]
        for p in candidates:
            if p.is_dir():
                sub = sorted(p.rglob("crowding_evaluation_results.json"))
                for s in sub:
                    rp = s.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
            elif p.is_file():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(rp)
            else:
                print(f"[WARN] Path not found, skipping: {p}")
    return found


def extract_acc_pair(entry: Dict[str, Any], scope: str, overall_metric: str = "crowd_mean") -> Tuple[float, float]:
    """Extract (vertical_acc, horizontal_acc) in [0, 1] for a given scope."""
    if scope in ("64", "96", "128"):
        v = entry.get(f"vert_{scope}")
        h = entry.get(f"horiz_{scope}")
        if v is None:
            v = entry.get("by_orientation_spacing", {}).get(f"vertical_sp{scope}", float("nan"))
        if h is None:
            h = entry.get("by_orientation_spacing", {}).get(f"horizontal_sp{scope}", float("nan"))
        return float(v), float(h)

    # Overall scope
    if overall_metric == "spacing_mean":
        vs = [float(entry[f"vert_{s}"]) for s in ("64", "96", "128") if f"vert_{s}" in entry]
        hs = [float(entry[f"horiz_{s}"]) for s in ("64", "96", "128") if f"horiz_{s}" in entry]
        if vs and hs:
            return float(np.mean(vs)), float(np.mean(hs))
    elif overall_metric == "by_orientation":
        by_ori = entry.get("by_orientation", {})
        if "vertical" in by_ori and "horizontal" in by_ori:
            return float(by_ori["vertical"]), float(by_ori["horizontal"])

    # Default: crowd_mean (foveal ecc0_vertical* vs ecc0_horizontal*)
    v_cm = entry.get("vertical_crowd_mean")
    h_cm = entry.get("horizontal_crowd_mean")
    if v_cm is not None and h_cm is not None and (float(v_cm) > 0 or float(h_cm) > 0):
        return float(v_cm), float(h_cm)

    # Fallback to mean of spacings
    vs = [float(entry[f"vert_{s}"]) for s in ("64", "96", "128") if f"vert_{s}" in entry]
    hs = [float(entry[f"horiz_{s}"]) for s in ("64", "96", "128") if f"horiz_{s}" in entry]
    v_val = float(np.mean(vs)) if vs else float("nan")
    h_val = float(np.mean(hs)) if hs else float("nan")
    return v_val, h_val


def load_records(
    eval_jsons: Optional[List[str]] = None,
    isolated_jsons: Optional[List[str]] = None,
    vertical_jsons: Optional[List[str]] = None,
    horizontal_jsons: Optional[List[str]] = None,
    mixed_jsons: Optional[List[str]] = None,
    mapping_json: Optional[str] = None,
    run_filter: Optional[str] = None,
    exclude_filter: Optional[str] = None,
    treat_angled_as_cardinal: bool = False,
) -> List[Dict[str, Any]]:
    """Load and normalize evaluation summary records from one or more JSON files."""
    explicit_map: Dict[str, Dict[str, Any]] = {}
    if mapping_json:
        with open(mapping_json, "r", encoding="utf-8") as f:
            raw_map = json.load(f)
        if isinstance(raw_map, dict):
            explicit_map = raw_map

    sources: List[Tuple[Path, Optional[str]]] = []
    for p in expand_json_inputs(eval_jsons):
        sources.append((p, None))
    for p in expand_json_inputs(isolated_jsons):
        sources.append((p, "isolated"))
    for p in expand_json_inputs(vertical_jsons):
        sources.append((p, "vertical"))
    for p in expand_json_inputs(horizontal_jsons):
        sources.append((p, "horizontal"))
    for p in expand_json_inputs(mixed_jsons):
        sources.append((p, "mixed"))

    if not sources:
        raise ValueError("No evaluation JSON files found. Pass --eval_jsons (or --isolated_jsons / --vertical_jsons / --horizontal_jsons).")

    records: List[Dict[str, Any]] = []
    seen_keys = set()

    for json_path, forced_ori in sources:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            print(f"[WARN] Expected dict in {json_path}, skipping.")
            continue

        for run_name, summary in data.items():
            if not isinstance(summary, dict):
                continue
            if run_filter and not fnmatch.fnmatch(run_name, run_filter):
                continue
            if exclude_filter and fnmatch.fnmatch(run_name, exclude_filter):
                continue

            override = explicit_map.get(run_name, {})

            arch_raw = override.get("architecture") or summary.get("architecture") or run_name
            arch = normalize_arch(arch_raw) or normalize_arch(run_name)

            fine_reg, group_reg = parse_regime(run_name)
            if "regime" in override:
                fine_reg = str(override["regime"]).lower()
                group_reg = "standard" if fine_reg == "standard" else "biomimetic"
            elif "regime" in summary:
                fine_reg = str(summary["regime"]).lower()
                group_reg = "standard" if fine_reg == "standard" else "biomimetic"

            ori = override.get("train_orientation") or forced_ori or summary.get("train_orientation") or parse_orientation(
                run_name, treat_angled_as_cardinal=treat_angled_as_cardinal
            )
            seed = int(override.get("seed", summary.get("seed", parse_seed(run_name))))

            dedup_key = (str(json_path), run_name)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            records.append({
                "run_name": run_name,
                "source_json": str(json_path),
                "architecture": arch,
                "fine_regime": fine_reg,
                "regime_group": group_reg,
                "train_orientation": ori,
                "seed": seed,
                "summary": summary,
            })

    return records


def match_regime(record: Dict[str, Any], target_regime: str) -> bool:
    """Match a record against a requested regime token."""
    t = target_regime.lower().strip()
    if t == "biomimetic":
        return record["regime_group"] == "biomimetic"
    if t == "standard":
        return record["regime_group"] == "standard"
    return record["fine_regime"] == t


def infer_regime_display_label(records: List[Dict[str, Any]], target_regime: str) -> str:
    """Infer the cleanest display label (e.g. 'Continuous Curriculum' if all matched runs are continuous_curriculum)."""
    matched_fines = {r["fine_regime"] for r in records if match_regime(r, target_regime) and r["fine_regime"]}
    if len(matched_fines) == 1:
        only = next(iter(matched_fines))
        return REGIME_DISPLAY_NAMES.get(only, only.replace("_", " ").title())
    return REGIME_DISPLAY_NAMES.get(target_regime.lower(), target_regime.replace("_", " ").title())


# -----------------------------------------------------------------------------
# 3. TRANSFER METRIC COMPUTATION ENGINE
# -----------------------------------------------------------------------------

def safe_ti(untrained_gain: float, trained_gain: float, min_denom: float = 0.02) -> Tuple[float, bool]:
    """Compute Transfer Index = untrained_gain / trained_gain with denominator stability flag.

    Requires positive learning on the trained orientation (trained_gain > 0):
    if trained_gain <= 0 (no improvement or training collapse), returns (NaN, True)
    so negative/negative division can never produce a spurious positive TI.
    """
    if math.isnan(untrained_gain) or math.isnan(trained_gain) or trained_gain <= 1e-8:
        return float("nan"), True
    ti = untrained_gain / trained_gain
    unstable = trained_gain < min_denom
    return float(ti), bool(unstable)


def safe_ratio(num: float, den: float) -> float:
    if math.isnan(num) or math.isnan(den) or abs(den) < 1e-8:
        return float("nan")
    return float(num / den)


def agg_stats(values: List[float]) -> Dict[str, Any]:
    clean = [float(v) for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0, "values": []}
    return {
        "mean": float(np.mean(clean)),
        "sd": float(np.std(clean, ddof=0)) if len(clean) > 1 else 0.0,
        "n": len(clean),
        "values": clean,
    }


def compute_scope_metrics_for_seed(
    rec_v: Optional[Dict[str, Any]],
    rec_h: Optional[Dict[str, Any]],
    rec_iso: Optional[Dict[str, Any]],
    rec_mix: Optional[Dict[str, Any]],
    scope: str,
    overall_metric: str,
    baseline_mode: str,
    chance_level: float,
    min_denom: float,
) -> Dict[str, Any]:
    """Compute all single-seed transfer metrics for one scope ('overall', '64', '96', '128')."""
    # Baseline A0
    if baseline_mode == "chance" or (baseline_mode == "auto" and rec_iso is None):
        a0_v = float(chance_level)
        a0_h = float(chance_level)
        a0_iso = float(chance_level)
        c0_v = float("nan")
        c0_h = float("nan")
        cai_0 = 0.0
        baseline_source = f"chance ({chance_level*100:.1f}%)"
    elif rec_iso is not None:
        a0_v, a0_h = extract_acc_pair(rec_iso["summary"], scope, overall_metric)
        a0_iso = float(rec_iso["summary"].get("isolated_acc", float("nan")))
        c0_v = a0_iso - a0_v if not math.isnan(a0_iso) else float("nan")
        c0_h = a0_iso - a0_h if not math.isnan(a0_iso) else float("nan")
        cai_0 = (a0_v - a0_h) / (a0_v + a0_h) if (a0_v + a0_h) > 0 else 0.0
        baseline_source = "isolated"
    else:
        a0_v = a0_h = a0_iso = c0_v = c0_h = cai_0 = float("nan")
        baseline_source = "missing_isolated"

    # Vertical-trained
    if rec_v is not None:
        a_vv, a_vh = extract_acc_pair(rec_v["summary"], scope, overall_metric)
        iso_v = float(rec_v["summary"].get("isolated_acc", float("nan")))
        cost_vv = iso_v - a_vv if not math.isnan(iso_v) else float("nan")
        cost_vh = iso_v - a_vh if not math.isnan(iso_v) else float("nan")
        cai_v = (a_vv - a_vh) / (a_vv + a_vh) if (a_vv + a_vh) > 0 else float("nan")
    else:
        a_vv = a_vh = iso_v = cost_vv = cost_vh = cai_v = float("nan")

    # Horizontal-trained
    if rec_h is not None:
        a_hv, a_hh = extract_acc_pair(rec_h["summary"], scope, overall_metric)
        iso_h = float(rec_h["summary"].get("isolated_acc", float("nan")))
        cost_hv = iso_h - a_hv if not math.isnan(iso_h) else float("nan")
        cost_hh = iso_h - a_hh if not math.isnan(iso_h) else float("nan")
        cai_h = (a_hv - a_hh) / (a_hv + a_hh) if (a_hv + a_hh) > 0 else float("nan")
    else:
        a_hv = a_hh = iso_h = cost_hv = cost_hh = cai_h = float("nan")

    # Mixed-trained (optional reference row)
    if rec_mix is not None:
        a_mv, a_mh = extract_acc_pair(rec_mix["summary"], scope, overall_metric)
    else:
        a_mv = a_mh = float("nan")

    # Gains (pp as fraction in [-1, 1])
    gain_vv = a_vv - a0_v
    fwt_v_to_h = a_vh - a0_h
    gain_hh = a_hh - a0_h
    fwt_h_to_v = a_hv - a0_v

    ti_v_to_h, unstable_v_to_h = safe_ti(fwt_v_to_h, gain_vv, min_denom=min_denom)
    ti_h_to_v, unstable_h_to_v = safe_ti(fwt_h_to_v, gain_hh, min_denom=min_denom)

    si_v_to_h = 1.0 - ti_v_to_h if not math.isnan(ti_v_to_h) else float("nan")
    si_h_to_v = 1.0 - ti_h_to_v if not math.isnan(ti_h_to_v) else float("nan")

    valid_tis = [x for x in (ti_v_to_h, ti_h_to_v) if not math.isnan(x)]
    mean_ti = float(np.mean(valid_tis)) if valid_tis else float("nan")
    mean_si = 1.0 - mean_ti if not math.isnan(mean_ti) else float("nan")

    valid_fwts = [x for x in (fwt_v_to_h, fwt_h_to_v) if not math.isnan(x)]
    mean_fwt = float(np.mean(valid_fwts)) if valid_fwts else float("nan")

    ta_ti = (ti_v_to_h - ti_h_to_v) if (not math.isnan(ti_v_to_h) and not math.isnan(ti_h_to_v)) else float("nan")
    ta_fwt = (fwt_v_to_h - fwt_h_to_v) if (not math.isnan(fwt_v_to_h) and not math.isnan(fwt_h_to_v)) else float("nan")

    ret_v_to_h = safe_ratio(a_vh, a_vv)
    ret_h_to_v = safe_ratio(a_hv, a_hh)

    # Crowding cost reduction (positive = crowding reduced relative to baseline)
    dcost_vv = c0_v - cost_vv if (not math.isnan(c0_v) and not math.isnan(cost_vv)) else float("nan")
    dcost_vh = c0_h - cost_vh if (not math.isnan(c0_h) and not math.isnan(cost_vh)) else float("nan")
    dcost_hh = c0_h - cost_hh if (not math.isnan(c0_h) and not math.isnan(cost_hh)) else float("nan")
    dcost_hv = c0_v - cost_hv if (not math.isnan(c0_v) and not math.isnan(cost_hv)) else float("nan")

    ti_cost_v_to_h, _ = safe_ti(dcost_vh, dcost_vv, min_denom=min_denom)
    ti_cost_h_to_v, _ = safe_ti(dcost_hv, dcost_hh, min_denom=min_denom)

    return {
        "baseline_source": baseline_source,
        "a0_v": a0_v,
        "a0_h": a0_h,
        "a0_iso": a0_iso,
        "a_vv": a_vv,
        "a_vh": a_vh,
        "a_hv": a_hv,
        "a_hh": a_hh,
        "a_mv": a_mv,
        "a_mh": a_mh,
        "gain_vv": gain_vv,
        "fwt_v_to_h": fwt_v_to_h,
        "gain_hh": gain_hh,
        "fwt_h_to_v": fwt_h_to_v,
        "mean_fwt": mean_fwt,
        "ti_v_to_h": ti_v_to_h,
        "ti_h_to_v": ti_h_to_v,
        "mean_ti": mean_ti,
        "si_v_to_h": si_v_to_h,
        "si_h_to_v": si_h_to_v,
        "mean_si": mean_si,
        "ta_ti": ta_ti,
        "ta_fwt": ta_fwt,
        "ret_v_to_h": ret_v_to_h,
        "ret_h_to_v": ret_h_to_v,
        "cost0_v": c0_v,
        "cost0_h": c0_h,
        "cost_vv": cost_vv,
        "cost_vh": cost_vh,
        "cost_hv": cost_hv,
        "cost_hh": cost_hh,
        "dcost_vv": dcost_vv,
        "dcost_vh": dcost_vh,
        "dcost_hh": dcost_hh,
        "dcost_hv": dcost_hv,
        "ti_cost_v_to_h": ti_cost_v_to_h,
        "ti_cost_h_to_v": ti_cost_h_to_v,
        "cai_0": cai_0,
        "cai_v": cai_v,
        "cai_h": cai_h,
        "unstable_v_to_h": unstable_v_to_h,
        "unstable_h_to_v": unstable_h_to_v,
    }


def make_mean_summary_record(recs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Average numeric scalar keys across seeds to construct a fallback mean baseline record."""
    if not recs:
        return None
    if len(recs) == 1:
        return recs[0]
    scalar_keys = [
        "isolated_acc", "vertical_crowd_mean", "horizontal_crowd_mean",
        "vert_64", "vert_96", "vert_128", "horiz_64", "horiz_96", "horiz_128",
        "cost_v_64", "cost_v_96", "cost_v_128", "cost_h_64", "cost_h_96", "cost_h_128",
        "cai_64", "cai_96", "cai_128", "anisotropy_index",
    ]
    avg_summary: Dict[str, Any] = {}
    for k in scalar_keys:
        vals = [float(r["summary"][k]) for r in recs if k in r["summary"] and r["summary"][k] is not None]
        if vals:
            avg_summary[k] = float(np.mean(vals))
    # Average nested by_orientation / by_orientation_spacing
    for nested_key in ("by_orientation", "by_orientation_spacing"):
        sub_keys = set()
        for r in recs:
            sub_keys.update(r["summary"].get(nested_key, {}).keys())
        if sub_keys:
            avg_summary[nested_key] = {}
            for sk in sub_keys:
                vals = [float(r["summary"][nested_key][sk]) for r in recs if sk in r["summary"].get(nested_key, {})]
                if vals:
                    avg_summary[nested_key][sk] = float(np.mean(vals))
    return {
        "run_name": f"mean_of_{len(recs)}_runs",
        "architecture": recs[0]["architecture"],
        "fine_regime": recs[0]["fine_regime"],
        "regime_group": recs[0]["regime_group"],
        "train_orientation": recs[0]["train_orientation"],
        "seed": -1,
        "summary": avg_summary,
    }


def compute_panel_metrics(
    records: List[Dict[str, Any]],
    arch: str,
    regime: str,
    overall_metric: str = "crowd_mean",
    baseline_mode: str = "auto",
    chance_level: float = 0.02,
    min_denom: float = 0.02,
    orientation_pair: str = "cardinal",
    allowed_seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Compute aggregated (multi-seed) metrics across all scopes for one (arch, regime) panel."""
    v_ori = "vertical_angled" if orientation_pair == "angled" else "vertical"
    h_ori = "horizontal_angled" if orientation_pair == "angled" else "horizontal"

    # Match oriented runs strictly to the requested regime
    panel_recs = [
        r for r in records
        if r["architecture"] == arch
        and match_regime(r, regime)
        and (allowed_seeds is None or r["seed"] in allowed_seeds)
    ]

    # Match isolated baseline runs: prefer exact regime match; if none found for a
    # developmental sub-regime (e.g. 'continuous_curriculum'), fall back to any
    # developmental ('biomimetic' group) isolated baseline (e.g. 'isolated_*_curriculum_*').
    iso_exact = [r for r in panel_recs if r["train_orientation"] == "isolated"]
    if iso_exact:
        iso_recs = iso_exact
    elif regime.lower().strip() != "standard":
        iso_recs = [
            r for r in records
            if r["architecture"] == arch
            and r["train_orientation"] == "isolated"
            and r["regime_group"] == "biomimetic"
            and (allowed_seeds is None or r["seed"] in allowed_seeds)
        ]
    else:
        iso_recs = []

    by_ori_seed: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    by_ori_all: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in panel_recs:
        ori = r["train_orientation"]
        if ori and ori != "isolated":
            by_ori_seed[ori][r["seed"]].append(r)
            by_ori_all[ori].append(r)
    for r in iso_recs:
        by_ori_seed["isolated"][r["seed"]].append(r)
        by_ori_all["isolated"].append(r)

    # Deduplicate same (ori, seed) by averaging if duplicate timestamps exist
    def pick_seed_rec(ori: str, seed: int) -> Optional[Dict[str, Any]]:
        lst = by_ori_seed.get(ori, {}).get(seed, [])
        if not lst:
            return None
        return make_mean_summary_record(lst)

    seeds = sorted(set(by_ori_seed[v_ori].keys()) | set(by_ori_seed[h_ori].keys()))
    iso_mean_rec = make_mean_summary_record(by_ori_all["isolated"])

    scopes = ("overall", "64", "96", "128")
    per_scope_agg: Dict[str, Any] = {}

    numeric_keys = [
        "a0_v", "a0_h", "a0_iso", "a_vv", "a_vh", "a_hv", "a_hh", "a_mv", "a_mh",
        "gain_vv", "fwt_v_to_h", "gain_hh", "fwt_h_to_v", "mean_fwt",
        "ti_v_to_h", "ti_h_to_v", "mean_ti", "si_v_to_h", "si_h_to_v", "mean_si",
        "ta_ti", "ta_fwt", "ret_v_to_h", "ret_h_to_v",
        "cost0_v", "cost0_h", "cost_vv", "cost_vh", "cost_hv", "cost_hh",
        "dcost_vv", "dcost_vh", "dcost_hh", "dcost_hv",
        "ti_cost_v_to_h", "ti_cost_h_to_v", "cai_0", "cai_v", "cai_h",
    ]

    for scope in scopes:
        seed_results = []
        if seeds:
            for sd in seeds:
                rv = pick_seed_rec(v_ori, sd)
                rh = pick_seed_rec(h_ori, sd)
                riso = pick_seed_rec("isolated", sd) or iso_mean_rec
                rmix = pick_seed_rec("mixed", sd)
                res = compute_scope_metrics_for_seed(
                    rv, rh, riso, rmix,
                    scope=scope,
                    overall_metric=overall_metric,
                    baseline_mode=baseline_mode,
                    chance_level=chance_level,
                    min_denom=min_denom,
                )
                res["seed"] = sd
                seed_results.append(res)
        else:
            # No V or H runs found for this panel (still compute A0 if present)
            res = compute_scope_metrics_for_seed(
                None, None, iso_mean_rec, make_mean_summary_record(by_ori_all["mixed"]),
                scope=scope,
                overall_metric=overall_metric,
                baseline_mode=baseline_mode,
                chance_level=chance_level,
                min_denom=min_denom,
            )
            res["seed"] = -1
            seed_results.append(res)

        agg: Dict[str, Any] = {}
        for k in numeric_keys:
            agg[k] = agg_stats([sr[k] for sr in seed_results])

        # Also check if V and H exist on disjoint seeds; if so, compute cross-seed mean TI/TA cleanly
        if math.isnan(agg["ta_ti"]["mean"]) and not math.isnan(agg["ti_v_to_h"]["mean"]) and not math.isnan(agg["ti_h_to_v"]["mean"]):
            agg["ta_ti"] = agg_stats([agg["ti_v_to_h"]["mean"] - agg["ti_h_to_v"]["mean"]])
        if math.isnan(agg["ta_fwt"]["mean"]) and not math.isnan(agg["fwt_v_to_h"]["mean"]) and not math.isnan(agg["fwt_h_to_v"]["mean"]):
            agg["ta_fwt"] = agg_stats([agg["fwt_v_to_h"]["mean"] - agg["fwt_h_to_v"]["mean"]])

        agg["unstable_v_to_h"] = any(sr["unstable_v_to_h"] for sr in seed_results if not math.isnan(sr["gain_vv"]))
        agg["unstable_h_to_v"] = any(sr["unstable_h_to_v"] for sr in seed_results if not math.isnan(sr["gain_hh"]))
        agg["collapsed_v_seeds"] = [sr["seed"] for sr in seed_results if not math.isnan(sr["gain_vv"]) and sr["gain_vv"] <= 1e-8]
        agg["collapsed_h_seeds"] = [sr["seed"] for sr in seed_results if not math.isnan(sr["gain_hh"]) and sr["gain_hh"] <= 1e-8]
        agg["baseline_source"] = seed_results[0]["baseline_source"]
        agg["per_seed"] = seed_results
        per_scope_agg[scope] = agg

    return {
        "architecture": arch,
        "arch_display": ARCH_DISPLAY_NAMES.get(arch, arch),
        "regime": regime,
        "orientation_pair": orientation_pair,
        "seeds": seeds,
        "n_isolated": len(by_ori_all["isolated"]),
        "n_vertical": len(by_ori_all[v_ori]),
        "n_horizontal": len(by_ori_all[h_ori]),
        "n_mixed": len(by_ori_all["mixed"]),
        "matched_runs": {
            "isolated": [r["run_name"] for r in by_ori_all["isolated"]],
            "vertical": [r["run_name"] for r in by_ori_all[v_ori]],
            "horizontal": [r["run_name"] for r in by_ori_all[h_ori]],
            "mixed": [r["run_name"] for r in by_ori_all["mixed"]],
        },
        "scopes": per_scope_agg,
    }


# -----------------------------------------------------------------------------
# 4. FORMATTING HELPERS & COLOR CONTRAST
# -----------------------------------------------------------------------------

def fmt_pct(stat: Dict[str, Any], show_sd: bool = True, decimals: int = 1) -> str:
    m = stat["mean"]
    if math.isnan(m):
        return "N/A"
    sd_thresh = 0.5 * (10 ** (-decimals)) / 100.0
    if show_sd and stat["n"] > 1 and stat["sd"] >= sd_thresh:
        return f"{m*100:.{decimals}f}±{stat['sd']*100:.{decimals}f}%"
    return f"{m*100:.{decimals}f}%"


def fmt_pp(stat: Dict[str, Any], show_sd: bool = False, decimals: int = 1) -> str:
    m = stat["mean"]
    if math.isnan(m):
        return "N/A"
    sd_thresh = 0.5 * (10 ** (-decimals)) / 100.0
    if show_sd and stat["n"] > 1 and stat["sd"] >= sd_thresh:
        return f"{m*100:+.{decimals}f}±{stat['sd']*100:.{decimals}f} pp"
    return f"{m*100:+.{decimals}f} pp"


def fmt_ti(stat: Dict[str, Any], show_sd: bool = True, decimals: int = 2, unstable: bool = False) -> str:
    m = stat["mean"]
    if math.isnan(m):
        return "N/A"
    star = "*" if unstable else ""
    sd_thresh = 0.5 * (10 ** (-decimals))
    if show_sd and stat["n"] > 1 and stat["sd"] >= sd_thresh:
        return f"{m:.{decimals}f}±{stat['sd']:.{decimals}f}{star}"
    return f"{m:.{decimals}f}{star}"


def fmt_signed(stat: Dict[str, Any], show_sd: bool = True, decimals: int = 2) -> str:
    m = stat["mean"]
    if math.isnan(m):
        return "N/A"
    sd_thresh = 0.5 * (10 ** (-decimals))
    if show_sd and stat["n"] > 1 and stat["sd"] >= sd_thresh:
        return f"{m:+.{decimals}f}±{stat['sd']:.{decimals}f}"
    return f"{m:+.{decimals}f}"


def text_color_for_rgba(rgba) -> str:
    """Return high-contrast text color ('#FFFFFF' or '#111827') for a matplotlib RGBA tuple."""
    r, g, b = rgba[0], rgba[1], rgba[2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#FFFFFF" if lum < 0.48 else "#111827"


# -----------------------------------------------------------------------------
# 5. PUBLICATION FIGURES (6-PANEL TRANSFER MATRICES & SUMMARY PLOTS)
# -----------------------------------------------------------------------------

def _setup_mpl_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _save_fig(fig, path_png: Path, dpi: int = 300, save_pdf: bool = False):
    fig.savefig(path_png, dpi=dpi, bbox_inches="tight")
    if save_pdf:
        fig.savefig(path_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig1_transfer_matrix_6panel(
    panels: Dict[Tuple[str, str], Dict[str, Any]],
    architectures: List[str],
    regimes: List[str],
    regime_labels: Dict[str, str],
    out_png: Path,
    dpi: int = 300,
    save_pdf: bool = False,
):
    """
    Figure 1 (HERO): 6-Panel Confusion-Matrix-Style Cross-Orientation Transfer Matrix (TI).
    Rows = Regimes (2), Columns = Architectures (3).
    Inside each panel: 2x2 Train Orientation x Test Orientation matrix colored by TI,
    annotated with TI (bold), raw accuracy, and gain / FWT (pp).
    """
    _setup_mpl_style()
    n_rows = len(regimes)
    n_cols = len(architectures)

    # Collect global TI range across all panels for a unified color scale
    all_offdiag_ti = []
    baseline_sources = set()
    any_unstable = False
    for r in regimes:
        for a in architectures:
            sc = panels[(a, r)]["scopes"]["overall"]
            baseline_sources.add(sc["baseline_source"])
            for k in ("ti_v_to_h", "ti_h_to_v"):
                val = sc[k]["mean"]
                if not math.isnan(val):
                    all_offdiag_ti.append(val)
            if sc["unstable_v_to_h"] or sc["unstable_h_to_v"]:
                any_unstable = True

    min_ti = min(all_offdiag_ti) if all_offdiag_ti else 0.0
    max_ti = max(all_offdiag_ti) if all_offdiag_ti else 1.0

    has_negative = min_ti < -0.01
    if has_negative:
        cmap = plt.get_cmap("RdYlBu")
        vmin = min(-0.25, math.floor(min_ti * 10) / 10.0)
        vmax = max(1.05, math.ceil(max_ti * 10) / 10.0)
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    else:
        cmap = plt.get_cmap("YlGnBu")
        vmin = 0.0
        vmax = max(1.05, math.ceil(max_ti * 10) / 10.0)
        norm = plt.Normalize(vmin=vmin, vmax=vmax)

    cmap_copy = cmap.copy()
    cmap_copy.set_bad(color="#E5E7EB")

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.4 * n_cols + 1.1, 4.1 * n_rows + 1.5),
        squeeze=False,
    )

    last_im = None
    for ri, reg in enumerate(regimes):
        for ci, arch in enumerate(architectures):
            ax = axes[ri, ci]
            p = panels[(arch, reg)]
            sc = p["scopes"]["overall"]

            # 2x2 Matrix: rows = [Train V, Train H], cols = [Test V, Test H]
            vv_valid = not math.isnan(sc["a_vv"]["mean"])
            hh_valid = not math.isnan(sc["a_hh"]["mean"])
            mat = np.array([
                [1.0 if vv_valid else np.nan, sc["ti_v_to_h"]["mean"]],
                [sc["ti_h_to_v"]["mean"], 1.0 if hh_valid else np.nan],
            ], dtype=float)

            im = ax.imshow(mat, cmap=cmap_copy, norm=norm, aspect="equal")
            last_im = im

            # Clean white cell grid dividers
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Test: Vertical", "Test: Horizontal"], fontweight="medium")
            is_angled = p.get("orientation_pair") == "angled"
            v_lbl = "Train: Vertical-Angled" if is_angled else "Train: Vertical"
            h_lbl = "Train: Horizontal-Angled" if is_angled else "Train: Horizontal"
            if ci == 0:
                ax.set_yticklabels([v_lbl, h_lbl], fontweight="medium")
            else:
                ax.set_yticklabels(["", ""])
                ax.tick_params(axis="y", left=False)

            ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
            ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
            ax.grid(which="minor", color="white", linestyle="-", linewidth=3.0)
            ax.tick_params(which="minor", bottom=False, left=False)
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(1.2)

            # Cell annotations
            cells = [
                # (row, col, is_diag, top_line, acc_stat, delta_stat, delta_label, val_for_color)
                (0, 0, True, "TI = 1.00 (ref)" if vv_valid else "N/A",
                 sc["a_vv"], sc["gain_vv"], "ΔA", mat[0, 0]),
                (0, 1, False, f"TI = {fmt_ti(sc['ti_v_to_h'], unstable=sc['unstable_v_to_h'])}",
                 sc["a_vh"], sc["fwt_v_to_h"], "FWT", mat[0, 1]),
                (1, 0, False, f"TI = {fmt_ti(sc['ti_h_to_v'], unstable=sc['unstable_h_to_v'])}",
                 sc["a_hv"], sc["fwt_h_to_v"], "FWT", mat[1, 0]),
                (1, 1, True, "TI = 1.00 (ref)" if hh_valid else "N/A",
                 sc["a_hh"], sc["gain_hh"], "ΔA", mat[1, 1]),
            ]

            for r_idx, c_idx, is_diag, top_txt, acc_st, d_st, d_lbl, color_val in cells:
                if math.isnan(color_val):
                    txt_col = "#4B5563"
                else:
                    txt_col = text_color_for_rgba(cmap_copy(norm(color_val)))

                if is_diag:
                    # Subtle dashed inner border marking trained diagonal reference
                    rect = Rectangle(
                        (c_idx - 0.46, r_idx - 0.46), 0.92, 0.92,
                        fill=False, edgecolor=txt_col, linestyle="--", linewidth=1.1, alpha=0.55,
                    )
                    ax.add_patch(rect)

                if math.isnan(acc_st["mean"]):
                    ax.text(c_idx, r_idx, "N/A", ha="center", va="center",
                            fontsize=11, fontweight="bold", color=txt_col)
                else:
                    ax.text(
                        c_idx, r_idx - 0.16, top_txt,
                        ha="center", va="center",
                        fontsize=11.5 if not is_diag else 10.0,
                        fontweight="bold",
                        color=txt_col,
                    )
                    ax.text(
                        c_idx, r_idx + 0.08, f"Acc: {fmt_pct(acc_st, show_sd=True)}",
                        ha="center", va="center",
                        fontsize=8.8, color=txt_col, alpha=0.95,
                    )
                    ax.text(
                        c_idx, r_idx + 0.27, f"{d_lbl}: {fmt_pp(d_st, show_sd=False)}",
                        ha="center", va="center",
                        fontsize=8.5, color=txt_col, alpha=0.90,
                    )

            # Column title on top row; Panel metric strip above each panel
            mean_ti_s = fmt_ti(sc["mean_ti"], show_sd=False)
            mean_si_s = fmt_ti(sc["mean_si"], show_sd=False)
            ta_s = fmt_signed(sc["ta_ti"], show_sd=False)
            n_seed_str = f"n={len(p['seeds'])}" if p["seeds"] else "n=0"

            if ri == 0:
                ax.set_title(
                    f"{p['arch_display']}\n"
                    f"Mean TI={mean_ti_s} | SI={mean_si_s} | TA={ta_s} ({n_seed_str})",
                    fontsize=10.2, fontweight="bold", pad=10,
                )
            else:
                ax.set_title(
                    f"Mean TI={mean_ti_s} | SI={mean_si_s} | TA={ta_s} ({n_seed_str})",
                    fontsize=9.5, fontweight="medium", pad=8, color="#1F2937",
                )

            if ci == 0:
                ax.set_ylabel(
                    format_regime_ylabel(regime_labels[reg]),
                    fontsize=11.0, fontweight="bold", labelpad=12, color="#111827",
                )

    fig.suptitle(
        "Cross-Orientation Transfer Matrix (6 Conditions: Architecture × Training Regime)",
        fontsize=14, fontweight="bold", y=0.99,
    )

    fig.subplots_adjust(left=0.11, right=0.88, top=0.87, bottom=0.10, wspace=0.14, hspace=0.28)
    cbar_ax = fig.add_axes([0.905, 0.14, 0.022, 0.70])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Transfer Index (TI = ΔAcc_untrained / ΔAcc_trained)", fontsize=10, fontweight="bold", labelpad=10)

    bs_text = ", ".join(sorted(baseline_sources))
    footnote = (
        f"Baseline A₀: {bs_text}  |  Diagonal = Trained orientation (TI = 1.00 reference)  |  "
        f"Off-diagonal = Cross-orientation transfer (TI, Acc, FWT = ΔAcc vs A₀)  |  "
        f"SI = 1 − TI  |  TA = TI(V→H) − TI(H→V)"
    )
    if any_unstable:
        footnote += "  |  * Small trained gain (<2 pp); inspect raw ΔA/FWT"
    fig.text(0.50, 0.02, footnote, ha="center", va="center", fontsize=8.4, color="#4B5563")

    _save_fig(fig, out_png, dpi=dpi, save_pdf=save_pdf)


def plot_fig2_accuracy_matrix_6panel(
    panels: Dict[Tuple[str, str], Dict[str, Any]],
    architectures: List[str],
    regimes: List[str],
    regime_labels: Dict[str, str],
    out_png: Path,
    dpi: int = 300,
    save_pdf: bool = False,
):
    """
    Figure 2: 6-Panel Raw Accuracy Matrix (3x2 or 4x2 with Isolated A₀ baseline & optional Mixed row).
    Shows raw crowded accuracies (%) and gains relative to A₀ (pp).
    """
    _setup_mpl_style()
    n_rows = len(regimes)
    n_cols = len(architectures)

    has_mixed = any(panels[(a, r)]["n_mixed"] > 0 for r in regimes for a in architectures)
    is_angled = any(panels[(a, r)].get("orientation_pair") == "angled" for r in regimes for a in architectures)
    row_labels = [
        "Isolated (A₀)",
        "Train: Vertical-Angled" if is_angled else "Train: Vertical",
        "Train: Horizontal-Angled" if is_angled else "Train: Horizontal",
    ]
    if has_mixed:
        row_labels.append("Train: Mixed")

    # Shared accuracy color scale
    all_accs = []
    for r in regimes:
        for a in architectures:
            sc = panels[(a, r)]["scopes"]["overall"]
            for k in ("a0_v", "a0_h", "a_vv", "a_vh", "a_hv", "a_hh", "a_mv", "a_mh"):
                v = sc[k]["mean"]
                if not math.isnan(v):
                    all_accs.append(v * 100.0)
    vmin = 0.0
    vmax = max(60.0, min(100.0, math.ceil((max(all_accs) if all_accs else 80.0) / 10.0) * 10.0))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#E5E7EB")
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    n_mat_rows = len(row_labels)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.2 * n_cols + 1.1, (1.35 * n_mat_rows + 0.9) * n_rows + 1.4),
        squeeze=False,
    )

    last_im = None
    for ri, reg in enumerate(regimes):
        for ci, arch in enumerate(architectures):
            ax = axes[ri, ci]
            p = panels[(arch, reg)]
            sc = p["scopes"]["overall"]

            rows_data = [
                (sc["a0_v"], sc["a0_h"], None, None, "Baseline"),
                (sc["a_vv"], sc["a_vh"], sc["gain_vv"], sc["fwt_v_to_h"], "V"),
                (sc["a_hv"], sc["a_hh"], sc["fwt_h_to_v"], sc["gain_hh"], "H"),
            ]
            if has_mixed:
                dmv = {"mean": sc["a_mv"]["mean"] - sc["a0_v"]["mean"], "sd": 0.0, "n": 1}
                dmh = {"mean": sc["a_mh"]["mean"] - sc["a0_h"]["mean"], "sd": 0.0, "n": 1}
                rows_data.append((sc["a_mv"], sc["a_mh"], dmv, dmh, "M"))

            mat = np.array([
                [r_v["mean"] * 100.0, r_h["mean"] * 100.0] for (r_v, r_h, _, _, _) in rows_data
            ], dtype=float)

            im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
            last_im = im

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Test: Vertical", "Test: Horizontal"], fontweight="medium")
            ax.set_yticks(list(range(n_mat_rows)))
            if ci == 0:
                ax.set_yticklabels(row_labels, fontweight="medium")
            else:
                ax.set_yticklabels([""] * n_mat_rows)
                ax.tick_params(axis="y", left=False)

            ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
            ax.set_yticks([i - 0.5 for i in range(n_mat_rows + 1)], minor=True)
            ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
            ax.tick_params(which="minor", bottom=False, left=False)
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")

            # Horizontal divider separating A0 baseline row from trained rows
            ax.axhline(0.5, color="#111827", linewidth=1.8, linestyle="-")

            for r_idx, (st_v, st_h, d_v, d_h, tag) in enumerate(rows_data):
                for c_idx, (st, dst) in enumerate([(st_v, d_v), (st_h, d_h)]):
                    val = mat[r_idx, c_idx]
                    txt_col = "#4B5563" if math.isnan(val) else text_color_for_rgba(cmap(norm(val)))
                    if math.isnan(val):
                        ax.text(c_idx, r_idx, "N/A", ha="center", va="center",
                                fontsize=10, fontweight="bold", color=txt_col)
                    else:
                        if dst is None:
                            sub = f"({sc['baseline_source']})"
                        else:
                            sub = f"({fmt_pp(dst)})"
                        ax.text(c_idx, r_idx - 0.11, fmt_pct(st, show_sd=True),
                                ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_col)
                        ax.text(c_idx, r_idx + 0.19, sub,
                                ha="center", va="center", fontsize=8.3, color=txt_col, alpha=0.92)

            if ri == 0:
                ax.set_title(p["arch_display"], fontsize=11.5, fontweight="bold", pad=10)
            if ci == 0:
                ax.set_ylabel(format_regime_ylabel(regime_labels[reg]), fontsize=11.0, fontweight="bold", labelpad=12)

    fig.suptitle(
        "Raw Crowding Accuracy & Gain vs. Pre-Training Baseline (A₀) Across 6 Conditions",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    fig.subplots_adjust(left=0.12, right=0.88, top=0.90, bottom=0.07, wspace=0.14, hspace=0.22)
    cbar_ax = fig.add_axes([0.905, 0.12, 0.022, 0.74])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Crowded Classification Accuracy (%)", fontsize=10, fontweight="bold", labelpad=10)

    _save_fig(fig, out_png, dpi=dpi, save_pdf=save_pdf)


def plot_fig3_spacing_transfer_matrix_6panel(
    panels: Dict[Tuple[str, str], Dict[str, Any]],
    architectures: List[str],
    regimes: List[str],
    regime_labels: Dict[str, str],
    out_png: Path,
    dpi: int = 300,
    save_pdf: bool = False,
):
    """
    Figure 3: 6-Panel Spacing-Resolved Transfer Matrix (2x6 inside each panel).
    Rows = [Train: V, Train: H]
    Cols = [Test V: 64px, 96px, 128px | Test H: 64px, 96px, 128px]
    Reveals how Transfer Index (TI_64, TI_96, TI_128) varies with crowding severity.
    """
    _setup_mpl_style()
    n_rows = len(regimes)
    n_cols = len(architectures)
    spacings = ("64", "96", "128")

    all_ti = []
    for r in regimes:
        for a in architectures:
            for sp in spacings:
                sc = panels[(a, r)]["scopes"][sp]
                for k in ("ti_v_to_h", "ti_h_to_v"):
                    v = sc[k]["mean"]
                    if not math.isnan(v):
                        all_ti.append(v)

    min_ti = min(all_ti) if all_ti else 0.0
    max_ti = max(all_ti) if all_ti else 1.0
    if min_ti < -0.01:
        cmap = plt.get_cmap("RdYlBu").copy()
        norm = TwoSlopeNorm(
            vmin=min(-0.25, math.floor(min_ti * 10) / 10.0),
            vcenter=0.0,
            vmax=max(1.05, math.ceil(max_ti * 10) / 10.0),
        )
    else:
        cmap = plt.get_cmap("YlGnBu").copy()
        norm = plt.Normalize(vmin=0.0, vmax=max(1.05, math.ceil(max_ti * 10) / 10.0))
    cmap.set_bad(color="#E5E7EB")

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5.4 * n_cols + 1.1, 3.0 * n_rows + 1.5),
        squeeze=False,
    )

    col_labels = ["V\n64px", "V\n96px", "V\n128px", "H\n64px", "H\n96px", "H\n128px"]
    last_im = None

    for ri, reg in enumerate(regimes):
        for ci, arch in enumerate(architectures):
            ax = axes[ri, ci]
            p = panels[(arch, reg)]

            mat = np.full((2, 6), np.nan, dtype=float)
            txt_grid: List[List[Tuple[str, str, bool]]] = [[("", "", False) for _ in range(6)] for _ in range(2)]

            for j, sp in enumerate(spacings):
                sc = p["scopes"][sp]
                # Row 0: Train V -> Test V (ref) & Test H (TI_{V->H})
                if not math.isnan(sc["a_vv"]["mean"]):
                    mat[0, j] = 1.0
                    txt_grid[0][j] = ("1.00", fmt_pp(sc["gain_vv"], decimals=0), True)
                else:
                    txt_grid[0][j] = ("N/A", "", True)

                if not math.isnan(sc["ti_v_to_h"]["mean"]):
                    mat[0, j + 3] = sc["ti_v_to_h"]["mean"]
                    txt_grid[0][j + 3] = (
                        fmt_ti(sc["ti_v_to_h"], show_sd=False, unstable=sc["unstable_v_to_h"]),
                        fmt_pp(sc["fwt_v_to_h"], decimals=0),
                        False,
                    )
                else:
                    txt_grid[0][j + 3] = ("N/A", "", False)

                # Row 1: Train H -> Test V (TI_{H->V}) & Test H (ref)
                if not math.isnan(sc["ti_h_to_v"]["mean"]):
                    mat[1, j] = sc["ti_h_to_v"]["mean"]
                    txt_grid[1][j] = (
                        fmt_ti(sc["ti_h_to_v"], show_sd=False, unstable=sc["unstable_h_to_v"]),
                        fmt_pp(sc["fwt_h_to_v"], decimals=0),
                        False,
                    )
                else:
                    txt_grid[1][j] = ("N/A", "", False)

                if not math.isnan(sc["a_hh"]["mean"]):
                    mat[1, j + 3] = 1.0
                    txt_grid[1][j + 3] = ("1.00", fmt_pp(sc["gain_hh"], decimals=0), True)
                else:
                    txt_grid[1][j + 3] = ("N/A", "", True)

            im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
            last_im = im

            ax.set_xticks(range(6))
            ax.set_xticklabels(col_labels, fontsize=8.5, fontweight="medium")
            ax.set_yticks([0, 1])
            if ci == 0:
                ax.set_yticklabels(["Train: V", "Train: H"], fontweight="bold")
            else:
                ax.set_yticklabels(["", ""])
                ax.tick_params(axis="y", left=False)

            ax.set_xticks([i - 0.5 for i in range(7)], minor=True)
            ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
            ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
            ax.tick_params(which="minor", bottom=False, left=False)
            # Bold vertical split between Test V block and Test H block
            ax.axvline(2.5, color="#111827", linewidth=2.4)

            for r_idx in range(2):
                for c_idx in range(6):
                    top_s, bot_s, is_ref = txt_grid[r_idx][c_idx]
                    val = mat[r_idx, c_idx]
                    txt_col = "#4B5563" if math.isnan(val) else text_color_for_rgba(cmap(norm(val)))
                    ax.text(
                        c_idx, r_idx - (0.14 if bot_s else 0.0), top_s,
                        ha="center", va="center",
                        fontsize=9.2 if not is_ref else 8.4,
                        fontweight="bold" if not is_ref else "normal",
                        color=txt_col,
                    )
                    if bot_s:
                        ax.text(
                            c_idx, r_idx + 0.22, bot_s,
                            ha="center", va="center",
                            fontsize=7.3, color=txt_col, alpha=0.88,
                        )

            if ri == 0:
                ax.set_title(p["arch_display"], fontsize=11.5, fontweight="bold", pad=10)
            if ci == 0:
                ax.set_ylabel(format_regime_ylabel(regime_labels[reg]), fontsize=10.5, fontweight="bold", labelpad=10)

    fig.suptitle(
        "Spacing-Resolved Cross-Orientation Transfer Matrix (TI₆₄, TI₉₆, TI₁₂₈ & ΔAcc)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    fig.subplots_adjust(left=0.09, right=0.89, top=0.88, bottom=0.12, wspace=0.12, hspace=0.28)
    cbar_ax = fig.add_axes([0.908, 0.14, 0.018, 0.72])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Transfer Index (TI)", fontsize=10, fontweight="bold", labelpad=8)

    fig.text(
        0.50, 0.025,
        "Left 3 columns = Test Vertical (64/96/128 px)  |  Right 3 columns = Test Horizontal (64/96/128 px)  |  "
        "Diagonal blocks = Trained reference (TI=1.00, ΔA)  |  Off-diagonal blocks = Transfer (TI, FWT)",
        ha="center", va="center", fontsize=8.3, color="#4B5563",
    )

    _save_fig(fig, out_png, dpi=dpi, save_pdf=save_pdf)


def plot_fig4_summary_comparison(
    panels: Dict[Tuple[str, str], Dict[str, Any]],
    architectures: List[str],
    regimes: List[str],
    regime_labels: Dict[str, str],
    out_png: Path,
    dpi: int = 300,
    save_pdf: bool = False,
):
    """
    Figure 4: 3-Panel Comparative Summary
      (A) Mean Transfer Index (TI) across Architectures × Regimes (with V->H & H->V markers)
      (B) Transfer Asymmetry (TA = TI_{V->H} - TI_{H->V})
      (C) Spacing-Dependent Transfer Curve (TI_64 -> TI_96 -> TI_128)
    """
    _setup_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    x = np.arange(len(architectures))
    width = 0.34 if len(regimes) == 2 else 0.72 / max(1, len(regimes))
    reg_colors = ["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6"]

    # --- Panel A: Mean TI grouped bars + directional markers ---
    ax = axes[0]
    a_tops = [1.0]
    a_bots = [0.0]
    for ri, reg in enumerate(regimes):
        offset = (ri - (len(regimes) - 1) / 2.0) * width
        means = [panels[(a, reg)]["scopes"]["overall"]["mean_ti"]["mean"] for a in architectures]
        sds = [panels[(a, reg)]["scopes"]["overall"]["mean_ti"]["sd"] for a in architectures]
        v2h = [panels[(a, reg)]["scopes"]["overall"]["ti_v_to_h"]["mean"] for a in architectures]
        h2v = [panels[(a, reg)]["scopes"]["overall"]["ti_h_to_v"]["mean"] for a in architectures]

        clean_means = [0.0 if math.isnan(v) else v for v in means]
        clean_sds = [0.0 if math.isnan(v) else v for v in sds]
        bars = ax.bar(
            x + offset, clean_means, width=width * 0.88, yerr=clean_sds, capsize=3,
            color=reg_colors[ri % len(reg_colors)], alpha=0.82,
            edgecolor="#1F2937", linewidth=0.8, label=regime_labels[reg],
        )
        # Overlay V->H (triangle up) and H->V (triangle down)
        for xi, (u, d) in enumerate(zip(v2h, h2v)):
            if not math.isnan(u):
                ax.scatter(xi + offset - width * 0.14, u, marker="^", s=32, color="#111827", zorder=5,
                           label="V→H" if (ri == 0 and xi == 0) else None)
                a_tops.append(u)
                a_bots.append(u)
            if not math.isnan(d):
                ax.scatter(xi + offset + width * 0.14, d, marker="v", s=32, color="#DC2626", zorder=5,
                           label="H→V" if (ri == 0 and xi == 0) else None)
                a_tops.append(d)
                a_bots.append(d)

        for bar, m, sd, u, d in zip(bars, means, clean_sds, v2h, h2v):
            if not math.isnan(m):
                pts = [m + sd]
                if not math.isnan(u):
                    pts.append(u)
                if not math.isnan(d):
                    pts.append(d)
                label_y = max(max(pts), 0.0) + 0.035
                a_tops.append(label_y + 0.06)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0, label_y,
                    f"{m:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                )

    ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(0.0, color="#111827", linewidth=0.9)
    ax.set_ylim(min(0.0, min(a_bots) - 0.08), max(1.12, max(a_tops) * 1.06))
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_DISPLAY_NAMES.get(a, a) for a in architectures], rotation=12, ha="right")
    ax.set_ylabel("Transfer Index (TI)", fontweight="bold")
    ax.set_title("A. Overall Transfer Index (TI)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.8, frameon=True, loc="upper left", ncol=2)

    # --- Panel B: Transfer Asymmetry (TA = TI_{V->H} - TI_{H->V}) ---
    ax = axes[1]
    all_ta_vals = []
    for reg in regimes:
        for a in architectures:
            v = panels[(a, reg)]["scopes"]["overall"]["ta_ti"]["mean"]
            s = panels[(a, reg)]["scopes"]["overall"]["ta_ti"]["sd"]
            if not math.isnan(v):
                all_ta_vals.append(v + (0.0 if math.isnan(s) else s))
                all_ta_vals.append(v - (0.0 if math.isnan(s) else s))
    ta_max = max(all_ta_vals + [0.02])
    ta_min = min(all_ta_vals + [0.0])
    ta_span = max(ta_max - ta_min, 0.05)

    for ri, reg in enumerate(regimes):
        offset = (ri - (len(regimes) - 1) / 2.0) * width
        tas = [panels[(a, reg)]["scopes"]["overall"]["ta_ti"]["mean"] for a in architectures]
        sds = [panels[(a, reg)]["scopes"]["overall"]["ta_ti"]["sd"] for a in architectures]
        clean_tas = [0.0 if math.isnan(v) else v for v in tas]
        clean_sds = [0.0 if math.isnan(v) else v for v in sds]
        bars = ax.bar(
            x + offset, clean_tas, width=width * 0.88, yerr=clean_sds, capsize=3,
            color=reg_colors[ri % len(reg_colors)], alpha=0.82,
            edgecolor="#1F2937", linewidth=0.8, label=regime_labels[reg],
        )
        for bar, v, sd in zip(bars, tas, clean_sds):
            if not math.isnan(v):
                va = "bottom" if v >= 0 else "top"
                dy = (sd + 0.045 * ta_span) if v >= 0 else -(sd + 0.045 * ta_span)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0, v + dy,
                    f"{v:+.2f}", ha="center", va=va, fontsize=8.3, fontweight="bold",
                )

    ax.axhline(0.0, color="#111827", linewidth=1.1)
    y_lo = (ta_min - 0.22 * ta_span) if ta_min < 0 else 0.0
    y_hi = ta_max + 0.28 * ta_span
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_DISPLAY_NAMES.get(a, a) for a in architectures], rotation=12, ha="right")
    ax.set_ylabel("TA = TI(V→H) − TI(H→V)", fontweight="bold")
    ax.set_title("B. Transfer Asymmetry (TA)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.0, frameon=True, loc="lower right" if ta_min >= 0 else "best")

    # --- Panel C: Spacing-dependent Mean TI (64px -> 96px -> 128px) ---
    ax = axes[2]
    sp_x = [64, 96, 128]
    arch_colors = {
        "baseline": "#64748B",
        "extended_vonenet": "#059669",
        "vonenet": "#2563EB",
        "cornet_z": "#D97706",
        "cornet_s": "#7C3AED",
        "cornet_z_dn": "#DC2626",
    }
    reg_styles = [("--", "o"), ("-", "s"), (":", "^"), ("-.", "D")]
    c_vals = []
    for ri, reg in enumerate(regimes):
        ls, mk = reg_styles[ri % len(reg_styles)]
        for a in architectures:
            ys = [panels[(a, reg)]["scopes"][str(s)]["mean_ti"]["mean"] for s in sp_x]
            if all(math.isnan(v) for v in ys):
                continue
            c_vals.extend([v for v in ys if not math.isnan(v)])
            ax.plot(
                sp_x, ys, linestyle=ls, marker=mk, linewidth=2.0, markersize=6,
                color=arch_colors.get(a, "#111827"),
                label=f"{ARCH_DISPLAY_NAMES.get(a, a)} ({regime_labels[reg]})",
            )

    ax.axhline(1.0, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.7)
    if c_vals:
        c_lo = min(0.0, min(c_vals) - 0.08)
        c_hi = max(1.08, max(c_vals) + 0.30)
        ax.set_ylim(c_lo, c_hi)
    ax.set_xticks(sp_x)
    ax.set_xticklabels(["64 px\n(Tight)", "96 px\n(Mid)", "128 px\n(Wide)"])
    ax.set_ylabel("Mean Transfer Index (TI)", fontweight="bold")
    ax.set_title("C. Transfer vs. Crowding Spacing", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.2, frameon=True, loc="upper left", framealpha=0.92)

    fig.suptitle(
        "Cross-Orientation Transfer Comparison Across Architectures, Regimes & Spacings",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, out_png, dpi=dpi, save_pdf=save_pdf)


def plot_fig5_combined_4x2_transfer_matrix_6panel(
    panels_cardinal: Dict[Tuple[str, str], Dict[str, Any]],
    panels_angled: Dict[Tuple[str, str], Dict[str, Any]],
    architectures: List[str],
    regimes: List[str],
    regime_labels: Dict[str, str],
    out_png: Path,
    dpi: int = 300,
    save_pdf: bool = False,
):
    """
    Figure 5 (BONUS 4x2): 6-Panel Combined Cardinal + Angled Transfer Matrix.
    Each of the 6 panels has 4 rows:
      [Train: Vertical, Train: Vertical-Angled, Train: Horizontal, Train: Horizontal-Angled]
    and 2 columns: [Test: Vertical, Test: Horizontal].
    Directly visualizes how angular jitter unlocks cross-orientation transfer.
    """
    _setup_mpl_style()
    n_rows = len(regimes)
    n_cols = len(architectures)

    all_off = []
    for pset in (panels_cardinal, panels_angled):
        for r in regimes:
            for a in architectures:
                sc = pset[(a, r)]["scopes"]["overall"]
                for k in ("ti_v_to_h", "ti_h_to_v"):
                    v = sc[k]["mean"]
                    if not math.isnan(v):
                        all_off.append(v)

    min_ti = min(all_off) if all_off else 0.0
    max_ti = max(all_off) if all_off else 1.0
    if min_ti < -0.01:
        cmap = plt.get_cmap("RdYlBu").copy()
        norm = TwoSlopeNorm(
            vmin=min(-0.25, math.floor(min_ti * 10) / 10.0),
            vcenter=0.0,
            vmax=max(1.05, math.ceil(max_ti * 10) / 10.0),
        )
    else:
        cmap = plt.get_cmap("YlGnBu").copy()
        norm = plt.Normalize(vmin=0.0, vmax=max(1.05, math.ceil(max_ti * 10) / 10.0))
    cmap.set_bad(color="#E5E7EB")

    row_labels = [
        "Train: Vertical",
        "Train: Vert-Angled",
        "Train: Horizontal",
        "Train: Horiz-Angled",
    ]
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.4 * n_cols + 1.2, 5.2 * n_rows + 1.5),
        squeeze=False,
    )

    last_im = None
    for ri, reg in enumerate(regimes):
        for ci, arch in enumerate(architectures):
            ax = axes[ri, ci]
            sc_c = panels_cardinal[(arch, reg)]["scopes"]["overall"]
            sc_a = panels_angled[(arch, reg)]["scopes"]["overall"]

            def _ref(sc, key):
                return 1.0 if not math.isnan(sc[key]["mean"]) else np.nan

            mat = np.array([
                [_ref(sc_c, "a_vv"), sc_c["ti_v_to_h"]["mean"]],
                [_ref(sc_a, "a_vv"), sc_a["ti_v_to_h"]["mean"]],
                [sc_c["ti_h_to_v"]["mean"], _ref(sc_c, "a_hh")],
                [sc_a["ti_h_to_v"]["mean"], _ref(sc_a, "a_hh")],
            ], dtype=float)

            im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
            last_im = im

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Test: Vertical", "Test: Horizontal"], fontweight="medium")
            ax.set_yticks([0, 1, 2, 3])
            if ci == 0:
                ax.set_yticklabels(row_labels, fontweight="medium")
            else:
                ax.set_yticklabels(["", "", "", ""])
                ax.tick_params(axis="y", left=False)

            ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
            ax.set_yticks([-0.5, 0.5, 1.5, 2.5, 3.5], minor=True)
            ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
            ax.tick_params(which="minor", bottom=False, left=False)
            ax.axhline(1.5, color="#111827", linewidth=2.0)

            cell_specs = [
                (0, 0, True, "TI = 1.00 (ref)", sc_c["a_vv"], sc_c["gain_vv"], "ΔA"),
                (0, 1, False, f"TI = {fmt_ti(sc_c['ti_v_to_h'], unstable=sc_c['unstable_v_to_h'])}", sc_c["a_vh"], sc_c["fwt_v_to_h"], "FWT"),
                (1, 0, True, "TI = 1.00 (ref)", sc_a["a_vv"], sc_a["gain_vv"], "ΔA"),
                (1, 1, False, f"TI = {fmt_ti(sc_a['ti_v_to_h'], unstable=sc_a['unstable_v_to_h'])}", sc_a["a_vh"], sc_a["fwt_v_to_h"], "FWT"),
                (2, 0, False, f"TI = {fmt_ti(sc_c['ti_h_to_v'], unstable=sc_c['unstable_h_to_v'])}", sc_c["a_hv"], sc_c["fwt_h_to_v"], "FWT"),
                (2, 1, True, "TI = 1.00 (ref)", sc_c["a_hh"], sc_c["gain_hh"], "ΔA"),
                (3, 0, False, f"TI = {fmt_ti(sc_a['ti_h_to_v'], unstable=sc_a['unstable_h_to_v'])}", sc_a["a_hv"], sc_a["fwt_h_to_v"], "FWT"),
                (3, 1, True, "TI = 1.00 (ref)", sc_a["a_hh"], sc_a["gain_hh"], "ΔA"),
            ]

            for r_idx, c_idx, is_diag, top_txt, acc_st, d_st, d_lbl in cell_specs:
                val = mat[r_idx, c_idx]
                txt_col = "#4B5563" if math.isnan(val) else text_color_for_rgba(cmap(norm(val)))
                if is_diag:
                    ax.add_patch(Rectangle(
                        (c_idx - 0.46, r_idx - 0.44), 0.92, 0.88,
                        fill=False, edgecolor=txt_col, linestyle="--", linewidth=1.0, alpha=0.5,
                    ))
                if math.isnan(acc_st["mean"]):
                    ax.text(c_idx, r_idx, "N/A", ha="center", va="center", fontsize=10, fontweight="bold", color=txt_col)
                else:
                    ax.text(c_idx, r_idx - 0.16, top_txt, ha="center", va="center",
                            fontsize=10.2 if not is_diag else 9.0, fontweight="bold", color=txt_col)
                    ax.text(c_idx, r_idx + 0.16, f"{fmt_pct(acc_st, show_sd=False)} ({d_lbl}: {fmt_pp(d_st)})",
                            ha="center", va="center", fontsize=8.0, color=txt_col, alpha=0.92)

            c_ti = fmt_ti(sc_c["mean_ti"], show_sd=False)
            a_ti = fmt_ti(sc_a["mean_ti"], show_sd=False)
            title_sub = f"Cardinal TI={c_ti}  →  Angled TI={a_ti}"
            if ri == 0:
                ax.set_title(f"{ARCH_DISPLAY_NAMES.get(arch, arch)}\n{title_sub}", fontsize=10.3, fontweight="bold", pad=10)
            else:
                ax.set_title(title_sub, fontsize=9.5, fontweight="medium", pad=8, color="#1F2937")
            if ci == 0:
                ax.set_ylabel(format_regime_ylabel(regime_labels[reg]), fontsize=11.0, fontweight="bold", labelpad=12)

    fig.suptitle(
        "Cardinal vs. Angled Cross-Orientation Transfer Matrix (6 Conditions: Architecture × Regime)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    fig.subplots_adjust(left=0.14, right=0.88, top=0.89, bottom=0.07, wspace=0.14, hspace=0.22)
    cbar_ax = fig.add_axes([0.905, 0.12, 0.022, 0.74])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Transfer Index (TI = ΔAcc_untrained / ΔAcc_trained)", fontsize=10, fontweight="bold", labelpad=10)

    fig.text(
        0.50, 0.018,
        "Top block = Vertical / Vertical-Angled trained  |  Bottom block = Horizontal / Horizontal-Angled trained  |  "
        "Off-diagonal cells highlight transfer unlocked by angular training",
        ha="center", va="center", fontsize=8.4, color="#4B5563",
    )
    _save_fig(fig, out_png, dpi=dpi, save_pdf=save_pdf)


# -----------------------------------------------------------------------------
# 6. CSV & MARKDOWN REPORT GENERATION
# -----------------------------------------------------------------------------

def export_csv_table(
    panels: Dict[Tuple[str, str], Dict[str, Any]],
    architectures: List[str],
    regimes: List[str],
    regime_labels: Dict[str, str],
    out_csv: Path,
):
    fieldnames = [
        "architecture", "arch_display", "regime", "regime_display", "scope", "n_seeds", "baseline_source",
        "a0_v", "a0_h", "a_vv", "a_vh", "a_hv", "a_hh",
        "gain_vv", "fwt_v_to_h", "gain_hh", "fwt_h_to_v", "mean_fwt",
        "ti_v_to_h", "ti_v_to_h_sd", "ti_h_to_v", "ti_h_to_v_sd",
        "mean_ti", "mean_ti_sd", "mean_si", "ta_ti", "ta_fwt",
        "ret_v_to_h", "ret_h_to_v",
        "dcost_vv", "dcost_vh", "dcost_hh", "dcost_hv",
        "unstable_v_to_h", "unstable_h_to_v",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for reg in regimes:
            for arch in architectures:
                p = panels[(arch, reg)]
                for scope in ("overall", "64", "96", "128"):
                    sc = p["scopes"][scope]
                    writer.writerow({
                        "architecture": arch,
                        "arch_display": p["arch_display"],
                        "regime": reg,
                        "regime_display": regime_labels[reg],
                        "scope": scope,
                        "n_seeds": len(p["seeds"]),
                        "baseline_source": sc["baseline_source"],
                        "a0_v": sc["a0_v"]["mean"],
                        "a0_h": sc["a0_h"]["mean"],
                        "a_vv": sc["a_vv"]["mean"],
                        "a_vh": sc["a_vh"]["mean"],
                        "a_hv": sc["a_hv"]["mean"],
                        "a_hh": sc["a_hh"]["mean"],
                        "gain_vv": sc["gain_vv"]["mean"],
                        "fwt_v_to_h": sc["fwt_v_to_h"]["mean"],
                        "gain_hh": sc["gain_hh"]["mean"],
                        "fwt_h_to_v": sc["fwt_h_to_v"]["mean"],
                        "mean_fwt": sc["mean_fwt"]["mean"],
                        "ti_v_to_h": sc["ti_v_to_h"]["mean"],
                        "ti_v_to_h_sd": sc["ti_v_to_h"]["sd"],
                        "ti_h_to_v": sc["ti_h_to_v"]["mean"],
                        "ti_h_to_v_sd": sc["ti_h_to_v"]["sd"],
                        "mean_ti": sc["mean_ti"]["mean"],
                        "mean_ti_sd": sc["mean_ti"]["sd"],
                        "mean_si": sc["mean_si"]["mean"],
                        "ta_ti": sc["ta_ti"]["mean"],
                        "ta_fwt": sc["ta_fwt"]["mean"],
                        "ret_v_to_h": sc["ret_v_to_h"]["mean"],
                        "ret_h_to_v": sc["ret_h_to_v"]["mean"],
                        "dcost_vv": sc["dcost_vv"]["mean"],
                        "dcost_vh": sc["dcost_vh"]["mean"],
                        "dcost_hh": sc["dcost_hh"]["mean"],
                        "dcost_hv": sc["dcost_hv"]["mean"],
                        "unstable_v_to_h": sc["unstable_v_to_h"],
                        "unstable_h_to_v": sc["unstable_h_to_v"],
                    })


def generate_markdown_report(
    panels: Dict[Tuple[str, str], Dict[str, Any]],
    architectures: List[str],
    regimes: List[str],
    regime_labels: Dict[str, str],
    out_md: Path,
    overall_metric: str,
):
    lines = []
    lines.append("# Cross-Orientation Transfer Analysis Report\n")
    lines.append(
        f"Evaluated across **{len(architectures)} architectures × {len(regimes)} regimes = {len(architectures)*len(regimes)} conditions** "
        f"(overall metric: `{overall_metric}`).\n"
    )

    lines.append("## Metric Definitions (Single-Stage Oriented Training Adaptation)\n")
    lines.append("- **Transfer Index ($TI$)** *(Primary, adapted from Visual Perceptual Learning; Zhang et al., 2010)*:")
    lines.append("  $$TI_{V\\to H} = \\frac{A_{V,H} - A_{0,H}}{A_{V,V} - A_{0,V}}, \\qquad TI_{H\\to V} = \\frac{A_{H,V} - A_{0,V}}{A_{H,H} - A_{0,H}}$$")
    lines.append("- **Specificity Index ($SI$)** *(Complementary to $TI$, not an independent statistic)*: $SI = 1 - TI$.")
    lines.append("- **Forward Transfer ($FWT$)** *(Adapted from Lopez-Paz & Ranzato, 2017 using $A_0$ reference)*: $FWT_{V\\to H} = A_{V,H} - A_{0,H}$, $FWT_{H\\to V} = A_{H,V} - A_{0,V}$.")
    lines.append("- **Transfer Asymmetry ($TA$)**: $TA = TI_{V\\to H} - TI_{H\\to V}$ (positive = stronger $V\\to H$ transfer; negative = stronger $H\\to V$ transfer).")
    lines.append("- **Retention Ratio ($R$)**: $R_{V\\to H} = A_{V,H} / A_{V,V}$, $R_{H\\to V} = A_{H,V} / A_{H,H}$ (baseline-free sanity check).")
    lines.append("- **Denominator stability warning (`*`)**: Flagged whenever $|A_{\\text{trained}} - A_0| < 2.0\\text{ pp}$. Always interpret $TI$ alongside raw gains ($\\Delta A$, $FWT$).\n")

    lines.append("---\n")
    lines.append("## 1. Overall Cross-Orientation Transfer Summary (6 Conditions)\n")
    lines.append(
        "| Regime | Architecture | Seeds | Baseline $A_0$ | $TI_{V\\to H}$ | $TI_{H\\to V}$ | **Mean $TI$** | Mean $SI$ | $TA$ ($V\\to H - H\\to V$) | $FWT_{V\\to H}$ | $FWT_{H\\to V}$ | $R_{V\\to H}$ / $R_{H\\to V}$ |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for reg in regimes:
        for arch in architectures:
            p = panels[(arch, reg)]
            sc = p["scopes"]["overall"]
            r_vh = f"{sc['ret_v_to_h']['mean']:.2f}" if not math.isnan(sc["ret_v_to_h"]["mean"]) else "N/A"
            r_hv = f"{sc['ret_h_to_v']['mean']:.2f}" if not math.isnan(sc["ret_h_to_v"]["mean"]) else "N/A"
            lines.append(
                f"| {regime_labels[reg]} | **{p['arch_display']}** | `{len(p['seeds'])}` | `{sc['baseline_source']}` | "
                f"{fmt_ti(sc['ti_v_to_h'], unstable=sc['unstable_v_to_h'])} | "
                f"{fmt_ti(sc['ti_h_to_v'], unstable=sc['unstable_h_to_v'])} | "
                f"**{fmt_ti(sc['mean_ti'])}** | {fmt_ti(sc['mean_si'], show_sd=False)} | "
                f"`{fmt_signed(sc['ta_ti'])}` | {fmt_pp(sc['fwt_v_to_h'])} | {fmt_pp(sc['fwt_h_to_v'])} | `{r_vh}` / `{r_hv}` |"
            )

    lines.append("\n---\n")
    lines.append("## 2. Spacing-Resolved Transfer Index ($TI_{64}$, $TI_{96}$, $TI_{128}$)\n")
    lines.append(
        "| Regime | Architecture | $TI_{64}$ ($V\\to H$) | $TI_{64}$ ($H\\to V$) | $TI_{96}$ ($V\\to H$) | $TI_{96}$ ($H\\to V$) | $TI_{128}$ ($V\\to H$) | $TI_{128}$ ($H\\to V$) |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for reg in regimes:
        for arch in architectures:
            p = panels[(arch, reg)]
            s64 = p["scopes"]["64"]
            s96 = p["scopes"]["96"]
            s128 = p["scopes"]["128"]
            lines.append(
                f"| {regime_labels[reg]} | **{p['arch_display']}** | "
                f"{fmt_ti(s64['ti_v_to_h'], show_sd=False, unstable=s64['unstable_v_to_h'])} | "
                f"{fmt_ti(s64['ti_h_to_v'], show_sd=False, unstable=s64['unstable_h_to_v'])} | "
                f"{fmt_ti(s96['ti_v_to_h'], show_sd=False, unstable=s96['unstable_v_to_h'])} | "
                f"{fmt_ti(s96['ti_h_to_v'], show_sd=False, unstable=s96['unstable_h_to_v'])} | "
                f"{fmt_ti(s128['ti_v_to_h'], show_sd=False, unstable=s128['unstable_v_to_h'])} | "
                f"{fmt_ti(s128['ti_h_to_v'], show_sd=False, unstable=s128['unstable_h_to_v'])} |"
            )

    lines.append("\n---\n")
    lines.append("## 3. Raw Accuracy Matrix & Crowding Cost Reduction (Overall)\n")
    lines.append(
        "| Regime | Architecture | $A_{0,V}$ | $A_{0,H}$ | $A_{V,V}$ ($\\Delta A$) | $A_{V,H}$ ($FWT$) | $A_{H,H}$ ($\\Delta A$) | $A_{H,V}$ ($FWT$) | $\\Delta \\text{Cost}_{V\\to H}$ | $\\Delta \\text{Cost}_{H\\to V}$ |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for reg in regimes:
        for arch in architectures:
            p = panels[(arch, reg)]
            sc = p["scopes"]["overall"]
            lines.append(
                f"| {regime_labels[reg]} | **{p['arch_display']}** | "
                f"{fmt_pct(sc['a0_v'], show_sd=False)} | {fmt_pct(sc['a0_h'], show_sd=False)} | "
                f"{fmt_pct(sc['a_vv'], show_sd=False)} ({fmt_pp(sc['gain_vv'])}) | "
                f"{fmt_pct(sc['a_vh'], show_sd=False)} ({fmt_pp(sc['fwt_v_to_h'])}) | "
                f"{fmt_pct(sc['a_hh'], show_sd=False)} ({fmt_pp(sc['gain_hh'])}) | "
                f"{fmt_pct(sc['a_hv'], show_sd=False)} ({fmt_pp(sc['fwt_h_to_v'])}) | "
                f"{fmt_pp(sc['dcost_vh'])} | {fmt_pp(sc['dcost_hv'])} |"
            )

    lines.append("\n---\n")
    lines.append("## 4. Matched Runs Audit\n")
    for reg in regimes:
        for arch in architectures:
            p = panels[(arch, reg)]
            lines.append(f"### {p['arch_display']} — {regime_labels[reg]}")
            for ori in ("isolated", "vertical", "horizontal", "mixed"):
                rlist = p["matched_runs"].get(ori, [])
                if rlist:
                    lines.append(f"- `{ori}` ({len(rlist)}): " + ", ".join(f"`{rn}`" for rn in rlist))
            lines.append("")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# -----------------------------------------------------------------------------
# 7. CLI ENTRYPOINT
# -----------------------------------------------------------------------------

def get_args(argv=None):
    p = argparse.ArgumentParser(
        description="Compute Cross-Orientation Transfer Metrics & 6-Panel Transfer Matrices from evaluate_crowding_suite.py JSONs."
    )
    p.add_argument(
        "--eval_jsons", nargs="+", default=None,
        help="One or more crowding_evaluation_results.json files, globs, or directories to scan.",
    )
    p.add_argument(
        "--isolated_jsons", nargs="+", default=None,
        help="Optional JSON(s) containing Isolated (Step 1 / pre-training) models (auto-tagged as train_orientation='isolated').",
    )
    p.add_argument(
        "--vertical_jsons", nargs="+", default=None,
        help="Optional JSON(s) containing Vertical-trained models (auto-tagged as train_orientation='vertical').",
    )
    p.add_argument(
        "--horizontal_jsons", nargs="+", default=None,
        help="Optional JSON(s) containing Horizontal-trained models (auto-tagged as train_orientation='horizontal').",
    )
    p.add_argument(
        "--mixed_jsons", nargs="+", default=None,
        help="Optional JSON(s) containing Mixed-trained reference models (auto-tagged as train_orientation='mixed').",
    )
    p.add_argument(
        "--mapping_json", default=None,
        help="Optional JSON mapping run_name -> {architecture, regime, train_orientation, seed} for custom run names.",
    )
    p.add_argument(
        "--architectures", nargs="+", default=["baseline", "extended_vonenet", "vonenet"],
        help="Ordered architectures for columns (default: baseline extended_vonenet vonenet).",
    )
    p.add_argument(
        "--regimes", nargs="+", default=["standard", "biomimetic"],
        help="Ordered regimes for rows (default: standard biomimetic; 'biomimetic' matches continuous_curriculum/curriculum/biomimetic).",
    )
    p.add_argument(
        "--overall_metric", choices=["crowd_mean", "spacing_mean", "by_orientation"], default="crowd_mean",
        help="How to compute overall V/H crowded accuracy (default: crowd_mean = foveal ecc0_vertical* / ecc0_horizontal*).",
    )
    p.add_argument(
        "--baseline_mode", choices=["auto", "isolated", "chance"], default="auto",
        help="Reference A₀ for TI & FWT: 'auto' (use isolated if present else chance), 'isolated', or 'chance'.",
    )
    p.add_argument(
        "--chance_level", type=float, default=0.02,
        help="Chance accuracy fallback when isolated baseline is unavailable (default: 0.02 = 1/50 classes).",
    )
    p.add_argument(
        "--min_denom", type=float, default=0.02,
        help="Minimum trained accuracy gain (fraction, default 0.02 = 2 pp) before flagging TI denominator as unstable.",
    )
    p.add_argument(
        "--run_filter", default=None,
        help="Optional glob filter to include only matching run names (e.g. '*noiseon*').",
    )
    p.add_argument(
        "--exclude_filter", default=None,
        help="Optional glob filter to exclude matching run names (e.g. '*angled*').",
    )
    p.add_argument(
        "--orientation_pair", choices=["cardinal", "angled"], default="cardinal",
        help="Which oriented pair to analyze in Figs 1-4: 'cardinal' (vertical vs horizontal) or 'angled' (vertical_angled vs horizontal_angled).",
    )
    p.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Optional list of integer seeds to include (e.g. --seeds 0 1, or --seeds 0).",
    )
    p.add_argument(
        "--treat_angled_as_cardinal", action="store_true", default=False,
        help="Map vertical_angled -> vertical and horizontal_angled -> horizontal.",
    )
    p.add_argument("--out_dir", required=True, help="Output directory for JSON, CSV, Markdown report, and 6-panel figures.")
    p.add_argument("--dpi", type=int, default=300, help="Figure DPI (default: 300).")
    p.add_argument("--save_pdf", action="store_true", default=False, help="Also save vector PDF copies of all figures.")
    return p.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    architectures = [normalize_arch(a) or a.lower() for a in args.architectures]
    regimes = [r.lower().strip() for r in args.regimes]

    records = load_records(
        eval_jsons=args.eval_jsons,
        isolated_jsons=args.isolated_jsons,
        vertical_jsons=args.vertical_jsons,
        horizontal_jsons=args.horizontal_jsons,
        mixed_jsons=args.mixed_jsons,
        mapping_json=args.mapping_json,
        run_filter=args.run_filter,
        exclude_filter=args.exclude_filter,
        treat_angled_as_cardinal=args.treat_angled_as_cardinal,
    )

    print("=" * 80)
    print(f"CROSS-ORIENTATION TRANSFER ANALYSIS ({args.orientation_pair.upper()})")
    print(f"  Loaded records : {len(records)}")
    print(f"  Architectures  : {architectures}")
    print(f"  Regimes        : {regimes}")
    print(f"  Seeds filter   : {args.seeds if args.seeds is not None else 'all'}")
    print(f"  Baseline mode  : {args.baseline_mode} (chance={args.chance_level*100:.1f}%)")
    print("=" * 80)

    regime_labels = {r: infer_regime_display_label(records, r) for r in regimes}

    panels: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for reg in regimes:
        for arch in architectures:
            p = compute_panel_metrics(
                records,
                arch=arch,
                regime=reg,
                overall_metric=args.overall_metric,
                baseline_mode=args.baseline_mode,
                chance_level=args.chance_level,
                min_denom=args.min_denom,
                orientation_pair=args.orientation_pair,
                allowed_seeds=args.seeds,
            )
            panels[(arch, reg)] = p
            sc = p["scopes"]["overall"]
            coll_warn = ""
            if sc.get("collapsed_v_seeds") or sc.get("collapsed_h_seeds"):
                coll_warn = f" [COLLAPSED V:{sc['collapsed_v_seeds']} H:{sc['collapsed_h_seeds']}]"
            print(
                f"  [{regime_labels[reg]:22s} | {p['arch_display']:18s}] "
                f"iso={p['n_isolated']} V={p['n_vertical']} H={p['n_horizontal']} | "
                f"TI(V→H)={fmt_ti(sc['ti_v_to_h'], show_sd=False)} "
                f"TI(H→V)={fmt_ti(sc['ti_h_to_v'], show_sd=False)} "
                f"MeanTI={fmt_ti(sc['mean_ti'], show_sd=False)} "
                f"TA={fmt_signed(sc['ta_ti'], show_sd=False)}{coll_warn}"
            )

    # Save JSON
    json_payload = {
        "config": {
            "architectures": architectures,
            "regimes": regimes,
            "regime_labels": regime_labels,
            "orientation_pair": args.orientation_pair,
            "seeds": args.seeds,
            "overall_metric": args.overall_metric,
            "baseline_mode": args.baseline_mode,
            "chance_level": args.chance_level,
            "min_denom": args.min_denom,
        },
        "panels": {f"{arch}__{reg}": panels[(arch, reg)] for reg in regimes for arch in architectures},
    }
    json_path = out_dir / "orientation_transfer_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2, allow_nan=True)

    # Save CSV
    csv_path = out_dir / "orientation_transfer_table.csv"
    export_csv_table(panels, architectures, regimes, regime_labels, csv_path)

    # Save Markdown report
    md_path = out_dir / "ORIENTATION_TRANSFER_REPORT.md"
    generate_markdown_report(panels, architectures, regimes, regime_labels, md_path, args.overall_metric)

    # Generate figures
    if HAS_MPL:
        plot_fig1_transfer_matrix_6panel(
            panels, architectures, regimes, regime_labels,
            fig_dir / "fig1_transfer_matrix_6panel_TI.png",
            dpi=args.dpi, save_pdf=args.save_pdf,
        )
        plot_fig2_accuracy_matrix_6panel(
            panels, architectures, regimes, regime_labels,
            fig_dir / "fig2_accuracy_matrix_6panel_with_baseline.png",
            dpi=args.dpi, save_pdf=args.save_pdf,
        )
        plot_fig3_spacing_transfer_matrix_6panel(
            panels, architectures, regimes, regime_labels,
            fig_dir / "fig3_spacing_transfer_matrix_6panel.png",
            dpi=args.dpi, save_pdf=args.save_pdf,
        )
        plot_fig4_summary_comparison(
            panels, architectures, regimes, regime_labels,
            fig_dir / "fig4_transfer_summary_comparison.png",
            dpi=args.dpi, save_pdf=args.save_pdf,
        )

        # Bonus Figure 5: if BOTH cardinal and angled exist in records, generate combined 4x2 6-panel matrix
        has_card = any(r["train_orientation"] in ("vertical", "horizontal") for r in records)
        has_ang = any(r["train_orientation"] in ("vertical_angled", "horizontal_angled") for r in records)
        if has_card and has_ang and not args.treat_angled_as_cardinal:
            panels_card = panels if args.orientation_pair == "cardinal" else {
                (a, r): compute_panel_metrics(
                    records, arch=a, regime=r, overall_metric=args.overall_metric,
                    baseline_mode=args.baseline_mode, chance_level=args.chance_level,
                    min_denom=args.min_denom, orientation_pair="cardinal", allowed_seeds=args.seeds,
                )
                for r in regimes for a in architectures
            }
            panels_ang = panels if args.orientation_pair == "angled" else {
                (a, r): compute_panel_metrics(
                    records, arch=a, regime=r, overall_metric=args.overall_metric,
                    baseline_mode=args.baseline_mode, chance_level=args.chance_level,
                    min_denom=args.min_denom, orientation_pair="angled", allowed_seeds=args.seeds,
                )
                for r in regimes for a in architectures
            }
            plot_fig5_combined_4x2_transfer_matrix_6panel(
                panels_card, panels_ang, architectures, regimes, regime_labels,
                fig_dir / "fig5_combined_4x2_transfer_matrix_6panel.png",
                dpi=args.dpi, save_pdf=args.save_pdf,
            )

        print(f"\nFigures saved to: {fig_dir}")
    else:
        print("\n[WARN] matplotlib is not installed; skipped figure generation.")

    print(f"JSON   : {json_path}")
    print(f"CSV    : {csv_path}")
    print(f"Report : {md_path}")
    return json_payload


if __name__ == "__main__":
    main()

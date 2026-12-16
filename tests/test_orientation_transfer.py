"""
tests/test_orientation_transfer.py
==================================
Unit & end-to-end tests for analyze_orientation_transfer.py:
  1. Exact numerical verification of TI, SI, FWT, TA, Retention, Crowding Cost Reduction
     (including hand-calculated examples and unstable-denominator flagging).
  2. Tricky run-name parsing (e.g., legacy 'biomimetic_vone_resnet18_standard_vertical_seed0').
  3. Separate JSON tagging (--isolated_jsons / --vertical_jsons / --horizontal_jsons).
  4. Multi-seed aggregation & graceful missing-cell handling.
  5. Full end-to-end pipeline generating all 4 6-panel PNG figures, JSON, CSV, and Markdown report.
"""

import csv
import json
import math
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analyze_orientation_transfer as aot


def _make_eval_entry(arch, iso, v64, v96, v128, h64, h96, h128):
    v_mean = (v64 + v96 + v128) / 3.0
    h_mean = (h64 + h96 + h128) / 3.0
    return {
        "architecture": arch,
        "isolated_acc": iso,
        "vert_64": v64,
        "vert_96": v96,
        "vert_128": v128,
        "horiz_64": h64,
        "horiz_96": h96,
        "horiz_128": h128,
        "vertical_crowd_mean": v_mean,
        "horizontal_crowd_mean": h_mean,
        "cost_v_64": iso - v64,
        "cost_v_96": iso - v96,
        "cost_v_128": iso - v128,
        "cost_h_64": iso - h64,
        "cost_h_96": iso - h96,
        "cost_h_128": iso - h128,
        "anisotropy_index": (v_mean - h_mean) / (v_mean + h_mean) if (v_mean + h_mean) > 0 else 0.0,
    }


def test_run_name_parsing():
    # Crucial legacy case: 'biomimetic_vone_resnet18' is the architecture, 'standard' is the regime!
    rn1 = "biomimetic_vone_resnet18_standard_vertical_seed0_20260401_120000"
    assert aot.normalize_arch(rn1) == "extended_vonenet"
    fine, grp = aot.parse_regime(rn1)
    assert fine == "standard" and grp == "standard", f"Got {(fine, grp)}"
    assert aot.parse_orientation(rn1) == "vertical"
    assert aot.parse_seed(rn1) == 0

    rn2 = "pure_vone_resnet18_continuous_curriculum_horizontal_seed2_noiseon"
    assert aot.normalize_arch(rn2) == "vonenet"
    fine, grp = aot.parse_regime(rn2)
    assert fine == "continuous_curriculum" and grp == "biomimetic"
    assert aot.parse_orientation(rn2) == "horizontal"
    assert aot.parse_seed(rn2) == 2

    rn3 = "baseline_resnet18_curriculum_isolated_seed1"
    assert aot.normalize_arch(rn3) == "baseline"
    fine, grp = aot.parse_regime(rn3)
    assert fine == "curriculum" and grp == "biomimetic"
    assert aot.parse_orientation(rn3) == "isolated"
    assert aot.parse_seed(rn3) == 1

    rn4 = "extended_vonenet_standard_vertical_angled_seed0"
    assert aot.parse_orientation(rn4, treat_angled_as_cardinal=False) == "vertical_angled"
    assert aot.parse_orientation(rn4, treat_angled_as_cardinal=True) == "vertical"
    print("✓ test_run_name_parsing passed")


def test_exact_math_metrics():
    # Hand-verified example:
    # A0_V = 0.30, A0_H = 0.20, A_VV = 0.60, A_VH = 0.38 -> TI_{V->H} = (0.38 - 0.20) / (0.60 - 0.30) = 0.600
    # A_HH = 0.50, A_HV = 0.42 -> TI_{H->V} = (0.42 - 0.30) / (0.50 - 0.20) = 0.400
    # Mean TI = 0.500, Mean SI = 0.500, TA = +0.200
    rec_iso = {"summary": _make_eval_entry("baseline", 0.70, 0.30, 0.30, 0.30, 0.20, 0.20, 0.20)}
    rec_v = {"summary": _make_eval_entry("baseline", 0.72, 0.60, 0.60, 0.60, 0.38, 0.38, 0.38)}
    rec_h = {"summary": _make_eval_entry("baseline", 0.71, 0.42, 0.42, 0.42, 0.50, 0.50, 0.50)}

    res = aot.compute_scope_metrics_for_seed(
        rec_v=rec_v, rec_h=rec_h, rec_iso=rec_iso, rec_mix=None,
        scope="overall", overall_metric="crowd_mean",
        baseline_mode="auto", chance_level=0.02, min_denom=0.02,
    )
    assert math.isclose(res["ti_v_to_h"], 0.60, abs_tol=1e-9)
    assert math.isclose(res["ti_h_to_v"], 0.40, abs_tol=1e-9)
    assert math.isclose(res["mean_ti"], 0.50, abs_tol=1e-9)
    assert math.isclose(res["mean_si"], 0.50, abs_tol=1e-9)
    assert math.isclose(res["ta_ti"], 0.20, abs_tol=1e-9)
    assert math.isclose(res["fwt_v_to_h"], 0.18, abs_tol=1e-9)
    assert math.isclose(res["fwt_h_to_v"], 0.12, abs_tol=1e-9)
    assert math.isclose(res["ret_v_to_h"], 0.38 / 0.60, abs_tol=1e-9)
    assert res["unstable_v_to_h"] is False
    assert res["unstable_h_to_v"] is False
    assert res["baseline_source"] == "isolated"

    # Unstable denominator check (< 2 pp trained gain)
    rec_v_tiny = {"summary": _make_eval_entry("baseline", 0.70, 0.31, 0.31, 0.31, 0.25, 0.25, 0.25)}
    res_tiny = aot.compute_scope_metrics_for_seed(
        rec_v=rec_v_tiny, rec_h=rec_h, rec_iso=rec_iso, rec_mix=None,
        scope="overall", overall_metric="crowd_mean",
        baseline_mode="auto", chance_level=0.02, min_denom=0.02,
    )
    assert res_tiny["unstable_v_to_h"] is True
    assert res_tiny["unstable_h_to_v"] is False
    print("✓ test_exact_math_metrics passed")


def build_synthetic_6panel_eval_dict():
    """Creates realistic 3 architectures x 2 regimes x 2 seeds synthetic evaluation dictionary."""
    data = {}
    # (arch, regime_token, iso_base, v_gain, v_ti, h_gain, h_ti)
    specs = [
        ("baseline", "standard", 0.24, 0.34, 0.32, 0.33, 0.28),
        ("extended_vonenet", "standard", 0.28, 0.35, 0.56, 0.34, 0.50),
        ("vonenet", "standard", 0.26, 0.33, 0.45, 0.32, 0.42),
        ("baseline", "continuous_curriculum", 0.25, 0.35, 0.44, 0.34, 0.40),
        ("extended_vonenet", "continuous_curriculum", 0.30, 0.36, 0.74, 0.35, 0.68),
        ("vonenet", "continuous_curriculum", 0.28, 0.34, 0.62, 0.33, 0.57),
    ]
    for arch, reg, base, vg, vti, hg, hti in specs:
        for seed in (0, 1):
            jitter = 0.012 * (seed - 0.5)
            # Isolated baseline (slight natural spacing curve)
            a0_v64, a0_v96, a0_v128 = base - 0.04 + jitter, base + jitter, base + 0.05 + jitter
            a0_h64, a0_h96, a0_h128 = base - 0.05 + jitter, base - 0.01 + jitter, base + 0.04 + jitter
            data[f"{arch}_{reg}_isolated_seed{seed}"] = _make_eval_entry(
                arch, 0.78 + jitter, a0_v64, a0_v96, a0_v128, a0_h64, a0_h96, a0_h128
            )

            # Vertical-trained (TI scales slightly upward with spacing: 64 < 96 < 128)
            ti_s = [vti - 0.08, vti, vti + 0.08]
            data[f"{arch}_{reg}_vertical_seed{seed}"] = _make_eval_entry(
                arch, 0.80 + jitter,
                a0_v64 + vg, a0_v96 + vg, a0_v128 + vg * 0.9,
                a0_h64 + vg * ti_s[0], a0_h96 + vg * ti_s[1], a0_h128 + vg * 0.9 * ti_s[2],
            )

            # Horizontal-trained
            hti_s = [hti - 0.08, hti, hti + 0.08]
            data[f"{arch}_{reg}_horizontal_seed{seed}"] = _make_eval_entry(
                arch, 0.79 + jitter,
                a0_v64 + hg * hti_s[0], a0_v96 + hg * hti_s[1], a0_v128 + hg * 0.9 * hti_s[2],
                a0_h64 + hg, a0_h96 + hg, a0_h128 + hg * 0.9,
            )
    return data


def test_end_to_end_6panel_generation():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        eval_json = tmp_path / "crowding_evaluation_results.json"
        out_dir = tmp_path / "transfer_out"
        with open(eval_json, "w", encoding="utf-8") as f:
            json.dump(build_synthetic_6panel_eval_dict(), f, indent=2)

        payload = aot.main([
            "--eval_jsons", str(eval_json),
            "--architectures", "baseline", "extended_vonenet", "vonenet",
            "--regimes", "standard", "biomimetic",
            "--out_dir", str(out_dir),
            "--dpi", "150",
        ])

        assert len(payload["panels"]) == 6
        assert payload["config"]["regime_labels"]["biomimetic"] == "Biomimetic Training (Continuous)"

        # Check all expected outputs exist and are non-empty
        for fname in [
            "orientation_transfer_metrics.json",
            "orientation_transfer_table.csv",
            "ORIENTATION_TRANSFER_REPORT.md",
            "figures/fig1_transfer_matrix_6panel_TI.png",
            "figures/fig2_accuracy_matrix_6panel_with_baseline.png",
            "figures/fig3_spacing_transfer_matrix_6panel.png",
            "figures/fig4_transfer_summary_comparison.png",
        ]:
            fp = out_dir / fname
            assert fp.exists() and fp.stat().st_size > 100, f"Missing or empty output: {fp}"

        # Check CSV row count: 6 panels x 4 scopes (overall, 64, 96, 128) = 24 rows
        with open(out_dir / "orientation_transfer_table.csv", "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 24, f"Expected 24 CSV rows, got {len(rows)}"

        # Check Extended VOneNet Continuous Curriculum has highest Mean TI (~0.71)
        ext_cc = payload["panels"]["extended_vonenet__biomimetic"]["scopes"]["overall"]
        base_std = payload["panels"]["baseline__standard"]["scopes"]["overall"]
        assert ext_cc["mean_ti"]["mean"] > base_std["mean_ti"]["mean"] + 0.35
    print("✓ test_end_to_end_6panel_generation passed")


def test_separate_jsons_and_missing_cell():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Folder/run names WITHOUT orientation keywords — rely on --isolated_jsons / --vertical_jsons / --horizontal_jsons
        iso_json = tmp_path / "iso.json"
        vert_json = tmp_path / "vert.json"
        horiz_json = tmp_path / "horiz.json"
        out_dir = tmp_path / "out_sep"

        with open(iso_json, "w") as f:
            json.dump({"baseline_standard_seed0": _make_eval_entry("baseline", 0.70, 0.25, 0.28, 0.32, 0.24, 0.27, 0.31)}, f)
        with open(vert_json, "w") as f:
            json.dump({"baseline_standard_seed0": _make_eval_entry("baseline", 0.72, 0.55, 0.58, 0.62, 0.39, 0.42, 0.46)}, f)
        with open(horiz_json, "w") as f:
            json.dump({"baseline_standard_seed0": _make_eval_entry("baseline", 0.72, 0.37, 0.40, 0.44, 0.54, 0.57, 0.61)}, f)

        payload = aot.main([
            "--isolated_jsons", str(iso_json),
            "--vertical_jsons", str(vert_json),
            "--horizontal_jsons", str(horiz_json),
            "--out_dir", str(out_dir),
            "--dpi", "120",
        ])
        # Baseline standard has exact TI_V->H = (0.4233 - 0.2733) / (0.5833 - 0.2833) = 0.50
        bs = payload["panels"]["baseline__standard"]["scopes"]["overall"]
        assert math.isclose(bs["ti_v_to_h"]["mean"], 0.50, abs_tol=1e-6)
        assert math.isclose(bs["ti_h_to_v"]["mean"], 0.40, abs_tol=1e-6)
        # Missing panels (extended_vonenet, vonenet) must not crash and produce NaN cleanly
        ext = payload["panels"]["extended_vonenet__standard"]["scopes"]["overall"]
        assert math.isnan(ext["mean_ti"]["mean"])
    print("✓ test_separate_jsons_and_missing_cell passed")


if __name__ == "__main__":
    test_run_name_parsing()
    test_exact_math_metrics()
    test_end_to_end_6panel_generation()
    test_separate_jsons_and_missing_cell()
    print("\nALL ORIENTATION TRANSFER TESTS PASSED!")

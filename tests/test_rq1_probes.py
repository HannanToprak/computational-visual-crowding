"""
tests/test_rq1_probes.py
========================
Offline end-to-end unit tests for analyze_rq1_layerwise_probes.py:
  1. Overlap-free spacing invariant enforcement (raises ValueError when min(spacings) < obj_size)
  2. Free-lower-asymptote 4-parameter spatial profile recovery (no forced 2% floor)
  3. Full end-to-end 3-way linear probing (Iso->Iso, Iso->Crowd, Crowd->Crowd), CKA, RSA,
     Similarity x Orientation x Spacing sweep, and target_center + spatial_grid readouts
  4. Strict incremental auto-resume across multiple run directories & architectures
     (extended_vonenet, cornet_z_dn, baseline)
"""

import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from test_two_step_pipeline import _ensure_torchvision_for_local_test

_ensure_torchvision_for_local_test()

import analyze_rq1_layerwise_probes as rq1
from models_tinyimagenet import build_model


def _make_synthetic_dataset(root: Path, num_classes: int = 4):
    """Create a tiny synthetic train/val/test RGBA cutout tree + background.png + manifest.csv."""
    raw_root = root / "really_final_dataset_split"
    class_names = [f"cls_{i:02d}" for i in range(num_classes)]
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    rng = np.random.RandomState(123)
    # Give each class a distinct base RGB signature so linear probes have real signal
    class_colors = [
        (220, 40, 40),
        (40, 210, 50),
        (40, 60, 225),
        (220, 200, 35),
        (200, 45, 210),
        (40, 210, 210),
    ]

    split_counts = {"train": 3, "val": 2, "test": 2}
    for split, n_per_cls in split_counts.items():
        for ci, c in enumerate(class_names):
            cdir = raw_root / split / c
            cdir.mkdir(parents=True, exist_ok=True)
            base_r, base_g, base_b = class_colors[ci % len(class_colors)]
            for k in range(n_per_cls):
                arr = np.zeros((64, 64, 4), dtype=np.uint8)
                noise = rng.randint(-15, 16, size=(48, 48, 3))
                patch = np.clip(np.array([base_r, base_g, base_b]) + noise, 0, 255).astype(np.uint8)
                arr[8:56, 8:56, :3] = patch
                arr[8:56, 8:56, 3] = 255
                Image.fromarray(arr, mode="RGBA").save(cdir / f"{c}_{k}.png")

    bg_path = root / "background.png"
    bg_arr = np.full((320, 320, 3), 128, dtype=np.uint8)
    Image.fromarray(bg_arr, mode="RGB").save(bg_path)

    manifest_path = root / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target_class", "target_supercategory", "flanker_class", "flanker_supercategory"])
        for ci, c in enumerate(class_names):
            sc = "super_A" if ci < num_classes // 2 else "super_B"
            w.writerow([c, sc, c, sc])

    return raw_root, bg_path, manifest_path, class_to_idx


def _save_dummy_ckpt(run_dir: Path, arch: str, class_to_idx: dict, ckpt_name: str = "last.pt"):
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(arch, num_classes=len(class_to_idx), dropout=0.0, pretrained=False, v1_noise="on")
    ckpt = {
        "model": arch,
        "class_to_idx": class_to_idx,
        "state_dict": model.state_dict(),
    }
    torch.save(ckpt, run_dir / ckpt_name)


def test_spatial_profile_free_lower_asymptote():
    spacings = [64, 72, 80, 88, 96, 104, 112, 120, 128]
    a_true, b_true, x0_true, w_true = 0.28, 0.82, 90.0, 10.0
    accs = [a_true + (b_true - a_true) / (1.0 + math.exp(-(s - x0_true) / w_true)) for s in spacings]
    prof = rq1.fit_spatial_profile(spacings, accs, iso_acc=b_true)
    assert not prof["flat_curve"]
    assert abs(prof["lower_asymptote"] - a_true) < 0.04, f"Expected ~{a_true}, got {prof['lower_asymptote']}"
    assert abs(prof["spatial_midpoint_px"] - x0_true) < 3.0, f"Expected ~{x0_true}, got {prof['spatial_midpoint_px']}"
    assert prof["fit_r2"] > 0.99, f"Expected R2 > 0.99, got {prof['fit_r2']}"
    print("[1/3] PASS: 4-parameter spatial profile recovers non-zero lower asymptote accurately.")


def test_overlap_guard():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        raw_root, bg_path, manifest_path, class_to_idx = _make_synthetic_dataset(tmp_p)
        runs1 = tmp_p / "step1_isolated"
        _save_dummy_ckpt(runs1 / "cornet_z_dn_step1_standard_seed0", "cornet_z_dn", class_to_idx)
        raised = False
        try:
            rq1.main([
                "--runs_dirs", str(runs1),
                "--raw_root", str(raw_root),
                "--bg_path", str(bg_path),
                "--manifest_csv", str(manifest_path),
                "--out_dir", str(tmp_p / "out_bad"),
                "--scale", "1.0",
                "--spacings", "48", "64", "80",
                "--device", "cpu",
            ])
        except ValueError as e:
            assert "overlap" in str(e).lower()
            raised = True
        assert raised, "Expected ValueError when min(spacings) < obj_size!"
    print("[2/3] PASS: Overlap-free spacing invariant strictly enforced.")


def test_end_to_end_and_incremental_resume():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        raw_root, bg_path, manifest_path, class_to_idx = _make_synthetic_dataset(tmp_p, num_classes=4)
        runs_s1 = tmp_p / "step1_isolated"
        runs_iso = tmp_p / "step2_continued_isolated_control"
        out_dir = tmp_p / "rq1_out"

        _save_dummy_ckpt(runs_s1 / "extended_vonenet_step1_biomimetic_seed0_noiseon", "extended_vonenet", class_to_idx)
        _save_dummy_ckpt(runs_s1 / "cornet_z_dn_step1_standard_seed0", "cornet_z_dn", class_to_idx)

        # Pass 1: Evaluate 2 checkpoints with both readout modes
        res1 = rq1.main([
            "--runs_dirs", str(runs_s1),
            "--raw_root", str(raw_root),
            "--bg_path", str(bg_path),
            "--manifest_csv", str(manifest_path),
            "--out_dir", str(out_dir),
            "--model_filter", "*seed0*",
            "--ckpt_names", "last.pt",
            "--spacings", "64", "128",
            "--readout", "both",
            "--train_crowded_mult", "1",
            "--batch_size", "8",
            "--device", "cpu",
        ])
        assert len(res1) == 2
        json_path = out_dir / "rq1_probes_results.json"
        md_path = out_dir / "RQ1_LAYERWISE_PROBES_REPORT.md"
        assert json_path.is_file() and md_path.is_file()
        assert len(md_path.read_text(encoding="utf-8")) > 200

        for uid, entry in res1.items():
            assert "fc_behavioral" in entry
            assert "target_center" in entry["readouts"] and "spatial_grid" in entry["readouts"]
            tc = entry["readouts"]["target_center"]
            for layer in ("v1", "v2", "v4", "layer4"):
                assert layer in tc, f"Missing {layer} in {uid}"
                ld = tc[layer]
                assert 0.0 <= ld["iso_to_iso"] <= 1.0
                for sp in ("64", "128"):
                    cell = ld["pooled_by_spacing"][sp]
                    assert 0.0 <= cell["iso_to_crowd"] <= 1.0
                    assert 0.0 <= cell["crowd_to_crowd"] <= 1.0
                    assert -1.01 <= cell["cka_iso_crowd"] <= 1.01
                    assert -1.01 <= cell["rsa_iso_crowd"] <= 1.01
                assert "similar" in ld["by_similarity"] and "dissimilar" in ld["by_similarity"]
                assert "horizontal" in ld["by_orientation"] and "vertical" in ld["by_orientation"]
                assert "spatial_profile_pooled" in ld

        # Pass 2: Add a 3rd checkpoint (baseline) in a new folder and confirm incremental resume!
        _save_dummy_ckpt(runs_iso / "baseline_step1_standard_seed0", "baseline", class_to_idx)
        # Verify the first 2 are NOT recomputed by poisoning their checkpoint files temporarily!
        for uid_dir in (
            runs_s1 / "extended_vonenet_step1_biomimetic_seed0_noiseon",
            runs_s1 / "cornet_z_dn_step1_standard_seed0",
        ):
            (uid_dir / "last.pt").write_bytes(b"corrupted_must_be_skipped")

        res2 = rq1.main([
            "--runs_dirs", str(runs_s1), str(runs_iso),
            "--raw_root", str(raw_root),
            "--bg_path", str(bg_path),
            "--manifest_csv", str(manifest_path),
            "--out_dir", str(out_dir),
            "--model_filter", "*seed0*",
            "--ckpt_names", "last.pt",
            "--spacings", "64", "128",
            "--readout", "both",
            "--train_crowded_mult", "1",
            "--batch_size", "8",
            "--device", "cpu",
        ])
        assert len(res2) == 3
        b_entries = [v for k, v in res2.items() if "baseline" in k]
        assert len(b_entries) == 1
        b_layers = list(b_entries[0]["readouts"]["target_center"].keys())
        assert b_layers == ["layer1", "layer2", "layer3", "layer4"], f"Unexpected baseline layers: {b_layers}"

        # Pass 3: Re-running when everything is cached exits cleanly without reloading any checkpoint
        res3 = rq1.main([
            "--runs_dirs", str(runs_s1), str(runs_iso),
            "--raw_root", str(raw_root),
            "--bg_path", str(bg_path),
            "--manifest_csv", str(manifest_path),
            "--out_dir", str(out_dir),
            "--model_filter", "*seed0*",
            "--ckpt_names", "last.pt",
            "--spacings", "64", "128",
            "--readout", "both",
            "--device", "cpu",
        ])
        assert len(res3) == 3

    print("[3/3] PASS: End-to-end 3-way probing + incremental auto-resume verified across 3 architectures.")


if __name__ == "__main__":
    test_spatial_profile_free_lower_asymptote()
    test_overlap_guard()
    test_end_to_end_and_incremental_resume()
    print("\nALL 3/3 RQ1 PROBE TESTS PASSED!")

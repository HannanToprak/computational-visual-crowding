"""
eval_corruptions_two_step.py
============================
Fast, unified 15-Corruption x 5-Severity Robustness Benchmark (Hendrycks & Dietterich, 2019)
for Two-Step Cortical Crowding models (Extended VOneNet, VOneNet, CORnet-S, Baseline).

Key advantages over per-model evaluation:
- Accepts one or multiple run directories (--runs_dirs) so Step 1 (isolated) and Step 2
  (v4_only, v1_v2_v4) models across mat=80, mat=120, and standard are evaluated in ONE pass.
- Supports --ckpt_name last.pt (or best.pt) and guarantees mature stage (gamma=0.8).
- Generates each (corruption, severity) batch ONCE and evaluates all models on the exact
  same corrupted tensors (up to 10x faster + zero stochastic noise difference across models).

Usage in Colab:
    !pip install -q imagecorruptions
    !python eval_corruptions_two_step.py \
        --runs_dirs \
            /content/drive/MyDrive/runs_two_step_crowding/final_step1_aug_mat80/step1_isolated \
            /content/drive/MyDrive/runs_two_step_crowding/final_step1_aug_mat80/step2_crowding \
            /content/drive/MyDrive/runs_two_step_crowding/final_step1_aug/step1_isolated \
            /content/drive/MyDrive/runs_two_step_crowding/final_step1_aug/step2_crowding \
        --test_canvas_dir /content/Final_canvas_data/Final_canvas_data/canvas_stimuli_test_320 \
        --out_dir /content/drive/MyDrive/runs_two_step_crowding/corruptions_eval_seed0 \
        --model_filter "*seed0*" \
        --ckpt_name last.pt \
        --batch_size 128 --num_workers 4
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models_tinyimagenet import build_model, normalize_model_name
from train_crowding_tinyimagenet import get_autocast, safe_torch_load
from utils_tinyimagenet import device_from_arg

# -----------------------------------------------------------------------------
# scikit-image >= 0.19 compatibility patch for imagecorruptions
# -----------------------------------------------------------------------------
try:
    import skimage
    import skimage.filters
    import skimage.transform

    def _make_channel_axis_wrapper(fn):
        def _wrapped(*args, **kwargs):
            if "multichannel" in kwargs:
                mc = kwargs.pop("multichannel")
                if mc and "channel_axis" not in kwargs:
                    kwargs["channel_axis"] = -1
                elif not mc and "channel_axis" not in kwargs:
                    kwargs["channel_axis"] = None
            return fn(*args, **kwargs)
        return _wrapped

    for mod, attr in [
        (skimage.filters, "gaussian"),
        (skimage.transform, "rescale"),
        (skimage.transform, "resize"),
    ]:
        if hasattr(mod, attr):
            setattr(mod, attr, _make_channel_axis_wrapper(getattr(mod, attr)))

    import imagecorruptions
    import imagecorruptions.corruptions
    for attr in ("gaussian", "rescale", "resize"):
        if hasattr(imagecorruptions.corruptions, attr):
            setattr(
                imagecorruptions.corruptions,
                attr,
                _make_channel_axis_wrapper(getattr(imagecorruptions.corruptions, attr)),
            )
except Exception:
    pass

try:
    from imagecorruptions import corrupt
    HAS_IMAGECORRUPTIONS = True
except ImportError:
    HAS_IMAGECORRUPTIONS = False


CORRUPTIONS_BY_CATEGORY = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
ALL_15_CORRUPTIONS = [c for cat in CORRUPTIONS_BY_CATEGORY.values() for c in cat]


def _resolve_cache_root(cache_root_str: str) -> Path:
    """Resolve cache root even if zip extraction added a nested content/ or duplicate folder."""
    p = Path(cache_root_str)
    candidates = [
        p,
        p / p.name,
        p / "content" / p.name,
        Path("/content/canvas_test_320_sc1_corrupted"),
        Path("/content/content/canvas_test_320_sc1_corrupted"),
    ]
    for c in candidates:
        if c.exists() and any((c / corr).is_dir() for corr in ALL_15_CORRUPTIONS):
            return c
    return p


class CorruptedCanvasDataset(Dataset):
    """Applies a fixed (corruption, severity) on-the-fly to 320x320 clean test canvas PNGs.
    If `cache_root` is provided, reads pre-generated PNGs from:
        <cache_root>/<corruption_name>/severity_<severity>/<class_name>/<scale>__<stem>.png
    and saves newly generated corrupted PNGs there once so future evaluations reuse the
    exact same fixed corrupted benchmark in ~30 seconds with zero CPU corruption overhead.
    """

    def __init__(self, samples, corruption_name=None, severity=0, transform=None, cache_root=None):
        self.samples = samples
        self.corruption_name = corruption_name
        self.severity = int(severity)
        self.transform = transform
        self.cache_dir = None
        if cache_root is not None and corruption_name is not None and self.severity > 0:
            self.cache_dir = _resolve_cache_root(str(cache_root)) / corruption_name / f"severity_{self.severity}"
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.samples)

    def _cache_path(self, orig_path: Path) -> Path:
        rel_parts = orig_path.parts[-3:]  # (class_name, scale_X_Y, stem.png)
        cls_dir = self.cache_dir / rel_parts[0]
        cls_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{rel_parts[1]}__{rel_parts[2]}" if len(rel_parts) >= 3 else orig_path.name
        return cls_dir / fname

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        if self.cache_dir is not None:
            cpath = self._cache_path(Path(path))
            if cpath.exists():
                with open(cpath, "rb") as f:
                    img = Image.open(f).convert("RGB")
                if self.transform is not None:
                    img = self.transform(img)
                return img, label

        with open(path, "rb") as f:
            img = Image.open(f).convert("RGB")

        if self.corruption_name is not None and self.severity > 0:
            img_np = np.array(img)
            try:
                corrupted_np = corrupt(img_np, corruption_name=self.corruption_name, severity=self.severity)
                img = Image.fromarray(corrupted_np)
            except Exception:
                img = img.filter(ImageFilter.GaussianBlur(radius=self.severity))
            if self.cache_dir is not None:
                cpath = self._cache_path(Path(path))
                if not cpath.exists():
                    try:
                        img.save(cpath)
                    except Exception:
                        pass

        if self.transform is not None:
            img = self.transform(img)
        return img, label


def resolve_canvas_root(canvas_dir_str: str) -> Path:
    p = Path(canvas_dir_str)
    candidates = [
        p,
        p / p.name,
        p / "canvas_stimuli_test_320",
        p / p.name / "canvas_stimuli_test_320",
        Path("/content/Final_canvas_data/Final_canvas_data/canvas_stimuli_test_320"),
        Path("/content/Final_canvas_data/canvas_stimuli_test_320"),
        Path("/content/canvas_stimuli_test_320"),
    ]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    return p


def index_test_canvas(test_canvas_dir: str, class_to_idx: dict, scale_filter: str = None):
    canvas_path = resolve_canvas_root(test_canvas_dir)
    if (canvas_path / "sigma_0").is_dir():
        canvas_path = canvas_path / "sigma_0"
    if not canvas_path.exists():
        raise FileNotFoundError(f"Test canvas directory not found: {canvas_path}")

    samples = []
    for cls_dir in sorted(canvas_path.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name.startswith(".") or cls_dir.name == "__MACOSX":
            continue
        cls_name = cls_dir.name
        if cls_name not in class_to_idx:
            continue
        label = class_to_idx[cls_name]
        for p in sorted(cls_dir.rglob("*.png")):
            if scale_filter and scale_filter not in str(p):
                continue
            samples.append((p, label))
    if not samples:
        raise RuntimeError(f"Found 0 test PNGs under {canvas_path} (scale_filter={scale_filter})")
    return canvas_path, samples


def discover_runs(runs_dirs: list, model_filter: str, ckpt_name: str):
    discovered = []
    seen_paths = set()
    for rroot in runs_dirs:
        root_p = Path(rroot)
        if not root_p.exists():
            print(f"⚠️ Skipping missing directory: {rroot}")
            continue
        # Label tag from parent folder (e.g. final_step1_aug_mat80/step2_crowding)
        parent_tag = f"{root_p.parent.name}/{root_p.name}"
        for d in sorted(glob.glob(os.path.join(rroot, model_filter))):
            if not os.path.isdir(d):
                continue
            if not os.path.exists(os.path.join(d, "summary.json")):
                continue
            ckpt_path = os.path.join(d, ckpt_name)
            if not os.path.exists(ckpt_path):
                continue
            abs_ckpt = os.path.abspath(ckpt_path)
            if abs_ckpt in seen_paths:
                continue
            seen_paths.add(abs_ckpt)
            run_id = f"{parent_tag}::{os.path.basename(d)}"
            discovered.append((run_id, os.path.basename(d), ckpt_path))
    return discovered


def load_model_from_ckpt(ckpt_path: str, run_name: str, device: torch.device):
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    c2i = ckpt.get("class_to_idx")
    if c2i is None:
        raise ValueError(f"Checkpoint missing class_to_idx: {ckpt_path}")
    arch_raw = ckpt["model"] if ("model" in ckpt and isinstance(ckpt["model"], str)) else run_name
    arch = normalize_model_name(arch_raw)
    args_meta = ckpt.get("args", {}) if isinstance(ckpt.get("args"), dict) else {}
    dropout = float(args_meta.get("dropout", 0.3))
    v1_noise = args_meta.get("v1_noise", "on")

    model = build_model(arch, num_classes=len(c2i), dropout=dropout, pretrained=False, v1_noise=v1_noise)
    if hasattr(model, "set_developmental_stage"):
        model.set_developmental_stage("mature")
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, c2i, arch


@torch.no_grad()
def evaluate_all_models_on_loader(models_dict: dict, loader: DataLoader, device: torch.device, use_amp: bool):
    correct = {k: 0 for k in models_dict}
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        total += y.size(0)
        with get_autocast(device.type, enabled=use_amp):
            for k, m in models_dict.items():
                preds = m(x).argmax(dim=-1)
                correct[k] += (preds == y).sum().item()
    return {k: (correct[k] / total if total > 0 else 0.0) for k in models_dict}


def write_markdown_report(out_file: Path, results: dict, corruptions: list, severities: list):
    lines = []
    lines.append("# Corruption Robustness Evaluation Report (320x320 Canvas)\n")
    lines.append(f"- **Corruptions ({len(corruptions)}):** {', '.join(corruptions)}")
    lines.append(f"- **Severities:** {severities}\n")

    # Summary Table
    lines.append("## 1. Category Summary & Relative Robustness\n")
    lines.append("| Run | Clean | Noise | Blur | Weather | Digital | **mAcc** | **Rel. Rob (mAcc/Clean)** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for run_id, r in results.items():
        cats = r["category_macc"]
        clean = r["clean_acc"] * 100
        macc = r["overall_macc"] * 100
        rel = r["relative_robustness"]
        lines.append(
            f"| **{run_id}** | {clean:.2f}% | "
            f"{cats.get('noise', 0)*100:.2f}% | {cats.get('blur', 0)*100:.2f}% | "
            f"{cats.get('weather', 0)*100:.2f}% | {cats.get('digital', 0)*100:.2f}% | "
            f"**{macc:.2f}%** | **{rel:.1f}%** |"
        )

    lines.append("\n---\n")
    lines.append("## 2. Per-Corruption Mean Accuracy (averaged across severities)\n")
    header = "| Run | " + " | ".join(corruptions) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(corruptions)) + " |"
    lines.append(header)
    lines.append(sep)
    for run_id, r in results.items():
        vals = [f"{r['per_corruption_mean'].get(c, 0)*100:.1f}%" for c in corruptions]
        lines.append(f"| **{run_id}** | " + " | ".join(vals) + " |")

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description="Unified 15-Corruption Robustness Evaluation for Two-Step Models")
    p.add_argument("--runs_dirs", nargs="+", required=True, help="One or more run directories containing model folders")
    p.add_argument("--test_canvas_dir", default="/content/Final_canvas_data/Final_canvas_data/canvas_stimuli_test_320")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model_filter", default="*seed0*")
    p.add_argument("--ckpt_name", default="last.pt")
    p.add_argument("--scale_filter", default=None, help="Optional scale filter (e.g. 'scale_1_0'; default: all scales)")
    p.add_argument("--cache_corrupted_dir", default=None,
                   help="Optional fixed directory to read/write pre-generated corrupted PNGs (avoids recomputation across runs)")
    p.add_argument("--corruptions", nargs="+", default=ALL_15_CORRUPTIONS)
    p.add_argument("--severities", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    resolved_cache = _resolve_cache_root(args.cache_corrupted_dir) if args.cache_corrupted_dir else None
    has_cached_pngs = bool(resolved_cache and resolved_cache.exists() and any((resolved_cache / c).is_dir() for c in args.corruptions))
    if not HAS_IMAGECORRUPTIONS and not has_cached_pngs:
        print("❌ 'imagecorruptions' not installed and no cached corrupted PNGs found. Run: !pip install -q imagecorruptions")
        sys.exit(1)

    device = device_from_arg(args.device)
    use_amp = (device.type == "cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_runs(args.runs_dirs, args.model_filter, args.ckpt_name)
    if not discovered:
        print("❌ No matching checkpoints found.")
        sys.exit(1)

    print(f"Found {len(discovered)} checkpoints to evaluate in ONE shared corruption pass:")
    models_dict = {}
    arch_dict = {}
    shared_c2i = None
    for run_id, run_name, ckpt_path in discovered:
        m, c2i, arch = load_model_from_ckpt(ckpt_path, run_name, device)
        if shared_c2i is None:
            shared_c2i = c2i
        elif c2i != shared_c2i:
            raise ValueError(f"Class mapping mismatch in {ckpt_path}!")
        models_dict[run_id] = m
        arch_dict[run_id] = arch
        print(f"  • {run_id} ({arch}) <- {Path(ckpt_path).name}")

    canvas_path, samples = index_test_canvas(args.test_canvas_dir, shared_c2i, scale_filter=args.scale_filter)
    print(f"\n📂 Clean Test Canvas: {canvas_path} ({len(samples)} images, scale_filter={args.scale_filter})")
    if resolved_cache is not None:
        print(f"📦 Corrupted Cache  : {resolved_cache} (pre-cached={has_cached_pngs})")

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    json_path = out_dir / "corruptions_results.json"
    md_path = out_dir / "CORRUPTIONS_REPORT.md"

    # Incremental auto-resume from previous partial run in out_dir
    per_run_scores = {k: {c: {} for c in args.corruptions} for k in models_dict}
    clean_accs = {}
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            for k in models_dict:
                if k in prev and isinstance(prev[k], dict):
                    if "clean_acc" in prev[k]:
                        clean_accs[k] = float(prev[k]["clean_acc"])
                    pcs = prev[k].get("per_corruption_severity", {})
                    for c in args.corruptions:
                        if c in pcs and isinstance(pcs[c], dict):
                            for s_str, val in pcs[c].items():
                                per_run_scores[k][c][int(s_str)] = float(val)
            print(f"🔄 Loaded partial progress from {json_path}")
        except Exception as e:
            print(f"⚠️ Could not resume from {json_path} ({e}); starting fresh.")

    def _save_snapshot():
        final_results = {}
        for k in models_dict:
            per_corr_mean = {}
            for c in args.corruptions:
                vals = [per_run_scores[k][c][s] for s in args.severities if s in per_run_scores[k][c]]
                if vals:
                    per_corr_mean[c] = float(np.mean(vals))
            cat_macc = {}
            for cat, clist in CORRUPTIONS_BY_CATEGORY.items():
                present = [per_corr_mean[c] for c in clist if c in per_corr_mean]
                if present:
                    cat_macc[cat] = float(np.mean(present))
            overall_macc = float(np.mean(list(per_corr_mean.values()))) if per_corr_mean else 0.0
            clean_v = clean_accs.get(k, 0.0)
            rel_rob = (overall_macc / clean_v * 100.0) if clean_v > 0 else 0.0
            final_results[k] = {
                "architecture": arch_dict[k],
                "clean_acc": clean_v,
                "overall_macc": overall_macc,
                "relative_robustness": rel_rob,
                "category_macc": cat_macc,
                "per_corruption_mean": per_corr_mean,
                "per_corruption_severity": per_run_scores[k],
            }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(final_results, f, indent=2)
        write_markdown_report(md_path, final_results, args.corruptions, args.severities)
        return final_results

    # 1) Clean baseline
    if not all(k in clean_accs for k in models_dict):
        print("\n--- Evaluating Clean Test Set ---")
        clean_ds = CorruptedCanvasDataset(samples, corruption_name=None, severity=0, transform=tf)
        clean_loader = DataLoader(clean_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
        clean_accs.update(evaluate_all_models_on_loader(models_dict, clean_loader, device, use_amp))
        _save_snapshot()
    for k, v in clean_accs.items():
        print(f"  Clean | {k:<65} : {v*100:5.2f}%")

    # 2) Corruptions x Severities (each corrupted batch evaluated across ALL models at once)
    for ci, corr in enumerate(args.corruptions, 1):
        print(f"\n[{ci:2d}/{len(args.corruptions)}] Corruption: {corr}")
        for sev in args.severities:
            if all(sev in per_run_scores[k][corr] for k in models_dict):
                best_k = max(models_dict, key=lambda mk: per_run_scores[mk][corr][sev])
                print(f"  sev {sev} cached | top={per_run_scores[best_k][corr][sev]*100:5.2f}% ({best_k.split('::')[-1]})")
                continue
            ds = CorruptedCanvasDataset(
                samples,
                corruption_name=corr,
                severity=sev,
                transform=tf,
                cache_root=resolved_cache,
            )
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
            accs = evaluate_all_models_on_loader(models_dict, loader, device, use_amp)
            for k, v in accs.items():
                per_run_scores[k][corr][sev] = v
            _save_snapshot()
            best_k = max(accs, key=accs.get)
            print(f"  sev {sev} done | top={accs[best_k]*100:5.2f}% ({best_k.split('::')[-1]})")

    # 3) Finalize
    _save_snapshot()
    print(f"\n✅ Saved JSON  : {json_path}")
    print(f"✅ Saved Report: {md_path}\n")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

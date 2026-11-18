"""
eval_cross_orientation.py
=========================
Evaluates a trained model checkpoint on an alternative orientation test set
(e.g., evaluating a Vertical/Vertical-Angled trained model on Pure Horizontal test set).

Outputs:
1. Overall Cross-Orientation Test Accuracy
2. Spacing Breakdown (64px, 96px, 128px, Isolated)
3. Direct retention ratio against training orientation accuracy
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

current_dir = Path(__file__).resolve().parent
for p in [current_dir, current_dir / "code_tinyimagenet", current_dir.parent / "code_tinyimagenet"]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from models_tinyimagenet import BaselineResNet18, PureVOneResNet18, VOneResNet18


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class TestSplitDataset(Dataset):
    """Loads images from test split with condition metadata parsed from filename."""
    def __init__(self, test_dir: Path, class_to_idx: dict, scale_filter: str = "sc1_0"):
        self.samples = []
        self.class_to_idx = class_to_idx
        
        # Robust folder auto-detection
        candidates = [
            test_dir,
            test_dir / "test",
            test_dir / "crowding_trainval_dataset" / "test",
            test_dir / "horizontal" / "test",
            test_dir / "crowding_trainval_dataset" / "horizontal" / "test",
        ]
        active_dir = None
        for cand in candidates:
            if cand.exists() and any(cand.iterdir()):
                # verify subfolders exist
                subdirs = [d for d in cand.iterdir() if d.is_dir() and not d.name.startswith(".")]
                if len(subdirs) >= 10:
                    active_dir = cand
                    break
        
        if active_dir is None:
            raise FileNotFoundError(f"Could not locate valid test classes folder under: {test_dir}")

        print(f"Loading test images from: {active_dir}")
        for cls_name in sorted(os.listdir(active_dir)):
            cls_dir = active_dir / cls_name
            if not cls_dir.is_dir() or cls_name.startswith("."):
                continue
            if cls_name not in class_to_idx:
                continue
            label = class_to_idx[cls_name]

            for fname in sorted(os.listdir(cls_dir)):
                if not fname.endswith(".png"):
                    continue
                if scale_filter and scale_filter not in fname:
                    continue

                # Parse spacing: e.g. sp64, sp96, sp128, or isolated
                if "isolated" in fname or "sp0" in fname:
                    condition = "isolated"
                    spacing = 0
                elif "sp64" in fname:
                    condition = "sp64"
                    spacing = 64
                elif "sp96" in fname:
                    condition = "sp96"
                    spacing = 96
                elif "sp128" in fname:
                    condition = "sp128"
                    spacing = 128
                else:
                    condition = "other"
                    spacing = -1

                self.samples.append({
                    "path": cls_dir / fname,
                    "label": label,
                    "class_name": cls_name,
                    "condition": condition,
                    "spacing": spacing,
                    "filename": fname
                })

        print(f"Found {len(self.samples)} test images across {len(set(s['label'] for s in self.samples))} classes.")

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        with Image.open(item["path"]) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, item["label"], item["condition"], item["spacing"]


def evaluate_checkpoint(checkpoint_path: str, data_root: str, model_type: str = "auto", device: str = "auto", batch_size: int = 32):
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    print("=" * 75)
    print(f"🔬 CROSS-ORIENTATION TEST BENCHMARK")
    print(f"  • Checkpoint: {checkpoint_path}")
    print(f"  • Test Root : {data_root}")
    print(f"  • Device    : {dev}")
    print("=" * 75)

    assert os.path.exists(checkpoint_path), f"Checkpoint not found: {checkpoint_path}"
    ckpt = safe_torch_load(checkpoint_path, map_location=dev)

    # 1. Extract class_to_idx
    if "class_to_idx" in ckpt:
        class_to_idx = ckpt["class_to_idx"]
    else:
        parent_dir = Path(checkpoint_path).parent
        json_path = parent_dir / "class_to_idx.json"
        if json_path.exists():
            with open(json_path, "r") as f:
                class_to_idx = json.load(f)
        else:
            raise RuntimeError("class_to_idx not found in checkpoint or run directory!")

    # 2. Resolve model architecture
    saved_args = ckpt.get("args", {})
    if model_type == "auto":
        model_name = saved_args.get("model", "baseline")
    else:
        model_name = model_type

    num_classes = len(class_to_idx)
    dropout = saved_args.get("dropout", 0.3)

    if model_name == "baseline":
        model = BaselineResNet18(num_classes=num_classes, pretrained=False, dropout=dropout)
    elif model_name == "pure_vone_resnet18":
        v1_noise = (saved_args.get("v1_noise", "on") == "on")
        model = PureVOneResNet18(num_classes=num_classes, pretrained=False, v1_noise=v1_noise, dropout=dropout)
    elif model_name == "biomimetic_vone_resnet18":
        v1_noise = (saved_args.get("v1_noise", "on") == "on")
        model = VOneResNet18(num_classes=num_classes, pretrained=False, v1_noise=v1_noise, dropout=dropout)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(dev)
    model.eval()

    orig_orientation = saved_args.get("orientation", "vertical_angled")
    orig_test_acc = saved_args.get("test_acc", ckpt.get("best_acc", None))

    # 3. Create Dataset and DataLoader
    ds = TestSplitDataset(Path(data_root), class_to_idx, scale_filter="sc1_0")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    # 4. Evaluation Loop
    total_correct = 0
    total_samples = 0
    cond_stats = defaultdict(lambda: {"correct": 0, "total": 0})

    with torch.no_grad():
        for tensors, labels, conditions, spacings in loader:
            tensors = tensors.to(dev)
            labels = labels.to(dev)

            logits = model(tensors)
            preds = logits.argmax(dim=-1)

            matches = (preds == labels).cpu().tolist()
            for match, cond in zip(matches, conditions):
                total_samples += 1
                if match:
                    total_correct += 1
                    cond_stats[cond]["correct"] += 1
                cond_stats[cond]["total"] += 1

    overall_acc = total_correct / total_samples if total_samples > 0 else 0.0

    print("\n" + "=" * 75)
    print("📊 CROSS-ORIENTATION EVALUATION RESULTS")
    print("=" * 75)
    print(f"  • Trained Orientation   : {orig_orientation.upper()}")
    print(f"  • Tested Orientation    : HORIZONTAL (Pure 0°)")
    print(f"  • OVERALL TEST ACCURACY : {overall_acc * 100:.2f}% ({total_correct}/{total_samples})")
    print("-" * 75)
    print("  Condition / Spacing Breakdown:")
    for cond in ["isolated", "sp64", "sp96", "sp128"]:
        if cond in cond_stats:
            c = cond_stats[cond]["correct"]
            t = cond_stats[cond]["total"]
            acc = c / t * 100 if t > 0 else 0.0
            print(f"    - {cond.upper():10s}: {acc:6.2f}% ({c}/{t})")

    # Spacing recovery (Bouma effect) in Horizontal:
    if "sp128" in cond_stats and "sp64" in cond_stats:
        acc_128 = cond_stats["sp128"]["correct"] / cond_stats["sp128"]["total"]
        acc_64 = cond_stats["sp64"]["correct"] / cond_stats["sp64"]["total"]
        rec = (acc_128 - acc_64) * 100
        print(f"  • Horizontal Spatial Recovery (128px - 64px): {rec:+5.2f}%")

    print("=" * 75)
    return overall_acc, cond_stats


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on cross-orientation test set")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--data_root", default="/content/crowding_trainval_dataset/crowding_trainval_dataset/horizontal",
                        help="Path to horizontal dataset root containing 'test' folder")
    parser.add_argument("--model", default="auto", choices=["auto", "baseline", "pure_vone_resnet18", "biomimetic_vone_resnet18"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        model_type=args.model,
        device=args.device,
        batch_size=args.batch
    )


if __name__ == "__main__":
    main()

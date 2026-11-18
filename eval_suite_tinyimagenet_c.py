import argparse, json, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import urllib.request
import tarfile

from datasets_tinyimagenet import PreGeneratedCanvasDataset, SweepWrapper
from models_tinyimagenet import VOneResNet18, BaselineResNet18, PureVOneResNet18
from utils_tinyimagenet import device_from_arg, ensure_dir, accuracy_from_logits

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--root", default="./data/tiny-imagenet-200")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", required=True)
    p.add_argument("--canvas", type=int, default=128)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument(
        "--model", 
        type=str, 
        required=True, 
        choices=["baseline", "biomimetic_vone_resnet18", "pure_vone_resnet18"],
        help="Model architecture to use (must match checkpoint)"
    )

    # sweeps
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 24, 32, 40, 48, 56, 64, 72, 80])
    p.add_argument("--spacings", type=int, nargs="+", default=[16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 112])
    p.add_argument("--ecc", type=int, nargs="+", default=[0, 32])
    p.add_argument("--flankers", choices=["random","sameclass","noise"], default="random")
    p.add_argument("--criterion", type=float, default=0.75)

    # TinyImageNet-C evaluation options
    p.add_argument("--tinyc_root", type=str, default=None, help="Path to TinyImageNet-C corruption files")
    p.add_argument("--tinyc_corruptions", type=str, nargs="+", default=[
        "gaussian_noise", "shot_noise", "impulse_noise",
        "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
        "snow", "frost", "fog", "brightness", "contrast",
        "elastic_transform", "pixelate", "jpeg_compression"
    ])
    return p.parse_args()

def has_sequential_head(state_dict):
    for k in state_dict.keys():
        if "fc.1.weight" in k or "head.3.weight" in k or ".resnet.m.fc.1.weight" in k:
            return True
    return False

def load_model(ckpt, model_type, device):
    print(f"\n🚀 LOADING MODEL: {model_type}")
    train_args = ckpt.get("args", {})
    dropout_val = train_args.get("dropout", 0.0)
    num_classes = train_args.get("num_classes", 200) # Default for TinyImageNet
    
    use_sequential = has_sequential_head(ckpt["state_dict"])
    effective_dropout = dropout_val if use_sequential else 0.0

    if model_type == "biomimetic_vone_resnet18":
        m = VOneResNet18(num_classes=num_classes, dropout=effective_dropout)
    elif model_type == "pure_vone_resnet18":
        m = PureVOneResNet18(num_classes=num_classes, dropout=effective_dropout)
    elif model_type == "baseline":
        m = BaselineResNet18(num_classes=num_classes, dropout=effective_dropout)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    if not use_sequential:
        if model_type == "baseline":
            l = m.m.fc[1] if isinstance(m.m.fc, torch.nn.Sequential) else m.m.fc
            m.m.fc = torch.nn.Linear(l.in_features, l.out_features)
        elif model_type in ["biomimetic_vone_resnet18", "pure_vone_resnet18"]:
            l = m.resnet.m.fc[1] if isinstance(m.resnet.m.fc, torch.nn.Sequential) else m.resnet.m.fc
            m.resnet.m.fc = torch.nn.Linear(l.in_features, l.out_features)

    if hasattr(m, "set_developmental_stage"):
        stage = ckpt["log"][-1].get("stage", "mature") if ("log" in ckpt and ckpt["log"]) else "mature"
        m.set_developmental_stage(stage)

    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.to(device)
    m.eval()
    return m

@torch.no_grad()
def eval_sweep(model, loader, device):
    acc_by_v, n_by_v = {}, {}
    for x, y, v in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        preds = logits.argmax(1)
        correct = (preds == y).float().cpu().numpy()
        v = v.cpu().numpy()
        for ci, vi in zip(correct, v):
            vi = int(vi)
            acc_by_v.setdefault(vi, 0.0)
            n_by_v.setdefault(vi, 0)
            acc_by_v[vi] += float(ci)
            n_by_v[vi] += 1
    out = []
    for v in sorted(acc_by_v.keys()):
        out.append({"value": v, "acc": acc_by_v[v] / n_by_v[v], "n": n_by_v[v]})
    return out

@torch.no_grad()
def eval_acc_only(model, loader, device):
    model.eval()
    acc_sum, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        acc_sum += accuracy_from_logits(logits, y) * x.size(0)
        n += x.size(0)
    return acc_sum / n if n > 0 else 0.0

def threshold_relative(points, criterion: float, decreasing: bool = True):
    xs = np.array([p["value"] for p in points], dtype=float)
    ys = np.array([p["acc"] for p in points], dtype=float)
    idx = np.argsort(xs)
    xs, ys = xs[idx], ys[idx]
    if decreasing:
        ys = np.minimum.accumulate(ys)
    else:
        ys = np.maximum.accumulate(ys)
    max_acc = ys.max()
    target = criterion * max_acc
    mask = (ys <= target) if decreasing else (ys >= target)
    if not mask.any(): return None
    if mask.all(): return float(xs[0])
    i = int(np.argmax(mask))
    if i == 0: return float(xs[0])
    x0, y0, x1, y1 = xs[i-1], ys[i-1], xs[i], ys[i]
    if abs(y1 - y0) < 1e-9: return float(x1)
    t = (target - y0) / (y1 - y0)
    return float(x0 + t * (x1 - x0))

# -----------------------------------------------------------------------------
# TinyImageNet-C Dataset (NPZ/NPY Based)
# -----------------------------------------------------------------------------

class TinyImageNetCDataset(Dataset):
    """Dataset loader for TinyImageNet-C.
    Expects npy files for corruptions and labels.
    """
    def __init__(self, root: str, corruption: str, severity: int, target_size: int = 48):
        super().__init__()
        assert 1 <= severity <= 5
        self.root = root
        self.corruption = corruption
        self.severity = severity
        self.target_size = target_size
        
        file_path = os.path.join(root, f"{corruption}.npy")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"TinyImageNet-C file not found: {file_path}")
        
        data = np.load(file_path) 
        labels = np.load(os.path.join(root, "labels.npy"))
        
        # DEBUG: Print shapes to verify slicing
        if severity == 1:
            print(f"  [DEBUG] Loading {corruption}.npy: shape {data.shape}")
            print(f"  [DEBUG] Loading labels.npy: shape {labels.shape}")

        # TinyImageNet-C usually has 10,000 images per severity (from val set)
        # Total in .npy = 50,000
        n_per_sev = 10000 
        
        # Safety check for different sizes
        if data.shape[0] != 50000:
             n_per_sev = data.shape[0] // 5
             if severity == 1:
                print(f"  [DEBUG] Unexpected shape! Calculating images per severity as {n_per_sev}")

        start = (severity - 1) * n_per_sev
        end = severity * n_per_sev
        self.data = data[start:end]
        self.labels = labels[start:end]

        # Normalization MUST match training
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx):
        img = self.data[idx]
        if img.dtype == np.uint8:
            img = torch.from_numpy(img).permute(2,0,1).float() / 255.0
        else:
            img = torch.from_numpy(img).permute(2,0,1).float()

        # APPLY NORMALIZATION (Crucial for correct accuracy)
        img = self.normalize(img)

        if self.target_size != 64:
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0), size=(self.target_size, self.target_size),
                mode="bilinear", align_corners=False
            ).squeeze(0)

        canvas_size = 128
        canvas = torch.zeros(3, canvas_size, canvas_size)
        h, w = img.shape[1:]
        cx = canvas_size // 2 - h // 2
        cy = canvas_size // 2 - w // 2
        
        # Place normalized image on canvas (canvas background is 0, which is close to mean after normalization if we are lucky, 
        # but technically we should fill canvas with normalized mean if we want a gray background. 
        # However, training uses 0-padding usually.)
        canvas[:, cx:cx+h, cy:cy+w] = img
        return canvas, int(self.labels[idx])

@torch.no_grad()
def eval_tinyc(model, root, corruptions, batch_size, device, target_size):
    results = {}
    for corr in corruptions:
        results[corr] = {}
        for sev in range(1, 6):
            try:
                ds = TinyImageNetCDataset(root, corr, sev, target_size=target_size)
                loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
                acc = eval_acc_only(model, loader, device)
                results[corr][sev] = acc
                print(f"  {corr} sev {sev}: {acc:.4f}")
            except Exception as e:
                print(f"  Error {corr} sev {sev}: {e}")
    return results

def main():
    args = get_args()
    device = device_from_arg(args.device)
    ensure_dir(args.out)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = load_model(ckpt, args.model, device)

    results = {
        "checkpoint": args.checkpoint,
        "model_type": args.model,
        "criterion": args.criterion,
        "clean_test_accuracy": 0.0,
        "acuity": {},
        "crowding": {}
    }
    
    train_args = ckpt.get("args", {})
    sanity_target_size = train_args.get("train_target_size", 48)

    # --- Clean Test Accuracy (formerly Sanity Check) ---
    print("\n--- Running Clean Test Accuracy Evaluation ---")
    sanity_mode = "acuity" if train_args.get("train_mode", "uncrowded") == "uncrowded" else "crowding"
    sanity_ecc = train_args.get("ecc", 0)
    sanity_spacing = None if sanity_mode == "acuity" else train_args.get("train_spacing", 32)
    
    sanity_ds = TinyImageNetCanvasDataset(
        root=args.root, train=False,
        canvas_size=args.canvas, mode=sanity_mode, stage="mature",
        ecc=sanity_ecc, target_size=sanity_target_size, spacing=sanity_spacing,
        deterministic=True
    )
    sanity_loader = DataLoader(sanity_ds, batch_size=args.batch, shuffle=False, num_workers=4)
    clean_acc = eval_acc_only(model, sanity_loader, device)
    print(f"  CLEAN TEST ACCURACY: {clean_acc:.4f}")
    results["clean_test_accuracy"] = clean_acc

    # --- Acuity ---
    print("\n--- Running Acuity Sweep ---")
    for ecc in args.ecc:
        base = TinyImageNetCanvasDataset(
            root=args.root, train=False,
            canvas_size=args.canvas, mode="acuity", stage="mature",
            ecc=ecc, target_size=max(args.sizes)
        )
        sw = SweepWrapper(base, values=args.sizes, param_name="target_size")
        loader = DataLoader(sw, batch_size=args.batch, shuffle=False, num_workers=4)
        pts = eval_sweep(model, loader, device)
        thr = threshold_relative(pts, args.criterion, decreasing=False)
        results["acuity"][str(ecc)] = {"points": pts, "threshold_size_px": thr}
        print(f"  Ecc {ecc} threshold: {thr}")

    # --- Crowding ---
    print("\n--- Running Crowding Sweep ---")
    fixed_target = sanity_target_size
    for ecc in args.ecc:
        base = TinyImageNetCanvasDataset(
            root=args.root, train=False,
            canvas_size=args.canvas, mode="crowding", stage="mature",
            flankers=args.flankers, ecc=ecc, target_size=fixed_target, spacing=min(args.spacings)
        )
        sw = SweepWrapper(base, values=args.spacings, param_name="spacing")
        loader = DataLoader(sw, batch_size=args.batch, shuffle=False, num_workers=4)
        pts = eval_sweep(model, loader, device)
        cs = threshold_relative(pts, args.criterion, decreasing=False)
        results["crowding"][str(ecc)] = {"points": pts, "critical_spacing_px": cs, "target_size_px": fixed_target}
        print(f"  Ecc {ecc} critical spacing: {cs}")

    # --- TinyImageNet-C ---
    if args.tinyc_root:
        print("\n--- Running TinyImageNet-C Evaluation ---")
        tinyc_results = eval_tinyc(model, args.tinyc_root, args.tinyc_corruptions, args.batch, device, sanity_target_size)
        results["tinyc"] = tinyc_results

    out_json = os.path.join(args.out, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone. Results saved to {out_json}")

if __name__ == "__main__":
    main()

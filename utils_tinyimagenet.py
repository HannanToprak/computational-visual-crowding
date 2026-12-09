import csv
import json
import os, random
import numpy as np
import torch

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def device_from_arg(device: str):
    if device == "auto":
        if torch.cuda.is_available():
            dev_str = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev_str = "mps"
        else:
            dev_str = "cpu"
    else:
        dev_str = device
    return torch.device(dev_str)

@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_training_logs(run_path: str, log: list, epoch_line: str = None):
    """Persist per-epoch training metrics to standalone files in `run_path`:
      - train_log.json : full structured list of epoch dicts
      - train_log.csv  : flat tabular CSV (flattens nested `lrs` dicts to `lr_<name>`)
      - train.log      : appended human-readable console line per epoch (when `epoch_line` is given)
    Rewriting JSON/CSV from `log` guarantees clean, deduplicated logs across resume.
    """
    ensure_dir(run_path)

    # 1. JSON log
    json_path = os.path.join(run_path, "train_log.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    # 2. CSV log
    if log:
        flat_rows = []
        extra_keys = []
        for row in log:
            flat = {}
            for k, v in row.items():
                if k == "lrs" and isinstance(v, dict):
                    for g_name, g_lr in v.items():
                        col = f"lr_{g_name}"
                        flat[col] = g_lr
                        if col not in extra_keys:
                            extra_keys.append(col)
                else:
                    flat[k] = v
                    if k not in extra_keys:
                        extra_keys.append(k)
            flat_rows.append(flat)

        preferred = ["epoch", "stage", "loss", "train_acc", "val_acc", "val_matched_acc", "val_sharp_acc", "lr"]
        fieldnames = [k for k in preferred if k in extra_keys]
        fieldnames += [k for k in extra_keys if k not in fieldnames and k != "sec"]
        if "sec" in extra_keys:
            fieldnames.append("sec")

        csv_path = os.path.join(run_path, "train_log.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)

    # 3. Plain-text line log
    if epoch_line is not None:
        txt_path = os.path.join(run_path, "train.log")
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(epoch_line.rstrip("\n") + "\n")

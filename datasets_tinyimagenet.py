from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import json


class SweepWrapper(Dataset):
    def __init__(self, base_ds: Dataset, values: list[int], param_name: str):
        self.base = base_ds
        self.values = values
        self.param_name = param_name
        assert param_name in ["target_size", "spacing", "ecc"]

    def __len__(self):
        return len(self.base) * len(self.values)

    def __getitem__(self, i):
        base_i = i // len(self.values)
        v_i = i % len(self.values)
        v = self.values[v_i] 

        old = getattr(self.base, self.param_name)
        setattr(self.base, self.param_name, v)
        x, y = self.base[base_i]
        setattr(self.base, self.param_name, old)

        return x, y, v


def build_shared_class_mapping(root, splits):
    """Build a single, shared class-to-index mapping from all split directories.

    Scans every split directory for class sub-folders, takes the union of all
    class names found, sorts them alphabetically, and returns a deterministic
    mapping.  Using the union (rather than a single split) makes the mapping
    robust even if one split is missing a class.

    Args:
        root: Root directory containing the split sub-directories.
        splits: Iterable of split directory names (e.g.
            ["canvas_stimuli_train_320", "canvas_stimuli_val_320",
             "canvas_stimuli_test_320"]).

    Returns:
        class_to_idx: dict  – ``{class_name: int}``
    """
    root = Path(root)
    all_classes = set()
    for split in splits:
        split_dir = root / split
        if split_dir.exists():
            for d in split_dir.iterdir():
                if d.is_dir() and not d.name.startswith("."):
                    all_classes.add(d.name)
    sorted_classes = sorted(all_classes)
    class_to_idx = {cls: i for i, cls in enumerate(sorted_classes)}
    return class_to_idx


def validate_splits(root, splits):
    """Print a diagnostic comparison of class names across splits.

    Useful for verifying that every split has the same set of classes.
    Reports missing and extra classes per split relative to the union.
    """
    root = Path(root)
    per_split = {}
    for split in splits:
        split_dir = root / split
        if split_dir.exists():
            per_split[split] = set(
                d.name for d in split_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            )
        else:
            per_split[split] = set()
            print(f"  [WARN] Split directory not found: {split_dir}")

    union = set().union(*per_split.values()) if per_split else set()

    print(f"\n{'='*60}")
    print(f"CLASS VALIDATION ACROSS SPLITS")
    print(f"{'='*60}")
    print(f"Total unique classes (union): {len(union)}")

    all_ok = True
    for split, classes in per_split.items():
        missing = union - classes
        extra = classes - union  # always empty by definition
        if missing:
            all_ok = False
            print(f"  [{split}] MISSING {len(missing)} classes: {sorted(missing)}")
        else:
            print(f"  [{split}] OK — {len(classes)} classes present")

    if all_ok:
        print("✅ All splits have identical class sets.")
    else:
        print("⚠️  Class mismatch detected!  Fix the data or use shared mapping.")
    print(f"{'='*60}\n")
    return all_ok


def save_class_mapping(class_to_idx, path):
    """Save the class mapping to a JSON file for reproducibility."""
    with open(path, "w") as f:
        json.dump(class_to_idx, f, indent=2, sort_keys=True)
    print(f"Class mapping saved to {path}  ({len(class_to_idx)} classes)")


def load_class_mapping(path):
    """Load a class mapping from a JSON file."""
    with open(path, "r") as f:
        return json.load(f)


class PreGeneratedCanvasDataset(Dataset):
    """Dataset for pre-generated canvas stimuli.
    Structure: root/split/class_name/scale_X_Y/*.png

    Args:
        root: Root directory containing split sub-directories.
        split: Name of the split sub-directory (e.g. "canvas_stimuli_train_320").
        transform: Optional torchvision transform.
        class_to_idx: Optional shared class-to-index mapping.
        scale_filter: Optional substring filter for scale (e.g. 'sc1_0' for full-scale only).
    """
    def __init__(self, root, split="train", transform=None, class_to_idx=None, scale_filter=None):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.scale_filter = scale_filter
        
        self.split_dir = self.root / split
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.split_dir}")
            
        self.image_paths = []
        self.labels = []
        
        # --- Shared or per-split class mapping ---
        local_classes = sorted([
            d.name for d in self.split_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ])

        if class_to_idx is not None:
            # Use the provided shared mapping
            self.class_to_idx = class_to_idx
            self.classes = sorted(class_to_idx.keys())
            # Warn about classes on disk that are not in the shared mapping
            unknown = set(local_classes) - set(class_to_idx.keys())
            if unknown:
                print(f"  [WARN] {split}: {len(unknown)} class dir(s) not in shared mapping and will be skipped: {sorted(unknown)}")
        else:
            # Legacy behaviour: build mapping from this split alone
            self.classes = local_classes
            self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
            print(f"  [INFO] {split}: No shared mapping provided — building per-split mapping ({len(self.classes)} classes). "
                  f"This may cause label misalignment across splits!")
        
        scale_info = f" (filtered to '{self.scale_filter}')" if self.scale_filter else ""
        print(f"Loading {split} set from {self.split_dir}{scale_info}...")
        skipped_classes = 0
        for cls_name in local_classes:
            if cls_name not in self.class_to_idx:
                skipped_classes += 1
                continue
            cls_dir = self.split_dir / cls_name
            # Gather all png files in all subfolders (scales)
            images = list(cls_dir.rglob("*.png"))
            if self.scale_filter is not None:
                images = [p for p in images if self.scale_filter in p.name]
            for img_path in images:
                self.image_paths.append(img_path)
                self.labels.append(self.class_to_idx[cls_name])
        
        print(f"  Found {len(set(self.labels))} classes and {len(self.image_paths)} images"
              + (f" (skipped {skipped_classes} unknown classes)" if skipped_classes else "")
              + ".")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label


# --- Dynamic On-The-Fly Crowding Dataset Export ---
from dynamic_datasets_tinyimagenet import DynamicCrowdingDataset


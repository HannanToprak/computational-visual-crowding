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


def detect_split_names(root):
    """Auto-detect train/val/test split directory names inside `root`.
    Supports standard (`train`, `val`, `test`) and pre-generated canvas naming
    (`canvas_stimuli_train_320`, `canvas_stimuli_val_320`, `canvas_stimuli_test_320`).
    """
    root_p = Path(root)
    presets = [
        ("train", "val", "test"),
        ("canvas_stimuli_train_320", "canvas_stimuli_val_320", "canvas_stimuli_test_320"),
        ("canvas_stimuli_train", "canvas_stimuli_val", "canvas_stimuli_test"),
    ]
    for tr, va, te in presets:
        if (root_p / tr).exists() and (root_p / va).exists():
            return tr, va, (te if (root_p / te).exists() else va)

    # Generic fallback: match directories containing train/val/test
    if root_p.exists():
        dirs = [d.name for d in sorted(root_p.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        tr = next((d for d in dirs if "train" in d.lower()), None)
        va = next((d for d in dirs if "val" in d.lower()), None)
        te = next((d for d in dirs if "test" in d.lower()), None)
        if tr and va:
            return tr, va, (te or va)

    raise FileNotFoundError(
        f"Could not detect train/val split directories under '{root}'. "
        f"Expected 'train'/'val' or 'canvas_stimuli_train_320'/'canvas_stimuli_val_320'."
    )


def resolve_isolated_root(root_arg):
    """Locate the directory containing isolated train/val/test split folders.
    Handles direct paths, nested zip extraction (e.g. root/Final_canvas_data/canvas_stimuli_train_320),
    and common Colab extraction directories.
    Returns:
        (resolved_root: Path, splits: tuple[str, str, str])
    """
    root_p = Path(root_arg)
    candidates = [root_p]
    if root_p.exists() and root_p.is_dir():
        for sub in sorted(root_p.iterdir()):
            if sub.is_dir() and not sub.name.startswith(".") and sub.name != "__MACOSX":
                candidates.append(sub)
    # Common Colab fallback paths if user passed placeholder path
    candidates.extend([
        Path("/content/Final_canvas_data"),
        Path("/content"),
        Path("/content/drive/MyDrive/Final_canvas_data"),
    ])
    for cand in candidates:
        if not cand.exists() or not cand.is_dir():
            continue
        try:
            splits = detect_split_names(cand)
            return cand, splits
        except FileNotFoundError:
            continue

    existing_info = ""
    if root_p.exists() and root_p.is_dir():
        kids = [d.name for d in sorted(root_p.iterdir()) if not d.name.startswith(".")][:10]
        existing_info = f" Found inside '{root_p}': {kids}."
    else:
        existing_info = f" Path '{root_p}' does not exist."
    raise FileNotFoundError(
        f"Could not locate isolated train/val split directories from '{root_arg}'.{existing_info} "
        f"Pass --isolated_root pointing to the folder containing 'canvas_stimuli_train_320'/'canvas_stimuli_val_320' "
        f"(e.g. '/content/Final_canvas_data') or 'train'/'val'."
    )


def _normalize_filters(flt):
    if flt is None:
        return []
    if isinstance(flt, str):
        return [flt] if flt else []
    return [str(x) for x in flt if x]


class PreGeneratedCanvasDataset(Dataset):
    """Dataset for pre-generated canvas stimuli.
    Structure: root/split/class_name/[scale_X_Y/]*.png

    Args:
        root: Root directory containing split sub-directories.
        split: Name of the split sub-directory (e.g. "canvas_stimuli_train_320" or "train").
        transform: Optional torchvision transform.
        class_to_idx: Optional shared class-to-index mapping.
        scale_filter: Optional substring filter for scale (e.g. 'sc1_0' for full-scale only).
        include_filter: Optional substring or list of substrings (at least one must appear in filename/path).
        exclude_filter: Optional substring or list of substrings (none may appear in filename/path).
    """
    def __init__(self, root, split="train", transform=None, class_to_idx=None, scale_filter=None,
                 include_filter=None, exclude_filter=None):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.scale_filter = scale_filter
        self.include_filters = _normalize_filters(include_filter)
        self.exclude_filters = _normalize_filters(exclude_filter)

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

        filter_notes = []
        if self.scale_filter:
            filter_notes.append(f"scale='{self.scale_filter}'")
        if self.include_filters:
            filter_notes.append(f"include={self.include_filters}")
        if self.exclude_filters:
            filter_notes.append(f"exclude={self.exclude_filters}")
        filter_info = f" ({', '.join(filter_notes)})" if filter_notes else ""
        print(f"Loading {split} set from {self.split_dir}{filter_info}...")
        skipped_classes = 0
        for cls_name in local_classes:
            if cls_name not in self.class_to_idx:
                skipped_classes += 1
                continue
            cls_dir = self.split_dir / cls_name
            # Gather all png files in all subfolders (scales)
            images = sorted(cls_dir.rglob("*.png"))
            if self.scale_filter is not None:
                images = [
                    p for p in images
                    if (self.scale_filter in p.name)
                    or (self.scale_filter == "sc1_0" and "scale_1_0" in p.parts)
                ]
            if self.include_filters:
                images = [p for p in images if any(f in p.name or f in str(p) for f in self.include_filters)]
            if self.exclude_filters:
                images = [p for p in images if not any(f in p.name or f in str(p) for f in self.exclude_filters)]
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


class MixedOrientationDataset(Dataset):
    """Strict 50% Vertical + 50% Horizontal combined dataset wrapper.
    Works seamlessly with both PreGeneratedCanvasDataset (static) and
    DynamicCrowdingDataset (online sampling), forwarding set_epoch/set_progress.

    When `paired_canonical=True` (for DynamicCrowdingDataset where both `vertical_ds`
    and `horizontal_ds` have identical canonical length N = num_targets * slots_per_target),
    the epoch length stays N (e.g. 36,000) and each canonical (target, slot) pair is
    deterministically assigned 50% Vertical / 50% Horizontal using checkerboard parity
    `((idx // slots_per_target) + (idx % slots_per_target)) % 2`, guaranteeing exact
    50%/50% balance per class, per spacing, and across the full epoch while keeping
    the 25% isolated / 75% crowded ratio intact.
    """
    def __init__(
        self,
        vertical_ds: Dataset,
        horizontal_ds: Dataset,
        paired_canonical: bool = False,
        slots_per_target: int = 20,
        manifest_dir=None,
    ):
        self.vertical_ds = vertical_ds
        self.horizontal_ds = horizontal_ds
        self.paired_canonical = paired_canonical
        self.slots_per_target = max(1, int(slots_per_target))
        self.manifest_dir = Path(manifest_dir) if manifest_dir else None
        if self.manifest_dir is not None:
            self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self.n_vert = len(vertical_ds)
        self.n_horiz = len(horizontal_ds)
        if self.n_vert == 0 or self.n_horiz == 0:
            raise ValueError(
                f"MixedOrientationDataset requires non-empty vertical and horizontal datasets "
                f"(got vertical={self.n_vert}, horizontal={self.n_horiz})."
            )
        if self.paired_canonical and self.n_vert != self.n_horiz:
            raise ValueError(
                f"paired_canonical=True requires equal dataset lengths "
                f"(got vertical={self.n_vert}, horizontal={self.n_horiz})."
            )
        self.n_per_ori = max(self.n_vert, self.n_horiz)

    def __len__(self):
        if self.paired_canonical:
            return self.n_vert
        return 2 * self.n_per_ori

    def __getitem__(self, idx):
        if self.paired_canonical:
            t_idx = idx // self.slots_per_target
            s_idx = idx % self.slots_per_target
            if (t_idx + s_idx) % 2 == 0:
                return self.vertical_ds[idx]
            return self.horizontal_ds[idx]
        pair_idx = idx // 2
        if idx % 2 == 0:
            return self.vertical_ds[pair_idx % self.n_vert]
        return self.horizontal_ds[pair_idx % self.n_horiz]

    def _export_mixed_epoch_manifest(self, epoch: int):
        """Export the exact 36,000-row unified mixed manifest actually presented in this epoch."""
        if not (self.paired_canonical and self.manifest_dir is not None):
            return
        if not (hasattr(self.vertical_ds, "raw_targets") and hasattr(self.vertical_ds, "slots")
                and hasattr(self.vertical_ds, "_sample_flanker")):
            return
        import csv
        import random as _py_random

        try:
            from dynamic_datasets_tinyimagenet import CLASS_TO_SUPERCAT
        except ImportError:
            CLASS_TO_SUPERCAT = {}

        manifest_file = self.manifest_dir / f"dynamic_train_manifest_epoch_{epoch:03d}.csv"
        fieldnames = [
            "epoch", "canonical_idx", "condition_type", "target_class", "target_image",
            "target_supercategory", "flanker_class", "flanker_image", "scale",
            "spacing_px", "angle_deg", "similarity", "orientation",
        ]
        num_slots = self.slots_per_target
        with open(manifest_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for canonical_idx in range(len(self)):
                t_idx = canonical_idx // num_slots
                s_idx = canonical_idx % num_slots
                sub_ds = self.vertical_ds if (t_idx + s_idx) % 2 == 0 else self.horizontal_ds
                slot_info = sub_ds.slots[s_idx]
                if len(slot_info) == 4:
                    cond_type, scale, spacing, angle = slot_info
                else:
                    cond_type, scale, spacing = slot_info
                    angle = 90.0 if sub_ds.orientation == "vertical" else 0.0

                target_item = sub_ds.raw_targets[t_idx]
                t_cls = target_item["cls"]
                t_stem = target_item["stem"]
                t_supercat = CLASS_TO_SUPERCAT.get(t_cls, "unknown")

                sample_seed = sub_ds.seed + epoch * 1000003 + t_idx * 7919 + s_idx * 17
                rng_sample = _py_random.Random(sample_seed)
                if cond_type == "isolated":
                    f_cls = "none"
                    f_stem = "none"
                    similarity = "isolated"
                    ori_out = "isolated"
                else:
                    f_cls, flanker_item, similarity = sub_ds._sample_flanker(t_cls, rng_sample)
                    f_stem = flanker_item["stem"]
                    ori_out = sub_ds.orientation

                writer.writerow({
                    "epoch": epoch,
                    "canonical_idx": canonical_idx,
                    "condition_type": cond_type,
                    "target_class": t_cls,
                    "target_image": f"{t_stem}.png",
                    "target_supercategory": t_supercat,
                    "flanker_class": f_cls,
                    "flanker_image": f"{f_stem}.png" if f_stem != "none" else "none",
                    "scale": scale,
                    "spacing_px": spacing,
                    "angle_deg": angle,
                    "similarity": similarity,
                    "orientation": ori_out,
                })

    def set_epoch(self, epoch: int):
        if hasattr(self.vertical_ds, "set_epoch"):
            self.vertical_ds.set_epoch(epoch)
        if hasattr(self.horizontal_ds, "set_epoch"):
            self.horizontal_ds.set_epoch(epoch)
        self._export_mixed_epoch_manifest(epoch)

    def set_progress(self, progress: float):
        if hasattr(self.vertical_ds, "set_progress"):
            self.vertical_ds.set_progress(progress)
        if hasattr(self.horizontal_ds, "set_progress"):
            self.horizontal_ds.set_progress(progress)


class IsolatedOnlyDynamicWrapper(Dataset):
    """Step-matched 100%-isolated wrapper around `DynamicCrowdingDataset` for the
    Continued-Isolated Causal Control (RQ1 Experiment 1).

    Preserves the exact canonical epoch length (`len(base_ds)`, e.g. 36,000 samples/epoch
    = 1,800 targets x 20 slots -> 45,000 gradient steps across 40 epochs at batch=32) and
    exact rendering pipeline (background, scale, centering, transforms), while routing
    100% of slots exclusively to `cond_type == 'isolated'` slots (0% flankers).
    """
    def __init__(self, base_ds: Dataset, manifest_dir=None):
        self.base_ds = base_ds
        self.manifest_dir = Path(manifest_dir) if manifest_dir is not None else None
        slots = getattr(base_ds, "slots", None)
        if not slots:
            raise RuntimeError(
                "IsolatedOnlyDynamicWrapper requires a DynamicCrowdingDataset with a non-empty `.slots` attribute."
            )
        self.slots_per_target = len(slots)
        self.iso_slot_indices = [
            i for i, s in enumerate(slots)
            if isinstance(s, (tuple, list)) and len(s) > 0 and str(s[0]).lower() == "isolated"
        ]
        if not self.iso_slot_indices:
            raise RuntimeError(
                f"No 'isolated' slots found in base_ds.slots ({slots[:5]}...); cannot build 100%-isolated control."
            )
        self._info_written = False

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        t_idx = idx // self.slots_per_target
        s_idx = idx % self.slots_per_target
        mapped_slot = self.iso_slot_indices[s_idx % len(self.iso_slot_indices)]
        mapped_idx = t_idx * self.slots_per_target + mapped_slot
        return self.base_ds[mapped_idx]

    def set_epoch(self, epoch: int):
        if hasattr(self.base_ds, "set_epoch"):
            self.base_ds.set_epoch(epoch)
        if self.manifest_dir is not None and not self._info_written:
            self.manifest_dir.mkdir(parents=True, exist_ok=True)
            info = {
                "control_mode": "continued_isolated_only",
                "samples_per_epoch": len(self),
                "slots_per_target": self.slots_per_target,
                "isolated_slot_indices": self.iso_slot_indices,
                "flanker_fraction": 0.0,
                "isolated_fraction": 1.0,
            }
            with open(self.manifest_dir / "isolated_control_info.json", "w") as f:
                json.dump(info, f, indent=2)
            self._info_written = True

    def set_progress(self, progress: float):
        if hasattr(self.base_ds, "set_progress"):
            self.base_ds.set_progress(progress)


# --- Dynamic On-The-Fly Crowding Dataset Export (optional module) ---
try:
    from dynamic_datasets_tinyimagenet import DynamicCrowdingDataset
except ImportError:
    DynamicCrowdingDataset = None


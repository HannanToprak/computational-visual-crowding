"""
tests/test_two_step_pipeline.py
===============================
Comprehensive unit & end-to-end smoke tests for:
  - Extended VOneNet (extended_vonenet), VOneNet (vonenet), CORnet-S (cornet_s), Baseline
  - Shared ResNet-18 backend feature alignment (Extended VOneNet vs CORnet-S)
  - Strategy 1 (v4_only): strict freezing + low LR + standard-only enforcement
  - Strategy 2 (v1_v2_v4): differential LR (1/2 and 1/3) + fixed Gabor V1 in Extended VOneNet
  - Full end-to-end 2-step pipeline (Step 1 biomimetic & standard -> Step 2 Strategy 1 & 2)
  - Checkpoint handoff, frozen FC bit-for-bit invariance, and evaluate_crowding_suite compatibility
"""

import json
import os
import py_compile
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_torchvision_for_local_test():
    """If torchvision is unavailable in the local test interpreter, install a faithful
    in-memory ResNet-18 + transforms shim so real PyTorch training/eval tests can run locally."""
    try:
        import torchvision  # noqa: F401
        return False
    except ImportError:
        pass

    class _BasicBlock(nn.Module):
        expansion = 1

        def __init__(self, in_planes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.downsample = downsample

        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            out += identity
            return self.relu(out)

    class _ResNet18(nn.Module):
        def __init__(self, num_classes=1000):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = self._make_layer(64, 2, stride=1)
            self.layer2 = self._make_layer(128, 2, stride=2)
            self.layer3 = self._make_layer(256, 2, stride=2)
            self.layer4 = self._make_layer(512, 2, stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512, num_classes)

        def _make_layer(self, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.inplanes != planes:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes),
                )
            layers = [_BasicBlock(self.inplanes, planes, stride=stride, downsample=downsample)]
            self.inplanes = planes
            for _ in range(1, blocks):
                layers.append(_BasicBlock(self.inplanes, planes))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            x = torch.flatten(self.avgpool(x), 1)
            return self.fc(x)

    class _ResNet18Weights:
        IMAGENET1K_V1 = "IMAGENET1K_V1"

    def _resnet18(weights=None):
        return _ResNet18()

    class _Compose:
        def __init__(self, ops):
            self.ops = ops

        def __call__(self, x):
            for op in self.ops:
                x = op(x)
            return x

    class _ToTensor:
        def __call__(self, img):
            arr = np.asarray(img, dtype=np.float32) / 255.0
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    class _Normalize:
        def __init__(self, mean, std):
            self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
            self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        def __call__(self, x):
            return (x - self.mean) / self.std

    class _NoOpTransform:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x):
            return x

    class _InterpolationMode:
        BILINEAR = "bilinear"

    tv = types.ModuleType("torchvision")
    tv_models = types.ModuleType("torchvision.models")
    tv_models.resnet18 = _resnet18
    tv_models.ResNet18_Weights = _ResNet18Weights

    tv_transforms = types.ModuleType("torchvision.transforms")
    tv_transforms.Compose = _Compose
    tv_transforms.ToTensor = _ToTensor
    tv_transforms.Normalize = _Normalize
    tv_transforms.ColorJitter = _NoOpTransform
    tv_transforms.RandomHorizontalFlip = _NoOpTransform
    tv_transforms.RandomRotation = _NoOpTransform
    tv_transforms.RandomAffine = _NoOpTransform
    tv_transforms.InterpolationMode = _InterpolationMode

    tv.models = tv_models
    tv.transforms = tv_transforms
    sys.modules["torchvision"] = tv
    sys.modules["torchvision.models"] = tv_models
    sys.modules["torchvision.transforms"] = tv_transforms
    return True


USED_SHIM = _ensure_torchvision_for_local_test()

from models_tinyimagenet import (  # noqa: E402
    CORnetSOriginal,
    CORnetSResNet18,
    CORnetZDivisiveNormResNet18,
    CORnetZOriginal,
    CORnetZResNet18,
    ExtendedVOneResNet18,
    VOneNetResNet18,
    build_model,
    configure_training_strategy,
    normalize_model_name,
    parse_ratio,
    set_frozen_modules_eval,
)
import train_crowding_tinyimagenet  # noqa: E402
import train_two_step_crowding  # noqa: E402
import evaluate_crowding_suite  # noqa: E402


def test_syntax_all_scripts():
    py_files = [
        "models_tinyimagenet.py",
        "datasets_tinyimagenet.py",
        "stimuli_tinyimagenet.py",
        "utils_tinyimagenet.py",
        "train_crowding_tinyimagenet.py",
        "train_two_step_crowding.py",
        "evaluate_crowding_suite.py",
        "eval_cross_orientation.py",
        "eval_suite_tinyimagenet_c.py",
        "eval_corruptions_two_step.py",
        "analyze_representations_two_step.py",
    ]
    for fname in py_files:
        py_compile.compile(str(REPO_ROOT / fname), doraise=True)
    print(f"✅ [1/6] Syntax compilation passed for all {len(py_files)} repository Python files.")


def test_naming_and_architecture_alignment():
    assert normalize_model_name("biomimetic_vone_resnet18") == "extended_vonenet"
    assert normalize_model_name("extended_vonenet") == "extended_vonenet"
    assert normalize_model_name("pure_vone_resnet18") == "vonenet"
    assert normalize_model_name("vonenet") == "vonenet"
    assert normalize_model_name("cornet") == "cornet_s"
    assert normalize_model_name("cornet_s") == "cornet_s"
    assert normalize_model_name("cornet_s_orig") == "cornet_s_orig"
    assert normalize_model_name("cornet_s_orig_step1_standard_seed0") == "cornet_s_orig"
    assert normalize_model_name("cornet_z") == "cornet_z"
    assert normalize_model_name("cornet_z_orig") == "cornet_z_orig"
    assert normalize_model_name("cornet_z_orig_step1_standard_seed0") == "cornet_z_orig"
    assert normalize_model_name("cornetz") == "cornet_z"
    assert normalize_model_name("cornet_z_dn") == "cornet_z_dn"
    assert normalize_model_name("cornet_z_dn_step1_biomimetic_seed0") == "cornet_z_dn"
    assert normalize_model_name("cornet_z_step1_biomimetic_seed0") == "cornet_z"
    assert normalize_model_name("cornet_s_step1_biomimetic_seed0") == "cornet_s"
    assert normalize_model_name("baseline") == "baseline"

    assert abs(parse_ratio("1/2") - 0.5) < 1e-12
    assert abs(parse_ratio("1/3") - (1.0 / 3.0)) < 1e-12
    assert abs(parse_ratio(0.5) - 0.5) < 1e-12

    x = torch.randn(2, 3, 64, 64)
    ext = build_model("extended_vonenet", num_classes=5, dropout=0.3, pretrained=False)
    cor = build_model("cornet_s", num_classes=5, dropout=0.3, pretrained=False)
    cor_orig = build_model("cornet_s_orig", num_classes=5, dropout=0.3, pretrained=False)
    corz = build_model("cornet_z", num_classes=5, dropout=0.3, pretrained=False)
    corz_orig = build_model("cornet_z_orig", num_classes=5, dropout=0.3, pretrained=False)
    corz_dn = build_model("cornet_z_dn", num_classes=5, dropout=0.3, pretrained=False)
    vone = build_model("vonenet", num_classes=5, dropout=0.3, pretrained=False)
    base = build_model("baseline", num_classes=5, dropout=0.3, pretrained=False)

    assert isinstance(ext, ExtendedVOneResNet18)
    assert isinstance(cor, CORnetSResNet18)
    assert isinstance(cor_orig, CORnetSOriginal)
    assert isinstance(corz, CORnetZResNet18)
    assert isinstance(corz_orig, CORnetZOriginal)
    assert isinstance(corz_dn, CORnetZDivisiveNormResNet18)
    assert isinstance(vone, VOneNetResNet18)

    # Verify identical spatial & channel interface entering shared ResNet-18 backend
    with torch.no_grad():
        ext_feat = torch.relu(ext.adapter_bn(ext.adapter(ext.v4(ext.v2(ext.v1(x))))))
        cor_feat = torch.relu(cor.adapter_bn(cor.adapter(cor.v4(cor.v2(cor.v1(x))))))
        corz_feat = torch.relu(corz.adapter_bn(corz.adapter(corz.v4(corz.v2(corz.v1(x))))))
        corz_dn_feat = torch.relu(corz_dn.adapter_bn(corz_dn.adapter(corz_dn.v4(corz_dn.v2(corz_dn.v1(x))))))
        assert ext_feat.shape == cor_feat.shape == corz_feat.shape == corz_dn_feat.shape == (2, 64, 16, 16), (
            f"Backend input mismatch: ext={ext_feat.shape} vs cor={cor_feat.shape} vs corz={corz_feat.shape} vs corz_dn={corz_dn_feat.shape}"
        )

        for name, m in [("extended_vonenet", ext), ("cornet_s", cor), ("cornet_s_orig", cor_orig), ("cornet_z", corz), ("cornet_z_orig", corz_orig), ("cornet_z_dn", corz_dn), ("vonenet", vone), ("baseline", base)]:
            out = m(x)
            assert out.shape == (2, 5), f"{name} bad output shape: {out.shape}"

    print("✅ [2/6] Model naming, forward passes, and shared ResNet-18 backend alignment verified.")


def _snapshot_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _changed_prefixes(before, after):
    changed = set()
    for k in before:
        if not torch.equal(before[k], after[k]):
            changed.add(k.split(".")[0])
    return changed


def test_strategy1_v4_only_invariants():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3])
    ce = nn.CrossEntropyLoss()

    for m_name in ["extended_vonenet", "cornet_s", "cornet_z", "cornet_z_dn"]:
        model = build_model(m_name, num_classes=5, dropout=0.3, pretrained=False)
        param_groups, summary = configure_training_strategy(
            model=model,
            model_name=m_name,
            strategy="v4_only",
            v4_lr=1e-4,
            weight_decay=5e-4,
        )
        assert len(param_groups) == 1
        assert param_groups[0]["name"] == "v4"
        assert abs(param_groups[0]["lr"] - 1e-4) < 1e-12
        assert summary["sections"]["v4"]["trainable_params"] > 0
        for frozen_sec in ["v1", "v2", "adapter", "adapter_bn", "resnet_backbone", "resnet_fc"]:
            assert summary["sections"][frozen_sec]["trainable_params"] == 0, f"{m_name}: {frozen_sec} should be frozen!"

        opt = torch.optim.AdamW(param_groups)
        before = _snapshot_state(model)

        model.train()
        set_frozen_modules_eval(model)
        # Verify frozen FC dropout and adapter_bn are in eval mode
        assert not model.adapter_bn.training
        assert not model.resnet.m.fc.training

        opt.zero_grad()
        loss = ce(model(x), y)
        loss.backward()
        opt.step()

        after = _snapshot_state(model)
        changed = _changed_prefixes(before, after)
        assert changed == {"v4"}, f"Strategy 1 ({m_name}): expected ONLY {{'v4'}} to change, got {changed}"

    # Also verify standalone original CORnet-S & CORnet-Z (cornet_s_orig, cornet_z_orig)
    for orig_name in ["cornet_s_orig", "cornet_z_orig"]:
        for ulevel, exp_changed in [
            ("layer4", {"it", "fc"}),
            ("layer34", {"v4", "it", "fc"}),
            ("full", {"v1", "v2", "v4", "it", "fc"}),
        ]:
            m_orig = build_model(orig_name, num_classes=5, dropout=0.3, pretrained=False)
            pgs, _ = configure_training_strategy(
                model=m_orig, model_name=orig_name, strategy="step1_isolated",
                base_lr=1e-3, backbone_lr_scale=0.01, unfreeze_level=ulevel,
            )
            opt = torch.optim.AdamW(pgs)
            before = _snapshot_state(m_orig)
            m_orig.train(); set_frozen_modules_eval(m_orig)
            opt.zero_grad(); ce(m_orig(x), y).backward(); opt.step()
            changed = _changed_prefixes(before, _snapshot_state(m_orig))
            assert changed == exp_changed, f"{orig_name} Step 1 ({ulevel}): expected {exp_changed}, got {changed}"

        for s2_strat, exp_changed in [("v4_only", {"v4"}), ("v1_v2_v4", {"v1", "v2", "v4"})]:
            m_orig = build_model(orig_name, num_classes=5, dropout=0.3, pretrained=False)
            pgs, _ = configure_training_strategy(
                model=m_orig, model_name=orig_name, strategy=s2_strat,
                v4_lr=1e-4, early_lr_ratio="1/3",
            )
            opt = torch.optim.AdamW(pgs)
            before = _snapshot_state(m_orig)
            m_orig.train(); set_frozen_modules_eval(m_orig)
            assert not m_orig.fc.training, f"{orig_name} frozen fc dropout must be in eval mode!"
            opt.zero_grad(); ce(m_orig(x), y).backward(); opt.step()
            changed = _changed_prefixes(before, _snapshot_state(m_orig))
            assert changed == exp_changed, f"{orig_name} Step 2 ({s2_strat}): expected {exp_changed}, got {changed}"

    print("✅ [3/6] Strategy 1 (v4_only) & cornet_s_orig / cornet_z_orig strict weight & BN freezing invariant passed.")


def test_strategy2_v1_v2_v4_invariants():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3])
    ce = nn.CrossEntropyLoss()

    for ratio_str, ratio_val in [("1/2", 0.5), ("1/3", 1.0 / 3.0)]:
        v4_lr = 1.5e-4
        expected_early_lr = v4_lr * ratio_val

        # --- CORnet-S & CORnet-Z: V1, V2, V4 all trainable; V1 & V2 at ratio * v4_lr ---
        for cor_name in ["cornet_s", "cornet_z", "cornet_z_dn"]:
            cor = build_model(cor_name, num_classes=5, dropout=0.3, pretrained=False)
            pgs, summary = configure_training_strategy(
                model=cor,
                model_name=cor_name,
                strategy="v1_v2_v4",
                v4_lr=v4_lr,
                early_lr_ratio=ratio_str,
            )
            by_name = {g["name"]: g for g in pgs}
            assert set(by_name.keys()) == {"v1", "v2", "v4"}
            assert abs(by_name["v4"]["lr"] - v4_lr) < 1e-12
            assert abs(by_name["v2"]["lr"] - expected_early_lr) < 1e-12
            assert abs(by_name["v1"]["lr"] - expected_early_lr) < 1e-12
            for frozen_sec in ["adapter", "adapter_bn", "resnet_backbone", "resnet_fc"]:
                assert summary["sections"][frozen_sec]["trainable_params"] == 0

            opt = torch.optim.AdamW(pgs)
            before = _snapshot_state(cor)
            cor.train()
            set_frozen_modules_eval(cor)
            opt.zero_grad()
            ce(cor(x), y).backward()
            opt.step()
            changed = _changed_prefixes(before, _snapshot_state(cor))
            assert changed == {"v1", "v2", "v4"}, f"{cor_name} Strategy 2 ({ratio_str}): expected v1/v2/v4, got {changed}"

        # --- Extended VOneNet: V2, V4 trainable; V1 fixed Gabor stays frozen; V2 at ratio * v4_lr ---
        ext = build_model("extended_vonenet", num_classes=5, dropout=0.3, pretrained=False)
        pgs, summary = configure_training_strategy(
            model=ext,
            model_name="extended_vonenet",
            strategy="v1_v2_v4",
            v4_lr=v4_lr,
            early_lr_ratio=ratio_str,
        )
        by_name = {g["name"]: g for g in pgs}
        assert set(by_name.keys()) == {"v2", "v4"}
        assert abs(by_name["v4"]["lr"] - v4_lr) < 1e-12
        assert abs(by_name["v2"]["lr"] - expected_early_lr) < 1e-12
        for frozen_sec in ["v1", "adapter", "adapter_bn", "resnet_backbone", "resnet_fc"]:
            assert summary["sections"][frozen_sec]["trainable_params"] == 0

        opt = torch.optim.AdamW(pgs)
        before = _snapshot_state(ext)
        ext.train()
        set_frozen_modules_eval(ext)
        opt.zero_grad()
        ce(ext(x), y).backward()
        opt.step()
        changed = _changed_prefixes(before, _snapshot_state(ext))
        assert changed == {"v2", "v4"}, f"Extended VOneNet Strategy 2 ({ratio_str}): expected v2/v4, got {changed}"

    print("✅ [4/6] Strategy 2 (v1_v2_v4) differential LR (1/2 & 1/3) & freeze invariants passed.")


def _create_dummy_dataset(root: Path, splits, classes, n_per_class=4, img_size=64, fname_suffix="sc1_0_sp64"):
    rng = np.random.RandomState(42)
    for sp in splits:
        for cls in classes:
            d = root / sp / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                arr = rng.randint(0, 256, size=(img_size, img_size, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{cls}_{i}_{fname_suffix}.png")


def _create_dummy_eval_suite(root: Path, classes, img_size=64):
    rng = np.random.RandomState(123)
    conditions = [
        ("ecc0_isolated", "iso", 0),
        ("ecc0_horizontal_random", "sp64", 64),
        ("ecc0_vertical_random", "sp64", 64),
    ]
    for cond, sp_tag, _ in conditions:
        for cls in classes:
            d = root / cond / cls
            d.mkdir(parents=True, exist_ok=True)
            arr = rng.randint(0, 256, size=(img_size, img_size, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"{cls}_{sp_tag}.png")


def test_standard_mode_enforcement_in_crowding_script():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            train_crowding_tinyimagenet.main([
                "--model", "cornet_s",
                "--training_mode", "curriculum",
                "--finetune_strategy", "v4_only",
                "--root", tmp,
                "--no_pretrained",
            ])
            raise AssertionError("Expected ValueError when using curriculum mode with v4_only!")
        except ValueError as e:
            assert "standard" in str(e).lower()
    print("✅ [5/6] Step 2 standard-mode-only guard verified.")


def test_end_to_end_two_step_pipeline_and_eval():
    classes = ["class_a", "class_b", "class_c"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        iso_root = tmp / "isolated_ds"
        crowd_root = tmp / "crowding_ds"
        eval_stim_root = tmp / "eval_stimuli"
        out_dir = tmp / "runs_two_step"
        eval_out = tmp / "eval_out"

        # Use canvas_stimuli_*_320 naming for isolated to verify auto-detection!
        _create_dummy_dataset(
            iso_root,
            splits=["canvas_stimuli_train_320", "canvas_stimuli_val_320", "canvas_stimuli_test_320"],
            classes=classes,
            n_per_class=2,
            img_size=64,
            fname_suffix="isolated",
        )
        # Create BOTH vertical and horizontal crowding splits to test mixed (50% V + 50% H)!
        _create_dummy_dataset(
            crowd_root / "vertical",
            splits=["train", "val", "test"],
            classes=classes,
            n_per_class=2,
            img_size=64,
            fname_suffix="sc1_0_sp64",
        )
        _create_dummy_dataset(
            crowd_root / "horizontal",
            splits=["train", "val", "test"],
            classes=classes,
            n_per_class=2,
            img_size=64,
            fname_suffix="sc1_0_sp64",
        )
        _create_dummy_eval_suite(eval_stim_root, classes=classes, img_size=64)

        # Verify MixedOrientationDataset exact 50% Vertical + 50% Horizontal ratio & sibling auto-resolution
        resolved_mixed = train_crowding_tinyimagenet.resolve_data_target(str(crowd_root / "vertical"), "mixed")
        assert resolved_mixed["vertical"].name == "vertical"
        assert resolved_mixed["horizontal"].name == "horizontal"

        results = train_two_step_crowding.main([
            "--phase", "all",
            "--models", "extended_vonenet", "cornet_z", "cornet_s",
            "--step1_modes", "biomimetic", "standard",
            "--step2_strategies", "v4_only", "v1_v2_v4",
            "--isolated_root", str(iso_root),
            "--crowding_root", str(crowd_root),
            "--orientation", "mixed",
            "--step1_epochs_early", "1",
            "--step1_epochs_intermediate", "1",
            "--step1_epochs_mature", "1",
            "--step1_epochs_standard", "1",
            "--step2_epochs", "1",
            "--step2_v4_lr", "1e-4",
            "--step2_early_lr_ratio", "1/3",
            "--save_every", "1",
            "--batch", "2",
            "--num_workers", "0",
            "--device", "cpu",
            "--no_amp",
            "--no_pretrained",
            "--seeds", "0",
            "--out_dir", str(out_dir),
        ])

        assert len(results["step1_isolated"]) == 6, f"Expected 6 Step 1 runs, got {len(results['step1_isolated'])}"
        assert len(results["step2_crowding"]) == 12, f"Expected 12 Step 2 runs, got {len(results['step2_crowding'])}"
        assert (out_dir / "pipeline_summary.json").exists()
        assert (out_dir / "PIPELINE_REPORT.md").exists()

        # Verify frozen FC weights in every Step 2 checkpoint match its Step 1 init checkpoint bit-for-bit,
        # verify Step 2 initialized from Step 1's last.pt by default,
        # and verify periodic epoch_001.pt + last.pt checkpoints were saved alongside best.pt and latest.pt!
        for r1 in results["step1_isolated"]:
            assert (Path(r1["run_path"]) / "last.pt").exists(), f"Missing last.pt in {r1['run_path']}"
        for r2 in results["step2_crowding"]:
            assert r2["init_ckpt_path"].endswith("last.pt"), f"Expected Step 2 to init from last.pt, got {r2['init_ckpt_path']}"
            assert (Path(r2["run_path"]) / "epoch_001.pt").exists(), f"Missing periodic checkpoint in {r2['run_path']}"
            assert (Path(r2["run_path"]) / "last.pt").exists(), f"Missing last.pt in {r2['run_path']}"
            assert (Path(r2["run_path"]) / "latest.pt").exists()
            ckpt1 = torch.load(r2["init_ckpt_path"], map_location="cpu", weights_only=False)
            ckpt2 = torch.load(r2["best_ckpt"], map_location="cpu", weights_only=False)
            assert ckpt1["class_to_idx"] == ckpt2["class_to_idx"]
            for k in ckpt1["state_dict"]:
                if k.startswith("resnet.m.fc.") or k.startswith("adapter"):
                    assert torch.equal(ckpt1["state_dict"][k], ckpt2["state_dict"][k]), (
                        f"Frozen key '{k}' mutated in Step 2 run '{r2['run_name']}'!"
                    )

        # Verify evaluate_crowding_suite discovers and evaluates all 12 Step 2 checkpoints!
        orig_argv = sys.argv
        try:
            sys.argv = [
                "evaluate_crowding_suite.py",
                "--runs_dir", str(out_dir / "step2_crowding"),
                "--crowding_dir", str(eval_stim_root),
                "--out_dir", str(eval_out),
                "--model_filter", "*seed0*",
                "--ckpt_name", "last.pt",
                "--batch_size", "4",
                "--num_workers", "0",
                "--device", "cpu",
            ]
            evaluate_crowding_suite.main()
        finally:
            sys.argv = orig_argv

        eval_json = eval_out / "crowding_evaluation_results.json"
        assert eval_json.exists()
        with open(eval_json) as f:
            eval_data = json.load(f)
        assert len(eval_data) == 12, f"Expected evaluate_crowding_suite to evaluate all 12 runs, got {len(eval_data)}"

        # Verify MixedOrientationDataset exact 50%/50% ratio even with unequal lengths + set_epoch forwarding
        from datasets_tinyimagenet import MixedOrientationDataset

        class _TaggedDS(torch.utils.data.Dataset):
            def __init__(self, tag, n):
                self.tag, self.n, self.last_epoch, self.last_prog = tag, n, None, None
            def __len__(self): return self.n
            def __getitem__(self, i): return self.tag, i
            def set_epoch(self, e): self.last_epoch = e
            def set_progress(self, p): self.last_prog = p

        dv, dh = _TaggedDS("V", 5), _TaggedDS("H", 3)
        mixed_ds = MixedOrientationDataset(dv, dh)
        assert len(mixed_ds) == 10
        tags = [mixed_ds[i][0] for i in range(len(mixed_ds))]
        assert tags.count("V") == 5 and tags.count("H") == 5
        mixed_ds.set_epoch(7)
        mixed_ds.set_progress(0.4)
        assert dv.last_epoch == 7 and dh.last_epoch == 7
        assert dv.last_prog == 0.4 and dh.last_prog == 0.4

        # Also test standalone train_crowding_tinyimagenet.py with Strategy 2 (ratio 1/2) & orientation=mixed
        s1_ckpt = results["step1_isolated"][0]["last_ckpt"]
        standalone_out = tmp / "standalone_s2"
        train_crowding_tinyimagenet.main([
            "--model", "extended_vonenet",
            "--training_mode", "standard",
            "--finetune_strategy", "v1_v2_v4",
            "--v4_lr", "1e-4",
            "--early_lr_ratio", "1/2",
            "--epochs_standard", "1",
            "--save_every", "1",
            "--init_weights", s1_ckpt,
            "--root", str(crowd_root),
            "--orientation", "mixed",
            "--batch", "2",
            "--num_workers", "0",
            "--device", "cpu",
            "--no_amp",
            "--no_pretrained",
            "--run_dir", str(standalone_out),
            "--no_subfolder",
        ])
        assert (standalone_out / "summary.json").exists()
        assert (standalone_out / "epoch_001.pt").exists()
        assert (standalone_out / "best.pt").exists()
        assert (standalone_out / "last.pt").exists()
        assert (standalone_out / "latest.pt").exists()
        with open(standalone_out / "summary.json") as f:
            s_data = json.load(f)
        assert s_data["finetune_strategy"] == "v1_v2_v4"
        assert abs(s_data["early_lr_ratio"] - 0.5) < 1e-12

    print("✅ [6/6] Full end-to-end Two-Step pipeline (6 Step-1 + 12 Step-2 runs) + evaluate_crowding_suite passed!")


def test_step2_continued_isolated_control():
    """Verify RQ1 Experiment 1 Continued-Isolated Causal Control:
      - IsolatedOnlyDynamicWrapper preserves exact epoch length (step-matched), routes 100% of
        slots exclusively to 'isolated' slots (0% flankers), and forwards set_epoch/set_progress.
      - _step2_run_name(..., isolated_only=True) produces distinct 'isocontrol' run names.
      - Combining --step2_isolated_only with --exclude_isolated_in_step2 raises ValueError.
    """
    from datasets_tinyimagenet import IsolatedOnlyDynamicWrapper
    import train_two_step_crowding

    class _FakeDynamicDS:
        def __init__(self, n_targets=5):
            # 20 slots matching DynamicCrowdingDataset (5 isolated + 15 crowded)
            self.slots = (
                [("isolated", 1.0, 0)] * 5
                + [("crowded", 1.0, 64)] * 5
                + [("crowded", 1.0, 96)] * 5
                + [("crowded", 1.0, 128)] * 5
            )
            self.n_targets = n_targets
            self.last_epoch = None
            self.last_progress = None

        def __len__(self):
            return self.n_targets * len(self.slots)

        def __getitem__(self, idx):
            t_idx = idx // len(self.slots)
            s_idx = idx % len(self.slots)
            return self.slots[s_idx][0], t_idx, s_idx

        def set_epoch(self, ep):
            self.last_epoch = ep

        def set_progress(self, p):
            self.last_progress = p

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        base = _FakeDynamicDS(n_targets=5)
        wrapped = IsolatedOnlyDynamicWrapper(base, manifest_dir=tmp / "manifests")
        assert len(wrapped) == len(base) == 100, f"Expected exact step-matched len 100, got {len(wrapped)}"
        seen_conds = set()
        seen_targets = []
        for i in range(len(wrapped)):
            cond, t_idx, s_idx = wrapped[i]
            seen_conds.add(cond)
            seen_targets.append(t_idx)
            assert s_idx in (0, 1, 2, 3, 4), f"Unexpected non-isolated slot {s_idx}"
        assert seen_conds == {"isolated"}, f"Expected 100% isolated, got {seen_conds}"
        assert all(seen_targets.count(t) == 20 for t in range(5)), "Each target must appear 20 times/epoch"

        wrapped.set_epoch(3)
        wrapped.set_progress(1.0)
        assert base.last_epoch == 3 and base.last_progress == 1.0
        info_path = tmp / "manifests" / "isolated_control_info.json"
        assert info_path.exists()
        info = json.loads(info_path.read_text())
        assert info["flanker_fraction"] == 0.0 and info["isolated_fraction"] == 1.0
        assert info["samples_per_epoch"] == 100

    # Verify distinct naming & mutual-exclusion guard
    rn_crowd = train_two_step_crowding._step2_run_name("extended_vonenet", "biomimetic", "v4_only", 1/3, "mixed", 0, "on", isolated_only=False)
    rn_iso = train_two_step_crowding._step2_run_name("extended_vonenet", "biomimetic", "v4_only", 1/3, "mixed", 0, "on", isolated_only=True)
    assert "_std_mixed_" in rn_crowd and "_std_isocontrol_" in rn_iso and rn_crowd != rn_iso

    try:
        train_two_step_crowding.main(["--phase", "step2", "--step2_isolated_only", "--exclude_isolated_in_step2", "--device", "cpu"])
        raise AssertionError("Expected ValueError for mutually exclusive flags!")
    except ValueError:
        pass

    print("✅ [7/7] Step 2 Continued-Isolated Causal Control (IsolatedOnlyDynamicWrapper + naming + CLI guards) passed!")


if __name__ == "__main__":
    print(f"Running Two-Step Cortical Crowding test suite (torchvision_shim={USED_SHIM})...")
    test_syntax_all_scripts()
    test_naming_and_architecture_alignment()
    test_strategy1_v4_only_invariants()
    test_strategy2_v1_v2_v4_invariants()
    test_standard_mode_enforcement_in_crowding_script()
    test_end_to_end_two_step_pipeline_and_eval()
    test_step2_continued_isolated_control()
    print("\n🎉 ALL TESTS PASSED SUCCESSFULLY!")

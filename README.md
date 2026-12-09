# Computational Visual Crowding & Biomimetic Deep Neural Networks

This repository investigates the computational and neural mechanisms of visual crowding using deep neural networks and biologically inspired visual processing architectures.

The project examines how neural architecture, spatial configuration, stimulus similarity, and developmental / two-step cortical training strategies influence visual crowding and object recognition.

## Core Architectures (Shared ResNet-18 Backbone)

- **Baseline ResNet-18 (`baseline`)**: Standard feedforward convolutional neural network (CNN) used as a baseline for comparison.
- **VOneNet (`vonenet`, legacy alias `pure_vone_resnet18`)**: Biologically inspired V1 frontend (`VOneBlock`: fixed Gabor filter bank + stochastic neuronal Poisson noise) + adapter + ResNet-18 backend.
- **Extended VOneNet (`extended_vonenet`, legacy alias `biomimetic_vone_resnet18`)**: Fixed V1 Gabor frontend (`VOneBlock`) combined with hierarchical V2/V4 cortical blocks incorporating divisive normalization + adapter + ResNet-18 backend.
- **CORnet-S (`cornet_s`, alias `cornet`)**: Recurrent CORnet-S cortical frontend (`V1 -> V2 (T=2) -> V4 (T=4)`) coupled with the **exact same** `adapter` + ResNet-18 backend as Extended VOneNet for controlled architectural comparison.

### Divisive Normalization (Extended VOneNet)

$$
\mathbf{y} = \frac{\mathbf{x}}{1 + \gamma \sqrt{\operatorname{mean}(\mathbf{x}^2) + \epsilon}}
$$

## Two-Step Cortical Training Strategies

Implemented in `train_two_step_crowding.py` (and also supported directly via `--finetune_strategy` in `train_crowding_tinyimagenet.py`) for **Extended VOneNet** and **CORnet-S**:

### Step 1: Isolated Object Pretraining
Both **Extended VOneNet** and **CORnet-S** are first trained on **isolated object stimuli** under two regimes:
1. **Biomimetic (`biomimetic`)**: Developmental curriculum (`early`: grayscale + blur $\sigma=2.0$, $\gamma=0.2$; `intermediate`: blur $\sigma=1.0$, $\gamma=0.5$; `mature`: full resolution $\sigma=0$, $\gamma=0.8$).
2. **Standard (`standard`)**: Mature visual processing throughout training ($\sigma=0$, $\gamma=0.8$).

### Step 2: Crowding Fine-Tuning (Standard Mode Only)
Starting from **both** Step 1 checkpoints (`biomimetic` and `standard`, inheriting the exact Step 1 `class_to_idx` label mapping), models are fine-tuned on **crowding images** strictly in **standard (`mature`)** mode under two strategies:

1. **Strategy 1 — V4-Only Low-LR Adaptation (`v4_only`)**:
   - **Trainable**: `V4` only, using a low learning rate (`--step2_v4_lr`, default `1e-4`).
   - **Frozen**: `V1`, `V2`, `adapter`, `adapter_bn`, `ResNet-18 backbone`, and `fc` (frozen BatchNorms and frozen FC Dropout held in `eval()` mode).

2. **Strategy 2 — Differential V1/V2/V4 Adaptation (`v1_v2_v4`)**:
   - **Trainable**:
     - `V4` at `--step2_v4_lr` (default `1e-4`).
     - `V2` (and `V1` in CORnet-S) at `V4_LR * --step2_early_lr_ratio` (e.g. `1/2` or `1/3` of V4's LR; default `1/3`).
     - In **Extended VOneNet**, `V1` is a fixed Gabor filter bank and remains frozen.
   - **Frozen**: `adapter`, `adapter_bn`, `ResNet-18 backbone`, and `fc`.

## Quick Start (Colab / GPU)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Full Two-Step Pipeline (Step 1 + Step 2, Extended VOneNet & CORnet-S)
```bash
python train_two_step_crowding.py \
  --phase all \
  --models extended_vonenet cornet_s \
  --step1_modes biomimetic standard \
  --biomimetic_mode continuous_curriculum \
  --step1_ckpt_type last \
  --step2_strategies v4_only v1_v2_v4 \
  --step2_dataset_mode dynamic \
  --raw_root /content/really_final_dataset_split \
  --isolated_root /content/isolated_dataset \
  --crowding_root /content/crowding_trainval_dataset \
  --orientation mixed \
  --step1_lr 1e-3 \
  --step2_epochs 40 \
  --step2_v4_lr 1e-4 \
  --step2_early_lr_ratio 1/3 \
  --save_every 10 \
  --batch 64 \
  --seeds 0 1 \
  --out_dir /content/drive/MyDrive/runs_two_step_crowding
```

- `--orientation mixed` uses **strictly 50% Vertical + 50% Horizontal** crowding stimuli in both `static` and `dynamic` modes.
- `--step1_ckpt_type last` initializes Step 2 from Step 1's `last.pt` checkpoint (pass `best` to use `best.pt`).
- `--save_every 10` saves periodic snapshots (`epoch_010.pt`, `epoch_020.pt`, ...) alongside `best.pt`, `last.pt`, and `latest.pt`.
- To use half (`1/2`) instead of one-third (`1/3`) for V1/V2 LR in Strategy 2, simply pass `--step2_early_lr_ratio 1/2`.

### 3. Evaluate All Step 2 Models on the Psychophysical Crowding Suite
```bash
python evaluate_crowding_suite.py \
  --runs_dir /content/drive/MyDrive/runs_two_step_crowding/step2_crowding \
  --crowding_dir /content/advanced_crowding_stimuli_final \
  --out_dir /content/drive/MyDrive/runs_two_step_crowding/evaluation_summary \
  --model_filter "*seed0*"
```

### 4. Standalone Step 2 Invocation via `train_crowding_tinyimagenet.py`
```bash
# Strategy 1 (V4-only, low LR, standard mode)
python train_crowding_tinyimagenet.py \
  --model extended_vonenet \
  --training_mode standard \
  --finetune_strategy v4_only \
  --v4_lr 1e-4 \
  --epochs_standard 40 \
  --init_weights /path/to/step1/best.pt \
  --root /content/crowding_trainval_dataset \
  --orientation vertical

# Strategy 2 (V1/V2/V4 differential LR, standard mode)
python train_crowding_tinyimagenet.py \
  --model cornet_s \
  --training_mode standard \
  --finetune_strategy v1_v2_v4 \
  --v4_lr 1e-4 \
  --early_lr_ratio 1/3 \
  --epochs_standard 40 \
  --init_weights /path/to/step1/best.pt \
  --root /content/crowding_trainval_dataset \
  --orientation vertical
```

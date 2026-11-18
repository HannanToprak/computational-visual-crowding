
# Computational Visual Crowding & Biomimetic Deep Neural Networks

This repository investigates the computational and neural mechanisms of visual crowding using deep neural networks and biologically inspired visual processing architectures.

The project examines how neural architecture, spatial configuration, stimulus similarity, and developmental training strategies influence visual crowding and object recognition.

## Core Architectures

- **Baseline ResNet-18**: Standard feedforward convolutional neural network (CNN) used as a baseline for comparison.

- **Pure VOneNet**: Biologically inspired V1 frontend with a fixed Gabor filter bank and stochastic neuronal Poisson noise.

- **Biomimetic VOne-ResNet18**: V1 Gabor frontend combined with hierarchical cortical processing stages representing V2/V4, incorporating divisive normalization.

### Divisive Normalization

The divisive normalization operation is expressed as:

$$
\mathbf{y} = \frac{\mathbf{x}}{1 + \gamma \sqrt{\operatorname{mean}(\mathbf{x}^2) + \epsilon}}
$$

where:

- $\mathbf{x}$ represents the input neural activations.
- $\mathbf{y}$ represents the normalized activations.
- $\gamma$ controls the strength of normalization.
- $\epsilon$ is a small constant for numerical stability.

## Training Regimes

### 1. Standard Regime

Uses a fixed training configuration with constant spatial processing parameters throughout training.

### 2. Developmental Curriculum Regime

Simulates aspects of biological visual development through three sequential training stages.

- **Early Stage (40 epochs)**:
  - Gaussian blur: $\sigma = 2.0$
  - Lateral inhibition strength: $\gamma = 0.2$
  - Reduced spatial detail.

- **Intermediate Stage (40 epochs)**:
  - Gaussian blur: $\sigma = 1.0$
  - Lateral inhibition strength: $\gamma = 0.5$
  - Intermediate spatial detail.

- **Mature Stage (40 epochs)**:
  - Gaussian blur: $\sigma = 0$
  - Lateral inhibition strength: $\gamma = 0.8$
  - Full spatial resolution.

## Installation

Clone the repository:

```bash
git clone https://github.com/HannanToprak/computational-visual-crowding.git
cd computational-visual-crowding
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```



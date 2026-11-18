import math
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# --- lightweight augment helpers (no PIL dependency) ---

def to_grayscale(x: torch.Tensor) -> torch.Tensor:
    # x: (..., C, H, W) where C=3, supports single (C,H,W) and batch (B,C,H,W) on CPU or GPU
    if x.shape[-3] == 1:
        return x
    r = x[..., 0:1, :, :]
    g = x[..., 1:2, :, :]
    b = x[..., 2:3, :, :]
    y = 0.2989 * r + 0.5870 * g + 0.1140 * b
    return torch.cat([y, y, y], dim=-3)

def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    # separable gaussian blur on tensor (C,H,W) or batched (B,C,H,W) on CPU or GPU
    if sigma <= 0:
        return x
    radius = int(3 * sigma + 0.5)
    if radius <= 0:
        return x
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    kernel_x = kernel.view(1, 1, 1, -1)
    kernel_y = kernel.view(1, 1, -1, 1)

    squeeze_dim = False
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze_dim = True

    C = x.shape[1]
    # depthwise conv: groups=C
    weight_x = kernel_x.repeat(C, 1, 1, 1)
    weight_y = kernel_y.repeat(C, 1, 1, 1)
    x = F.conv2d(x, weight_x, padding=(0, radius), groups=C)
    x = F.conv2d(x, weight_y, padding=(radius, 0), groups=C)

    if squeeze_dim:
        x = x.squeeze(0)
    return x

def resize_patch(patch: torch.Tensor, size: int) -> torch.Tensor:
    # patch: (C,H,W) in [0,1]
    patch = patch.unsqueeze(0)
    out = F.interpolate(patch, size=(size, size), mode="bilinear", align_corners=False)
    return out.squeeze(0)

def place_patch(canvas: torch.Tensor, patch: torch.Tensor, cx: int, cy: int):
    # canvas: (C,H,W), patch: (C,s,s), (cx,cy) center in pixels
    C, H, W = canvas.shape
    _, s, _ = patch.shape
    x0 = int(cx - s // 2)
    y0 = int(cy - s // 2)
    x1 = x0 + s
    y1 = y0 + s
    # bounds
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    px0 = max(0, -x0)
    py0 = max(0, -y0)
    px1 = s - max(0, x1 - W)
    py1 = s - max(0, y1 - H)
    x0c = max(0, x0)
    y0c = max(0, y0)
    x1c = min(W, x1)
    y1c = min(H, y1)
    canvas[:, y0c:y1c, x0c:x1c] = patch[:, py0:py1, px0:px1]

def make_crowding_canvas(
    target: torch.Tensor,
    canvas_size: int,
    target_size: int,
    ecc: int,
    spacing: int | None,
    flankers: list[torch.Tensor] | None,
    flanker_layout: str = "4cardinal",
) -> torch.Tensor:
    """Builds a canvas with one target patch and optional flankers.
    - ecc: target eccentricity in pixels along +x axis from center (0 means foveal)
    - spacing: center-to-center spacing in pixels between target and each flanker
    - flankers: list of patches or None
    """
    device = target.device
    C = target.shape[0]
    H = W = canvas_size
    canvas = torch.zeros((C, H, W), device=device, dtype=target.dtype)

    # center fixation center
    cx0 = W // 2
    cy0 = H // 2

    # target center at +ecc on x-axis
    tcx, tcy = cx0 + int(ecc), cy0

    tgt = resize_patch(target, target_size)
    place_patch(canvas, tgt, tcx, tcy)

    if spacing is None or flankers is None or len(flankers) == 0:
        return canvas

    # Define flanker centers
    centers = []
    if flanker_layout == "2horiz":
        centers = [(tcx - spacing, tcy), (tcx + spacing, tcy)]
    elif flanker_layout == "2vert":
        centers = [(tcx, tcy - spacing), (tcx, tcy + spacing)]
    else:  # 4 cardinal
        centers = [(tcx - spacing, tcy), (tcx + spacing, tcy), (tcx, tcy - spacing), (tcx, tcy + spacing)]

    for i, (fcx, fcy) in enumerate(centers):
        f = resize_patch(flankers[i % len(flankers)], target_size)
        place_patch(canvas, f, fcx, fcy)

    return canvas

class CurriculumTransform:
    """Applies stage-dependent input statistics (grayscale + blur schedule).
    Supports progressive smoothing if progress (0.0 to 1.0) is provided.
    """
    def __init__(self, stage: str, progress: float = 0.0):
        self.stage = stage
        self.progress = progress # 0.0 to 1.0 (relative to total training or stage)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x in [0,1], (C,H,W) on CPU
        
        if self.stage == "developing":
            # Stage 1 (Fixed): Halfway between early and intermediate
            sigma = 1.5 
            gray_weight = 0.5
            
            x_gray = to_grayscale(x)
            x = gray_weight * x_gray + (1.0 - gray_weight) * x
            x = gaussian_blur(x, sigma=sigma)
            
        elif self.stage == "early":
            x = to_grayscale(x)
            x = gaussian_blur(x, sigma=2.0)
        elif self.stage == "intermediate":
            x = gaussian_blur(x, sigma=1.0)
        elif self.stage == "continuous":
            # Continuous Biomimetic Development Schedule (Infant visual acuity & CSF trajectory):
            # 1. Cosine Acuity Annealing: sigma decays smoothly from 2.0 down to 0.0
            #    sigma(p) = 1.0 * (1.0 + cos(pi * p)) -> 2.0 at p=0, 1.0 at p=0.5, 0.0 at p=1.0
            # 2. Achromatic-to-Trichromatic Maturation: gray_weight decays from 1.0 down to 0.0
            #    gray_weight(p) = max(0.0, 1.0 - 2.0 * p) -> 1.0 at p=0, 0.0 at p>=0.5
            p = min(max(float(self.progress), 0.0), 1.0)
            sigma = 1.0 * (1.0 + math.cos(math.pi * p))
            gray_weight = max(0.0, 1.0 - 2.0 * p)

            if gray_weight > 0.0:
                x_gray = to_grayscale(x)
                x = gray_weight * x_gray + (1.0 - gray_weight) * x
            if sigma > 0.05:
                x = gaussian_blur(x, sigma=sigma)
        else: # mature
            pass
            
        return x.clamp(0.0, 1.0)


class BatchCurriculumTransform(torch.nn.Module):
    """GPU-accelerated batched transform for Curriculum stages and ImageNet normalization.
    Takes a batch (B, 3, H, W) on GPU in range [0, 1] and applies:
    1. Grayscale / Gaussian blur according to stage and progress
    2. Clamps to [0, 1]
    3. ImageNet normalization: (x - mean) / std
    """
    def __init__(self, stage: str, progress: float = 0.0, device=None):
        super().__init__()
        self.stage = stage
        self.curriculum = CurriculumTransform(stage=stage, progress=progress)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        if device is not None:
            mean = mean.to(device)
            std = std.to(device)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def set_progress(self, progress: float):
        self.curriculum.progress = float(progress)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stage != "mature":
            x = self.curriculum(x)
        return (x - self.mean) / self.std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

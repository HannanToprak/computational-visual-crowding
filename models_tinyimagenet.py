import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.stats as stats
import random
from torchvision.models import resnet18

# Official Sources:
# - VOneNet: https://github.com/dicarlolab/vonenet
#   Dapello, J., et al. (2020). Simulating a Primary Visual Cortex at the Front of CNNs Improves Robustness. NeurIPS.
# - CORnet-S / CORnet-Z: https://github.com/dicarlolab/CORnet
#   Kubilius, J., et al. (2018). CORnet: Modeling the Neural Mechanisms of Core Object Recognition. bioRxiv.
#   Kubilius, J., et al. (2019). Brain-Like Object Recognition with High-Performing Shallow Recurrent ANNs. NeurIPS.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 1. MODEL NAMING & ALIASES ---

MODEL_ALIASES = {
    # Extended VOneNet (formerly biomimetic_vone_resnet18)
    "extended_vonenet": "extended_vonenet",
    "extended_vonenet_resnet18": "extended_vonenet",
    "biomimetic_vone_resnet18": "extended_vonenet",
    "biomimetic_vone": "extended_vonenet",
    # VOneNet (formerly pure_vone_resnet18)
    "vonenet": "vonenet",
    "vonenet_resnet18": "vonenet",
    "pure_vone_resnet18": "vonenet",
    "pure_vone": "vonenet",
    # CORnet-S with shared ResNet-18 backend
    "cornet_s": "cornet_s",
    "cornet": "cornet_s",
    "cornet_s_resnet18": "cornet_s",
    # Original standalone CORnet-S (Kubilius et al., 2019: V1->V2->V4->IT->decoder, ImageNet-1K pretrained)
    "cornet_s_orig": "cornet_s_orig",
    "cornet_s_original": "cornet_s_orig",
    "cornet_s_pretrained": "cornet_s_orig",
    "cornet_s_full": "cornet_s_orig",
    "cornets_orig": "cornet_s_orig",
    # CORnet-Z with shared ResNet-18 backend
    "cornet_z": "cornet_z",
    "cornetz": "cornet_z",
    "cornet_z_resnet18": "cornet_z",
    # Original standalone CORnet-Z (Kubilius et al., 2018: V1->V2->V4->IT->decoder, ImageNet-1K pretrained, no BN)
    "cornet_z_orig": "cornet_z_orig",
    "cornet_z_original": "cornet_z_orig",
    "cornet_z_pretrained": "cornet_z_orig",
    "cornet_z_full": "cornet_z_orig",
    "cornetz_orig": "cornet_z_orig",
    # CORnet-Z + DivisiveNorm (single-variable ablation: learnable V1 + DivisiveNorm V2/V4)
    "cornet_z_dn": "cornet_z_dn",
    "cornetz_dn": "cornet_z_dn",
    "cornet_z_divisive": "cornet_z_dn",
    "cornet_z_divisivenorm": "cornet_z_dn",
    # Baseline ResNet-18
    "baseline": "baseline",
    "baseline_resnet18": "baseline",
    "resnet18": "baseline",
}

CANONICAL_MODELS = ["extended_vonenet", "vonenet", "cornet_s", "cornet_s_orig", "cornet_z", "cornet_z_orig", "cornet_z_dn", "baseline"]
ALL_MODEL_CHOICES = list(MODEL_ALIASES.keys())


def normalize_model_name(name: str) -> str:
    """Normalize canonical and legacy model names to canonical identifiers."""
    key = str(name).strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    # Substring fallback for run folder names (check most specific first!)
    if "cornet_z_dn" in key or "cornetz_dn" in key or "cornet_z_divisive" in key:
        return "cornet_z_dn"
    if "cornet_z_orig" in key or "cornet_z_original" in key or "cornet_z_pretrained" in key or "cornetz_orig" in key:
        return "cornet_z_orig"
    if "cornet_z" in key or "cornetz" in key:
        return "cornet_z"
    if "cornet_s_orig" in key or "cornet_s_original" in key or "cornet_s_pretrained" in key or "cornets_orig" in key:
        return "cornet_s_orig"
    if "cornet" in key:
        return "cornet_s"
    if "extended_vonenet" in key or "biomimetic" in key:
        return "extended_vonenet"
    if "pure_vone" in key or "vonenet" in key:
        return "vonenet"
    if "baseline" in key or "resnet18" in key:
        return "baseline"
    raise ValueError(f"Unknown model name: '{name}'. Supported: {CANONICAL_MODELS} (and legacy aliases).")


def parse_ratio(val) -> float:
    """Parse ratio from float or fraction string (e.g. '1/3', '1/2', '0.5')."""
    if isinstance(val, (int, float)):
        ratio = float(val)
    else:
        s = str(val).strip()
        if "/" in s:
            num, den = s.split("/", 1)
            ratio = float(num.strip()) / float(den.strip())
        else:
            ratio = float(s)
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"LR ratio must be in (0, 1], got {val} ({ratio})")
    return ratio


# --- 2. VOneNet GABOR SAMPLING (OFFICIAL DISTRIBUTIONS) ---

def sample_dist(dist, bins, n, rng, scale=None):
    dist = np.array(dist); bins = np.array(bins); cdf = np.hstack(([0], dist.cumsum()))
    r = rng.rand(n)
    if scale == "log2": bins = np.log2(bins)
    if scale == "log10": bins = np.log10(bins)
    vals = np.interp(r, cdf, bins)
    if scale == "log2": vals = 2 ** vals
    if scale == "log10": vals = 10 ** vals
    return vals


def generate_gabor_param(features, seed=42):
    """Samples Gabor parameters from official VOneNet distributions (De Valois et al. 1982)"""
    rng = np.random.RandomState(seed)

    phase_bins = np.array([0, 360]); phase_dist = np.array([1])
    ori_bins = np.array([-22.5, 22.5, 67.5, 112.5, 157.5])
    ori_dist = np.array([66, 49, 77, 54]); ori_dist = ori_dist / ori_dist.sum()
    cov_mat = np.array([[1, 0], [0, 1]])
    nx_bins = np.logspace(-1, 0.2, 6, base=10); ny_bins = np.logspace(-1, 0.2, 6, base=10)
    n_joint_dist = np.array([[2.,0.,1.,0.,0.],[8.,9.,4.,1.,0.],[1.,2.,19.,17.,3.],[0.,0.,1.,7.,4.],[0.,0.,0.,0.,0.]])
    n_joint_dist = n_joint_dist / n_joint_dist.sum()
    nx_dist = n_joint_dist.sum(axis=1); nx_dist = nx_dist / nx_dist.sum()
    row_sums = n_joint_dist.sum(axis=1, keepdims=True); row_sums[row_sums == 0] = 1
    ny_dist_marg = n_joint_dist / row_sums
    sf_bins = np.array([0.5,0.7,1.0,1.4,2.0,2.8,4.0,5.6,8])
    sf_dist = np.array([4,4,8,25,32,26,28,12]); sf_dist = sf_dist / sf_dist.sum()

    phase = sample_dist(phase_dist, phase_bins, features, rng)
    ori = sample_dist(ori_dist, ori_bins, features, rng); ori[ori < 0] += 180
    samps = rng.multivariate_normal([0,0], cov_mat, features); samps_cdf = stats.norm.cdf(samps)
    nx = 10 ** np.interp(samps_cdf[:,0], np.hstack(([0], nx_dist.cumsum())), np.log10(nx_bins))
    ny_samp = rng.rand(features); ny = np.zeros(features)
    for i, nx_samp in enumerate(nx):
        bin_id = np.argwhere(nx_bins < nx_samp)[-1]
        ny[i] = 10 ** np.interp(ny_samp[i], np.hstack(([0], ny_dist_marg[bin_id,:].cumsum())), np.log10(ny_bins))
    sf = 2 ** np.interp(samps_cdf[:,1], np.hstack(([0], sf_dist.cumsum())), np.log2(sf_bins))
    return sf, ori, phase, nx, ny


# --- 3. V1 COMPONENTS (GABOR FILTER BANK) ---

def gabor_kernel(frequency, sigma_x, sigma_y, theta=0, offset=0, ks=25):
    w = ks // 2; grid = torch.arange(-w, w + 1).float()
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    rotx = x * np.cos(theta) + y * np.sin(theta); roty = -x * np.sin(theta) + y * np.cos(theta)
    g = torch.exp(-0.5 * (rotx**2 / sigma_x**2 + roty**2 / sigma_y**2))
    g *= torch.cos(2 * np.pi * frequency * rotx + offset)
    return g


class GFB(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=2):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride = (kernel_size, kernel_size), (stride, stride)
        self.padding = (kernel_size // 2, kernel_size // 2)
        self.weight = nn.Parameter(torch.zeros((out_channels, in_channels, kernel_size, kernel_size)), requires_grad=False)

    def forward(self, x):
        return F.conv2d(x, self.weight, None, self.stride, self.padding)

    def initialize(self, sf, theta, sigx, sigy, phase, seed=42):
        g = torch.Generator(); g.manual_seed(seed)
        random_channel = torch.randint(0, self.in_channels, (self.out_channels,), generator=g)
        for i in range(self.out_channels):
            self.weight.data[i, random_channel[i]] = gabor_kernel(sf[i], sigx[i], sigy[i], theta[i], phase[i], self.kernel_size[0])


class VOneBlock(nn.Module):
    """Direct implementation of VOneBlock from Dapello et al. (2020)"""
    def __init__(self, sf, theta, sigx, sigy, phase, stride=2):
        super().__init__()
        self.simple_channels = 64
        self.complex_channels = 64
        self.simple_conv_q0 = GFB(3, 128, 25, stride)
        self.simple_conv_q1 = GFB(3, 128, 25, stride)
        self.simple_conv_q0.initialize(sf, theta, sigx, sigy, phase)
        self.simple_conv_q1.initialize(sf, theta, sigx, sigy, phase + np.pi/2)
        self.noise_mode, self.noise_scale, self.noise_level = "neuronal", 0.35, 0.07

    def forward(self, x):
        s_q0, s_q1 = self.simple_conv_q0(x), self.simple_conv_q1(x)
        c = torch.sqrt(s_q0[:, self.simple_channels:]**2 + s_q1[:, self.simple_channels:]**2) / math.sqrt(2)
        s = F.relu(s_q0[:, :self.simple_channels])
        x = torch.cat((s, c), 1) * 25.0
        if self.training and self.noise_mode == 'neuronal':
            x *= self.noise_scale; x += self.noise_level
            x += torch.randn_like(x) * torch.sqrt(F.relu(x) + 1e-5)
            x = F.relu(x - self.noise_level) / self.noise_scale
        return x


# --- 4. CORTICAL HIERARCHY (V2/V4 & CORnet-S BLOCKS) ---

class DivisiveNorm(nn.Module):
    def __init__(self, gamma=0.2):
        super().__init__()
        self.register_buffer('gamma', torch.tensor(gamma, dtype=torch.float32))

    def set_gamma(self, gamma: float):
        self.gamma.fill_(gamma)

    def forward(self, x):
        denom = torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + 1e-5)
        return x / (1 + self.gamma * denom)


class V2V4Block(nn.Module):
    def __init__(self, in_ch, out_ch, pool_k=1, gamma=0.2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm = DivisiveNorm(gamma=gamma)
        self.pool = nn.Identity() if pool_k <= 1 else nn.MaxPool2d(pool_k)

    def set_pool_k(self, k: int):
        self.pool = nn.Identity() if k <= 1 else nn.MaxPool2d(k)

    def set_gamma(self, gamma: float):
        self.norm.set_gamma(gamma)

    def forward(self, x):
        return self.pool(self.norm(F.relu(self.conv(x))))


class CORnetV1OriginalBlock(nn.Module):
    """Official CORnet-S V1 block (Kubilius et al., 2019; dicarlolab/CORnet):
    7x7 conv (s=2) -> BN -> ReLU -> MaxPool2d(3, s=2, p=1) -> 3x3 conv (s=1) -> BN -> ReLU.
    Outputs H/4 x W/4 with 64 channels (80x80 for 320x320 input).
    """
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.nonlin1 = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.nonlin2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.nonlin1(self.norm1(self.conv1(x)))
        x = self.pool(x)
        x = self.nonlin2(self.norm2(self.conv2(x)))
        return x


class CORnetV1Block(nn.Module):
    """Learnable CORnet-S V1 block (Kubilius et al., 2019), outputting H/2 x W/2 with 64 channels."""
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.nonlin1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.nonlin2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.nonlin1(self.norm1(self.conv1(x)))
        x = self.nonlin2(self.norm2(self.conv2(x)))
        return x


class CORblock_S(nn.Module):
    """Recurrent CORnet-S cortical block (Kubilius et al., 2019) with shared weights across time steps
    and timestep-specific BatchNorms."""
    scale = 4

    def __init__(self, in_channels, out_channels, times=1, stride=2, scale=4):
        super().__init__()
        self.times = times
        self.stride = stride
        self.scale = scale

        self.conv_input = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.skip = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        self.norm_skip = nn.BatchNorm2d(out_channels)

        mid_channels = out_channels * scale
        self.conv1 = nn.Conv2d(out_channels, mid_channels, kernel_size=1, bias=False)
        self.nonlin1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.nonlin2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.nonlin3 = nn.ReLU(inplace=True)

        for t in range(self.times):
            setattr(self, f"norm1_{t}", nn.BatchNorm2d(mid_channels))
            setattr(self, f"norm2_{t}", nn.BatchNorm2d(mid_channels))
            setattr(self, f"norm3_{t}", nn.BatchNorm2d(out_channels))

    def forward(self, inp):
        x = self.conv_input(inp)
        for t in range(self.times):
            if t == 0:
                skip = self.norm_skip(self.skip(x))
                cur_stride = self.stride
            else:
                skip = x
                cur_stride = 1

            x = self.conv1(x)
            x = getattr(self, f"norm1_{t}")(x)
            x = self.nonlin1(x)

            x = F.conv2d(
                x, self.conv2.weight, self.conv2.bias,
                stride=(cur_stride, cur_stride),
                padding=self.conv2.padding,
                dilation=self.conv2.dilation,
                groups=self.conv2.groups,
            )
            x = getattr(self, f"norm2_{t}")(x)
            x = self.nonlin2(x)

            x = self.conv3(x)
            x = getattr(self, f"norm3_{t}")(x)

            x = x + skip
            x = self.nonlin3(x)
        return x


class CORblock_ZOriginal(nn.Module):
    """Official feedforward CORnet-Z block (Kubilius et al., 2018; dicarlolab/CORnet):
    Conv2d(bias=True) -> ReLU -> MaxPool2d(3, stride=2, padding=1). No BatchNorm.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=True,
        )
        self.nonlin = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.conv(x)
        x = self.nonlin(x)
        x = self.pool(x)
        return x


class CORblock_Z(nn.Module):
    """Feedforward CORnet-Z cortical block (Kubilius et al., 2018), adapted with BatchNorm2d
    for stable AMP/AdamW training alongside Extended VOneNet's DivisiveNorm."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, pool_k=1, use_bn=True):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=not use_bn,
        )
        self.norm = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.nonlin = nn.ReLU(inplace=True)
        self.pool = nn.Identity() if pool_k <= 1 else nn.MaxPool2d(kernel_size=pool_k)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.nonlin(x)
        x = self.pool(x)
        return x


def _init_cortical_weights(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


# --- 5. FULL ARCHITECTURES ---

class BaselineResNet18(nn.Module):
    def __init__(self, num_classes=50, dropout=0.0, skip_head=False, pretrained=True, freeze_early=True):
        super().__init__()
        from torchvision.models import ResNet18_Weights
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = resnet18(weights=weights)
        # Use Global Average Pooling to reduce spatial dimensions to 1x1,
        # then a compact FC layer: 512 -> num_classes.
        # This works for ANY input resolution (320x320, 224x224, etc.)
        m.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        m.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(512, num_classes))
        self.m = m
        self.skip_head = skip_head

        # Fair Comparison Setting (FC-only):
        # Freeze the entire pretrained backbone — only the FC classifier
        # head is fine-tuned. This prevents overfitting on the small dataset
        # and establishes a strict, non-memorizing baseline for the experiment.
        if pretrained and freeze_early and not skip_head:
            for name, param in m.named_parameters():
                if not name.startswith("fc"):
                    param.requires_grad = False

    def forward(self, x):
        if not self.skip_head:
            x = self.m.conv1(x)
            x = self.m.bn1(x)
            x = self.m.relu(x)
            x = self.m.maxpool(x)

            x = self.m.layer1(x)
            x = self.m.layer2(x)
            x = self.m.layer3(x)
            x = self.m.layer4(x)

            x = self.m.avgpool(x)      # Global Average Pooling: (B,512,H,W) -> (B,512,1,1)
            x = torch.flatten(x, 1)    # (B,512)
            return self.m.fc(x)
        else:
            x = self.m.layer1(x); x = self.m.layer2(x)
            x = self.m.layer3(x); x = self.m.layer4(x)
            x = self.m.avgpool(x)
            x = torch.flatten(x, 1)
            return self.m.fc(x)


class ExtendedVOneResNet18(nn.Module):
    """Extended VOneNet (formerly Biomimetic VOne-ResNet18):
    Fixed Gabor VOneBlock (V1) + V2/V4 cortical hierarchy with divisive normalization + ResNet-18 backend.
    """
    def __init__(self, num_classes=50, dropout=0.0, pretrained=True, v1_noise=True):
        super().__init__()
        sf, theta, phase, nx, ny = generate_gabor_param(128)
        self.v1 = VOneBlock(sf, np.deg2rad(theta), nx, ny, np.deg2rad(phase), stride=2)
        if not v1_noise:
            self.v1.noise_mode = None
        self.v2 = V2V4Block(128, 128, pool_k=2)  # Fixed spatial reduction H/2 -> H/4
        self.v4 = V2V4Block(128, 256, pool_k=1)  # H/4, 256 channels
        self.adapter = nn.Conv2d(256, 64, kernel_size=1)
        self.adapter_bn = nn.BatchNorm2d(64)     # Bridge: normalize features to match pretrained ResNet
        self.resnet = BaselineResNet18(num_classes=num_classes, dropout=dropout, skip_head=True, pretrained=pretrained)

    def set_developmental_stage(self, stage: str, progress: float = 0.0):
        """Fixed spatial resolution across all stages to ensure fair comparison."""
        self.v2.set_pool_k(2)
        self.v4.set_pool_k(1)
        if stage == "developing":
            self.v2.set_gamma(0.35); self.v4.set_gamma(0.35)
        elif stage == "early":
            self.v2.set_gamma(0.2); self.v4.set_gamma(0.2)
        elif stage == "intermediate":
            self.v2.set_gamma(0.5); self.v4.set_gamma(0.5)
        elif stage == "continuous":
            # Smooth GABAergic cortical inhibition maturation: gamma = 0.2 -> 0.8
            p = min(max(float(progress), 0.0), 1.0)
            gamma = 0.2 + 0.6 * p
            self.v2.set_gamma(gamma); self.v4.set_gamma(gamma)
        else:  # mature / adult
            self.v2.set_gamma(0.8); self.v4.set_gamma(0.8)

    def set_gamma(self, gamma: float):
        self.v2.set_gamma(gamma)
        self.v4.set_gamma(gamma)

    def forward(self, x):
        x = self.v1(x)
        x = self.v2(x)
        x = self.v4(x)
        x = F.relu(self.adapter_bn(self.adapter(x)))
        return self.resnet(x)


class VOneNetResNet18(nn.Module):
    """VOneNet (formerly Pure VOneNet) from Dapello et al. (2020):
    1. V1 front-end (VOneBlock: fixed Gabor filter bank + neuronal noise) - 128 channels.
    2. MaxPool2d(3, stride=2, padding=1) to match standard ResNet stem spatial reduction (stride 4 total).
    3. 1x1 Conv Adapter bridge to map 128 channels to 64 channels.
    4. Standard ResNet-18 backbone with conv1 stem bypassed (skip_head=True).
    """
    def __init__(self, num_classes=50, dropout=0.0, pretrained=True, v1_noise=True):
        super().__init__()
        sf, theta, phase, nx, ny = generate_gabor_param(128)
        self.v1 = VOneBlock(sf, np.deg2rad(theta), nx, ny, np.deg2rad(phase), stride=2)
        if not v1_noise:
            self.v1.noise_mode = None
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.adapter = nn.Conv2d(128, 64, kernel_size=1)
        self.adapter_bn = nn.BatchNorm2d(64)
        self.resnet = BaselineResNet18(num_classes=num_classes, dropout=dropout, skip_head=True, pretrained=pretrained)

    def forward(self, x):
        x = self.v1(x)
        x = self.pool(x)
        x = F.relu(self.adapter_bn(self.adapter(x)))
        return self.resnet(x)


CORNET_S_IMAGENET_URL = "https://s3.amazonaws.com/cornet-models/cornet_s-1d3f7974.pth"


class CORnetSOriginal(nn.Module):
    """Official standalone CORnet-S (Kubilius et al., 2019; dicarlolab/CORnet) WITHOUT ResNet-18 backend.
    Native primate ventral-stream recurrent hierarchy with official ImageNet-1K pretrained weights:
      - V1 : CORnetV1OriginalBlock (3 -> 64, 7x7 s=2 + MaxPool s=2 + 3x3 -> H/4 x W/4 = 80x80)
      - V2 : CORblock_S (64 -> 128, times=2, stride=2, scale=4 -> H/8 x W/8 = 40x40)
      - V4 : CORblock_S (128 -> 256, times=4, stride=2, scale=4 -> H/16 x W/16 = 20x20)
      - IT : CORblock_S (256 -> 512, times=2, stride=2, scale=4 -> H/32 x W/32 = 10x10)
      - Decoder: AdaptiveAvgPool2d(1) -> Flatten -> Dropout(p) -> Linear(512, num_classes)
    """
    def __init__(self, num_classes=50, dropout=0.0, pretrained=True):
        super().__init__()
        self.v1 = CORnetV1OriginalBlock(in_channels=3, out_channels=64)
        self.v2 = CORblock_S(64, 128, times=2, stride=2, scale=4)
        self.v4 = CORblock_S(128, 256, times=4, stride=2, scale=4)
        self.it = CORblock_S(256, 512, times=2, stride=2, scale=4)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(512, num_classes))

        _init_cortical_weights(self.v1)
        _init_cortical_weights(self.v2)
        _init_cortical_weights(self.v4)
        _init_cortical_weights(self.it)

        if pretrained:
            self._load_official_imagenet_weights()

    def _load_official_imagenet_weights(self):
        """Download and strictly load official DiCarlo Lab ImageNet-1K CORnet-S weights (V1/V2/V4/IT)."""
        ckpt = torch.hub.load_state_dict_from_url(
            CORNET_S_IMAGENET_URL,
            map_location="cpu",
            check_hash=False,
        )
        raw_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        prefix_map = {
            "V1.": "v1.",
            "V2.": "v2.",
            "V4.": "v4.",
            "IT.": "it.",
        }
        mapped_sd = {}
        for k, v in raw_sd.items():
            clean_k = k[len("module."):] if k.startswith("module.") else k
            if clean_k.startswith("decoder."):
                continue  # Skip 1000-class ImageNet linear head
            matched = False
            for src_pref, dst_pref in prefix_map.items():
                if clean_k.startswith(src_pref):
                    mapped_sd[dst_pref + clean_k[len(src_pref):]] = v
                    matched = True
                    break
            if not matched:
                mapped_sd[clean_k] = v

        missing, unexpected = self.load_state_dict(mapped_sd, strict=False)
        non_fc_missing = [k for k in missing if not k.startswith("fc.")]
        if unexpected or non_fc_missing:
            raise RuntimeError(
                f"Official CORnet-S ImageNet weight load mismatch! "
                f"non_fc_missing={non_fc_missing[:10]}, unexpected={unexpected[:10]}"
            )
        print(f"✅ Loaded official DiCarlo Lab ImageNet-1K CORnet-S weights ({len(mapped_sd)} tensors into V1/V2/V4/IT).")

    def forward(self, x):
        x = self.v1(x)
        x = self.v2(x)
        x = self.v4(x)
        x = self.it(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class CORnetSResNet18(nn.Module):
    """CORnet-S V1-V2-V4 cortical front-end coupled with the SAME ResNet-18 backend as Extended VOneNet.
    Spatial/channel alignment matches ExtendedVOneResNet18 identically:
      - V1: CORnetV1Block (3 -> 64, stride 2 -> H/2 x W/2)
      - V2: CORblock_S (64 -> 128, times=2, stride 2 -> H/4 x W/4)
      - V4: CORblock_S (128 -> 256, times=4, stride 1 -> H/4 x W/4)
      - Adapter: 1x1 Conv (256 -> 64) + BatchNorm2d(64) + ReLU
      - Backend: BaselineResNet18(skip_head=True) (identical pretrained ResNet-18 layers 1-4 + GAP + FC)
    """
    def __init__(self, num_classes=50, dropout=0.0, pretrained=True, v2_times=2, v4_times=4, scale=4):
        super().__init__()
        self.v1 = CORnetV1Block(in_channels=3, out_channels=64)
        self.v2 = CORblock_S(64, 128, times=v2_times, stride=2, scale=scale)
        self.v4 = CORblock_S(128, 256, times=v4_times, stride=1, scale=scale)
        self.adapter = nn.Conv2d(256, 64, kernel_size=1)
        self.adapter_bn = nn.BatchNorm2d(64)

        _init_cortical_weights(self.v1)
        _init_cortical_weights(self.v2)
        _init_cortical_weights(self.v4)
        _init_cortical_weights(self.adapter)
        _init_cortical_weights(self.adapter_bn)

        self.resnet = BaselineResNet18(num_classes=num_classes, dropout=dropout, skip_head=True, pretrained=pretrained)

    def forward(self, x):
        x = self.v1(x)
        x = self.v2(x)
        x = self.v4(x)
        x = F.relu(self.adapter_bn(self.adapter(x)))
        return self.resnet(x)


CORNET_Z_IMAGENET_URL = "https://s3.amazonaws.com/cornet-models/cornet_z-5c427c9c.pth"


class CORnetZOriginal(nn.Module):
    """Official standalone CORnet-Z (Kubilius et al., 2018; dicarlolab/CORnet) WITHOUT ResNet-18 backend
    and WITHOUT BatchNorm. Official ImageNet-1K pretrained weights:
      - V1 : CORblock_ZOriginal (3 -> 64, 7x7 s=2 + MaxPool 3x3 s=2 -> H/4 x W/4 = 80x80)
      - V2 : CORblock_ZOriginal (64 -> 128, 3x3 s=1 + MaxPool 3x3 s=2 -> H/8 x W/8 = 40x40)
      - V4 : CORblock_ZOriginal (128 -> 256, 3x3 s=1 + MaxPool 3x3 s=2 -> H/16 x W/16 = 20x20)
      - IT : CORblock_ZOriginal (256 -> 512, 3x3 s=1 + MaxPool 3x3 s=2 -> H/32 x W/32 = 10x10)
      - Decoder: AdaptiveAvgPool2d(1) -> Flatten -> Dropout(p) -> Linear(512, num_classes)
    """
    def __init__(self, num_classes=50, dropout=0.0, pretrained=True):
        super().__init__()
        self.v1 = CORblock_ZOriginal(3, 64, kernel_size=7, stride=2)
        self.v2 = CORblock_ZOriginal(64, 128, kernel_size=3, stride=1)
        self.v4 = CORblock_ZOriginal(128, 256, kernel_size=3, stride=1)
        self.it = CORblock_ZOriginal(256, 512, kernel_size=3, stride=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(512, num_classes))

        _init_cortical_weights(self.v1)
        _init_cortical_weights(self.v2)
        _init_cortical_weights(self.v4)
        _init_cortical_weights(self.it)

        if pretrained:
            self._load_official_imagenet_weights()

    def _load_official_imagenet_weights(self):
        """Download and strictly load official DiCarlo Lab ImageNet-1K CORnet-Z weights (V1/V2/V4/IT)."""
        ckpt = torch.hub.load_state_dict_from_url(
            CORNET_Z_IMAGENET_URL,
            map_location="cpu",
            check_hash=False,
        )
        raw_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        prefix_map = {
            "V1.": "v1.",
            "V2.": "v2.",
            "V4.": "v4.",
            "IT.": "it.",
        }
        mapped_sd = {}
        for k, v in raw_sd.items():
            clean_k = k[len("module."):] if k.startswith("module.") else k
            if clean_k.startswith("decoder."):
                continue  # Skip 1000-class ImageNet linear head
            matched = False
            for src_pref, dst_pref in prefix_map.items():
                if clean_k.startswith(src_pref):
                    mapped_sd[dst_pref + clean_k[len(src_pref):]] = v
                    matched = True
                    break
            if not matched:
                mapped_sd[clean_k] = v

        missing, unexpected = self.load_state_dict(mapped_sd, strict=False)
        non_fc_missing = [k for k in missing if not k.startswith("fc.")]
        if unexpected or non_fc_missing:
            raise RuntimeError(
                f"Official CORnet-Z ImageNet weight load mismatch! "
                f"non_fc_missing={non_fc_missing[:10]}, unexpected={unexpected[:10]}"
            )
        print(f"✅ Loaded official DiCarlo Lab ImageNet-1K CORnet-Z weights ({len(mapped_sd)} tensors into V1/V2/V4/IT).")

    def forward(self, x):
        x = self.v1(x)
        x = self.v2(x)
        x = self.v4(x)
        x = self.it(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class CORnetZResNet18(nn.Module):
    """CORnet-Z V1-V2-V4 feedforward cortical front-end coupled with the SAME pretrained ResNet-18
    backend as Extended VOneNet.
    Spatial & channel alignment matches ExtendedVOneResNet18 identically:
      - V1: CORblock_Z (3 -> 64, 7x7 conv, stride 2, pool_k=1 -> H/2 x W/2)
      - V2: CORblock_Z (64 -> 128, 3x3 conv, stride 1, pool_k=2 -> H/4 x W/4)
      - V4: CORblock_Z (128 -> 256, 3x3 conv, stride 1, pool_k=1 -> H/4 x W/4)
      - Adapter: 1x1 Conv (256 -> 64) + BatchNorm2d(64) + ReLU
      - Backend: BaselineResNet18(skip_head=True) (identical pretrained ResNet-18 layers 1-4 + GAP + FC)
    """
    def __init__(self, num_classes=50, dropout=0.0, pretrained=True, use_bn=True):
        super().__init__()
        self.v1 = CORblock_Z(3, 64, kernel_size=7, stride=2, pool_k=1, use_bn=use_bn)
        self.v2 = CORblock_Z(64, 128, kernel_size=3, stride=1, pool_k=2, use_bn=use_bn)
        self.v4 = CORblock_Z(128, 256, kernel_size=3, stride=1, pool_k=1, use_bn=use_bn)
        self.adapter = nn.Conv2d(256, 64, kernel_size=1)
        self.adapter_bn = nn.BatchNorm2d(64)

        _init_cortical_weights(self.v1)
        _init_cortical_weights(self.v2)
        _init_cortical_weights(self.v4)
        _init_cortical_weights(self.adapter)
        _init_cortical_weights(self.adapter_bn)

        self.resnet = BaselineResNet18(num_classes=num_classes, dropout=dropout, skip_head=True, pretrained=pretrained)

    def forward(self, x):
        x = self.v1(x)
        x = self.v2(x)
        x = self.v4(x)
        x = F.relu(self.adapter_bn(self.adapter(x)))
        return self.resnet(x)


class CORnetZDivisiveNormResNet18(nn.Module):
    """Single-variable mechanistic ablation (B4): CORnet-Z + Divisive Normalization.
    Holds V1 IDENTICAL to CORnetZResNet18 (learnable 7x7 Conv+BN+ReLU) while replacing
    V2 and V4 BatchNorm2d with the EXACT same V2V4Block + DivisiveNorm (gamma: 0.2 -> 0.8)
    used in ExtendedVOneResNet18.
      - V1: CORblock_Z (3 -> 64, 7x7 conv, stride 2, BN+ReLU -> H/2 x W/2)
      - V2: V2V4Block (64 -> 128, 3x3 conv, ReLU + DivisiveNorm + MaxPool2d(2) -> H/4 x W/4)
      - V4: V2V4Block (128 -> 256, 3x3 conv, ReLU + DivisiveNorm -> H/4 x W/4)
      - Adapter: 1x1 Conv (256 -> 64) + BatchNorm2d(64) + ReLU
      - Backend: BaselineResNet18(skip_head=True) (identical pretrained ResNet-18 layers 1-4 + GAP + FC)
    """
    def __init__(self, num_classes=50, dropout=0.0, pretrained=True):
        super().__init__()
        self.v1 = CORblock_Z(3, 64, kernel_size=7, stride=2, pool_k=1, use_bn=True)
        self.v2 = V2V4Block(64, 128, pool_k=2, gamma=0.2)
        self.v4 = V2V4Block(128, 256, pool_k=1, gamma=0.2)
        self.adapter = nn.Conv2d(256, 64, kernel_size=1)
        self.adapter_bn = nn.BatchNorm2d(64)

        _init_cortical_weights(self.v1)
        _init_cortical_weights(self.v2)
        _init_cortical_weights(self.v4)
        _init_cortical_weights(self.adapter)
        _init_cortical_weights(self.adapter_bn)

        self.resnet = BaselineResNet18(num_classes=num_classes, dropout=dropout, skip_head=True, pretrained=pretrained)

    def set_developmental_stage(self, stage: str, progress: float = 0.0):
        """Identical GABAergic cortical inhibition maturation schedule as ExtendedVOneResNet18."""
        self.v2.set_pool_k(2)
        self.v4.set_pool_k(1)
        if stage == "developing":
            self.v2.set_gamma(0.35); self.v4.set_gamma(0.35)
        elif stage == "early":
            self.v2.set_gamma(0.2); self.v4.set_gamma(0.2)
        elif stage == "intermediate":
            self.v2.set_gamma(0.5); self.v4.set_gamma(0.5)
        elif stage == "continuous":
            p = min(max(float(progress), 0.0), 1.0)
            gamma = 0.2 + 0.6 * p
            self.v2.set_gamma(gamma); self.v4.set_gamma(gamma)
        else:  # mature / adult
            self.v2.set_gamma(0.8); self.v4.set_gamma(0.8)

    def set_gamma(self, gamma: float):
        self.v2.set_gamma(gamma)
        self.v4.set_gamma(gamma)

    def forward(self, x):
        x = self.v1(x)
        x = self.v2(x)
        x = self.v4(x)
        x = F.relu(self.adapter_bn(self.adapter(x)))
        return self.resnet(x)


# Backward-compatible class aliases
VOneResNet18 = ExtendedVOneResNet18
PureVOneResNet18 = VOneNetResNet18


# --- 6. MODEL FACTORY & TWO-STEP STRATEGY HELPERS ---

def build_model(model_name: str, num_classes: int = 50, dropout: float = 0.0,
                pretrained: bool = True, v1_noise: str = "on") -> nn.Module:
    """Instantiate a model by canonical or legacy name."""
    canon = normalize_model_name(model_name)
    noise_on = (v1_noise == "on") if isinstance(v1_noise, str) else bool(v1_noise)

    if canon == "extended_vonenet":
        return ExtendedVOneResNet18(num_classes=num_classes, dropout=dropout, pretrained=pretrained, v1_noise=noise_on)
    elif canon == "vonenet":
        return VOneNetResNet18(num_classes=num_classes, dropout=dropout, pretrained=pretrained, v1_noise=noise_on)
    elif canon == "cornet_s":
        return CORnetSResNet18(num_classes=num_classes, dropout=dropout, pretrained=pretrained)
    elif canon == "cornet_s_orig":
        return CORnetSOriginal(num_classes=num_classes, dropout=dropout, pretrained=pretrained)
    elif canon == "cornet_z":
        return CORnetZResNet18(num_classes=num_classes, dropout=dropout, pretrained=pretrained)
    elif canon == "cornet_z_orig":
        return CORnetZOriginal(num_classes=num_classes, dropout=dropout, pretrained=pretrained)
    elif canon == "cornet_z_dn":
        return CORnetZDivisiveNormResNet18(num_classes=num_classes, dropout=dropout, pretrained=pretrained)
    elif canon == "baseline":
        return BaselineResNet18(num_classes=num_classes, dropout=dropout, pretrained=pretrained)
    raise ValueError(f"Unsupported canonical model: {canon}")


def get_backend_module(model: nn.Module) -> nn.Module:
    """Return the underlying torchvision ResNet-18 module (`m`) for any architecture."""
    if hasattr(model, "resnet") and hasattr(model.resnet, "m"):
        return model.resnet.m
    if hasattr(model, "m"):
        return model.m
    raise AttributeError(f"Model {type(model).__name__} does not expose a ResNet-18 backend.")


def set_frozen_modules_eval(model: nn.Module):
    """Keep frozen BatchNorm layers and frozen FC Dropout head in eval() mode during training.
    Preserves train() mode on VOneBlock (for stochastic neuronal noise) and all trainable modules.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            if module.weight is None or not module.weight.requires_grad:
                module.eval()
    fc_mod = None
    try:
        backend = get_backend_module(model)
        if hasattr(backend, "fc"):
            fc_mod = backend.fc
    except AttributeError:
        if hasattr(model, "fc"):
            fc_mod = model.fc
    if fc_mod is not None:
        fc_params = list(fc_mod.parameters())
        if fc_params and not any(p.requires_grad for p in fc_params):
            fc_mod.eval()


def configure_training_strategy(
    model: nn.Module,
    model_name: str,
    strategy: str = "default",
    base_lr: float = 1e-3,
    weight_decay: float = 5e-4,
    unfreeze_level: str = "none",
    backbone_lr_scale: float = 0.01,
    cortical_lr_scale: float = 0.1,
    v4_lr: float = 1e-4,
    early_lr_ratio=1.0 / 3.0,
):
    """Configure `requires_grad` and build optimizer `param_groups` for:
      - 'default' / 'step1_isolated': Standard cortical + FC (+ optional backbone unfreeze) training.
      - 'v4_only' (Strategy 1, Step 2): Freeze everything except V4; train ONLY V4 at low LR `v4_lr`.
      - 'v1_v2_v4' (Strategy 2, Step 2): Freeze everything except V1, V2, V4; train V4 at `v4_lr` and
        V1, V2 at `v4_lr * early_lr_ratio` (e.g. 1/2 or 1/3 of V4 LR). For Extended VOneNet, V1 is a
        fixed Gabor filter bank (`VOneBlock`) and remains frozen (`requires_grad=False`).

    Returns:
        param_groups: list[dict] ready for torch.optim.AdamW / SGD
        layer_summary: dict with per-layer trainable/frozen parameter counts and LRs
    """
    canon = normalize_model_name(model_name)
    param_groups = []

    if strategy in ("default", "step1_isolated") and canon in ("cornet_s_orig", "cornet_z_orig"):
        # Standalone ImageNet-1K pretrained CORnet-S / CORnet-Z (V1 -> V2 -> V4 -> IT -> decoder/fc).
        # Mirrors BaselineResNet18 unfreeze_level semantics:
        #   - 'none'/'fc': only decoder fc (base_lr)
        #   - 'layer4'   : IT (base_lr * backbone_lr_scale) + fc (base_lr)
        #   - 'layer34'  : V4 + IT (base_lr * backbone_lr_scale) + fc (base_lr)
        #   - 'full'     : V1 (0.2x), V2 (0.5x), V4 (1.0x), IT (1.0x) * base_lr * backbone_lr_scale + fc (base_lr)
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        param_groups.append({
            "name": "fc",
            "params": list(model.fc.parameters()),
            "lr": base_lr,
            "weight_decay": weight_decay,
        })
        if unfreeze_level in ("layer4", "layer34", "full"):
            for p in model.it.parameters():
                p.requires_grad = True
            param_groups.append({
                "name": "it",
                "params": list(model.it.parameters()),
                "lr": base_lr * backbone_lr_scale,
                "weight_decay": weight_decay,
            })
        if unfreeze_level in ("layer34", "full"):
            for p in model.v4.parameters():
                p.requires_grad = True
            param_groups.append({
                "name": "v4",
                "params": list(model.v4.parameters()),
                "lr": base_lr * backbone_lr_scale,
                "weight_decay": weight_decay * 0.5 if unfreeze_level == "full" else weight_decay,
            })
        if unfreeze_level == "full":
            for p in model.v2.parameters():
                p.requires_grad = True
            param_groups.append({
                "name": "v2",
                "params": list(model.v2.parameters()),
                "lr": base_lr * backbone_lr_scale * 0.5,
                "weight_decay": weight_decay * 0.2,
            })
            for p in model.v1.parameters():
                p.requires_grad = True
            param_groups.append({
                "name": "v1",
                "params": list(model.v1.parameters()),
                "lr": base_lr * backbone_lr_scale * 0.2,
                "weight_decay": weight_decay * 0.2,
            })

    elif strategy in ("default", "step1_isolated"):
        backend = get_backend_module(model)
        # Start by freezing everything in backend except fc
        for name, param in backend.named_parameters():
            param.requires_grad = name.startswith("fc")

        # Unfreeze backend layers per unfreeze_level
        if unfreeze_level in ("layer4", "layer34", "full"):
            for param in backend.layer4.parameters():
                param.requires_grad = True
        if unfreeze_level in ("layer34", "full"):
            for param in backend.layer3.parameters():
                param.requires_grad = True
        if unfreeze_level == "full":
            for param in backend.layer2.parameters():
                param.requires_grad = True
            for param in backend.layer1.parameters():
                param.requires_grad = True
            if hasattr(backend, "conv1"):
                for param in backend.conv1.parameters():
                    param.requires_grad = True
            if hasattr(backend, "bn1"):
                for param in backend.bn1.parameters():
                    param.requires_grad = True

        # FC head (always base LR)
        param_groups.append({
            "name": "fc",
            "params": list(backend.fc.parameters()),
            "lr": base_lr,
            "weight_decay": weight_decay,
        })

        # Cortical front-end + adapter
        cortical_lr = base_lr * cortical_lr_scale
        if canon == "extended_vonenet":
            # V1 Gabor filter bank remains strictly frozen
            for p in model.v1.parameters():
                p.requires_grad = False
            for mod in (model.v2, model.v4, model.adapter, model.adapter_bn):
                for p in mod.parameters():
                    p.requires_grad = True
            cortical_params = (
                list(model.v2.parameters())
                + list(model.v4.parameters())
                + list(model.adapter.parameters())
                + list(model.adapter_bn.parameters())
            )
            param_groups.append({
                "name": "cortical_v2_v4_adapter",
                "params": cortical_params,
                "lr": cortical_lr,
                "weight_decay": weight_decay,
            })
        elif canon in ("cornet_s", "cornet_z", "cornet_z_dn"):
            # V1, V2, V4, adapter, adapter_bn all trainable in Step 1 / default
            for mod in (model.v1, model.v2, model.v4, model.adapter, model.adapter_bn):
                for p in mod.parameters():
                    p.requires_grad = True
            cortical_params = (
                list(model.v1.parameters())
                + list(model.v2.parameters())
                + list(model.v4.parameters())
                + list(model.adapter.parameters())
                + list(model.adapter_bn.parameters())
            )
            param_groups.append({
                "name": "cortical_v1_v2_v4_adapter",
                "params": cortical_params,
                "lr": cortical_lr,
                "weight_decay": weight_decay,
            })
        elif canon == "vonenet":
            for p in model.v1.parameters():
                p.requires_grad = False
            for mod in (model.adapter, model.adapter_bn):
                for p in mod.parameters():
                    p.requires_grad = True
            cortical_params = list(model.adapter.parameters()) + list(model.adapter_bn.parameters())
            param_groups.append({
                "name": "adapter",
                "params": cortical_params,
                "lr": cortical_lr,
                "weight_decay": weight_decay,
            })

        # Unfrozen ResNet backbone layers (discriminative LR)
        if unfreeze_level in ("layer4", "layer34", "full"):
            param_groups.append({
                "name": "backbone_layer4",
                "params": list(backend.layer4.parameters()),
                "lr": base_lr * backbone_lr_scale,
                "weight_decay": weight_decay,
            })
        if unfreeze_level in ("layer34", "full"):
            param_groups.append({
                "name": "backbone_layer3",
                "params": list(backend.layer3.parameters()),
                "lr": base_lr * backbone_lr_scale,
                "weight_decay": weight_decay * 0.5,
            })
        if unfreeze_level == "full":
            param_groups.append({
                "name": "backbone_layer2",
                "params": list(backend.layer2.parameters()),
                "lr": base_lr * backbone_lr_scale * 0.5,
                "weight_decay": weight_decay * 0.2,
            })
            param_groups.append({
                "name": "backbone_layer1",
                "params": list(backend.layer1.parameters()),
                "lr": base_lr * backbone_lr_scale * 0.5,
                "weight_decay": weight_decay * 0.2,
            })
            if hasattr(backend, "conv1"):
                param_groups.append({
                    "name": "backbone_conv1",
                    "params": list(backend.conv1.parameters()),
                    "lr": base_lr * backbone_lr_scale * 0.2,
                    "weight_decay": weight_decay * 0.2,
                })
            if hasattr(backend, "bn1"):
                param_groups.append({
                    "name": "backbone_bn1",
                    "params": list(backend.bn1.parameters()),
                    "lr": base_lr * backbone_lr_scale * 0.2,
                    "weight_decay": weight_decay * 0.2,
                })

    elif strategy == "v4_only":
        if not hasattr(model, "v4"):
            raise ValueError(
                f"Strategy 'v4_only' requires a model with a V4 block (extended_vonenet, cornet_z, or cornet_s), "
                f"got '{canon}'."
            )
        # Freeze ALL parameters across the entire model (v1, v2, adapter, adapter_bn, resnet, fc)
        for p in model.parameters():
            p.requires_grad = False
        # Unfreeze ONLY V4
        for p in model.v4.parameters():
            p.requires_grad = True
        param_groups.append({
            "name": "v4",
            "params": list(model.v4.parameters()),
            "lr": float(v4_lr),
            "weight_decay": weight_decay,
        })

    elif strategy == "v1_v2_v4":
        if not (hasattr(model, "v1") and hasattr(model, "v2") and hasattr(model, "v4")):
            raise ValueError(
                f"Strategy 'v1_v2_v4' requires a model with V1, V2, and V4 blocks (extended_vonenet, cornet_z, or cornet_s), "
                f"got '{canon}'."
            )
        ratio = parse_ratio(early_lr_ratio)
        early_lr = float(v4_lr) * ratio

        # Freeze ALL parameters first (adapter, adapter_bn, resnet, fc stay frozen)
        for p in model.parameters():
            p.requires_grad = False

        # V4 trained at v4_lr
        for p in model.v4.parameters():
            p.requires_grad = True
        param_groups.append({
            "name": "v4",
            "params": list(model.v4.parameters()),
            "lr": float(v4_lr),
            "weight_decay": weight_decay,
        })

        # V2 trained at early_lr (= v4_lr * early_lr_ratio)
        for p in model.v2.parameters():
            p.requires_grad = True
        param_groups.append({
            "name": "v2",
            "params": list(model.v2.parameters()),
            "lr": early_lr,
            "weight_decay": weight_decay,
        })

        # V1: stays fixed Gabor in Extended VOneNet; trained at early_lr in CORnet-Z / CORnet-S
        if isinstance(model.v1, VOneBlock):
            for p in model.v1.parameters():
                p.requires_grad = False
        else:
            for p in model.v1.parameters():
                p.requires_grad = True
            param_groups.append({
                "name": "v1",
                "params": list(model.v1.parameters()),
                "lr": early_lr,
                "weight_decay": weight_decay,
            })

    else:
        raise ValueError(f"Unknown training strategy: '{strategy}'. Choose from: default, step1_isolated, v4_only, v1_v2_v4")

    layer_summary = summarize_trainable_layers(model, param_groups)
    return param_groups, layer_summary


def summarize_trainable_layers(model: nn.Module, param_groups: list) -> dict:
    """Compute per-submodule trainable vs frozen parameter counts and effective LRs."""
    param_to_lr = {}
    for g in param_groups:
        for p in g["params"]:
            param_to_lr[id(p)] = g["lr"]

    sections = {}
    candidate_blocks = [
        ("v1", getattr(model, "v1", None)),
        ("v2", getattr(model, "v2", None)),
        ("v4", getattr(model, "v4", None)),
        ("it", getattr(model, "it", None)),
        ("adapter", getattr(model, "adapter", None)),
        ("adapter_bn", getattr(model, "adapter_bn", None)),
    ]
    for name, mod in candidate_blocks:
        if mod is not None:
            params = list(mod.parameters())
            n_total = sum(p.numel() for p in params)
            n_train = sum(p.numel() for p in params if p.requires_grad)
            lrs = sorted({param_to_lr[id(p)] for p in params if id(p) in param_to_lr})
            sections[name] = {
                "trainable_params": n_train,
                "frozen_params": n_total - n_train,
                "total_params": n_total,
                "lrs": lrs,
            }

    try:
        backend = get_backend_module(model)
        fc_params = list(backend.fc.parameters())
        fc_ids = {id(p) for p in fc_params}
        backbone_params = [p for p in backend.parameters() if id(p) not in fc_ids]

        for name, params in [("resnet_backbone", backbone_params), ("resnet_fc", fc_params)]:
            n_total = sum(p.numel() for p in params)
            n_train = sum(p.numel() for p in params if p.requires_grad)
            lrs = sorted({param_to_lr[id(p)] for p in params if id(p) in param_to_lr})
            sections[name] = {
                "trainable_params": n_train,
                "frozen_params": n_total - n_train,
                "total_params": n_total,
                "lrs": lrs,
            }
    except AttributeError:
        if hasattr(model, "fc"):
            fc_params = list(model.fc.parameters())
            n_total = sum(p.numel() for p in fc_params)
            n_train = sum(p.numel() for p in fc_params if p.requires_grad)
            lrs = sorted({param_to_lr[id(p)] for p in fc_params if id(p) in param_to_lr})
            sections["fc"] = {
                "trainable_params": n_train,
                "frozen_params": n_total - n_train,
                "total_params": n_total,
                "lrs": lrs,
            }

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": total_params - trainable_params,
        "sections": sections,
        "param_groups": [
            {
                "name": g.get("name", f"group_{i}"),
                "lr": g["lr"],
                "weight_decay": g.get("weight_decay", 0.0),
                "num_params": sum(p.numel() for p in g["params"]),
            }
            for i, g in enumerate(param_groups)
        ],
    }


def print_trainable_summary(layer_summary: dict, title: str = "Layer Freezing & LR Configuration"):
    """Pretty-print per-layer trainable parameter counts and learning rates."""
    print(f"\n{'-'*72}")
    print(f"🔧 {title}")
    print(f"{'-'*72}")
    print(f"  {'Module':<18} | {'Status':<10} | {'Trainable':>11} | {'Frozen':>11} | {'LR'}")
    print(f"  {'-'*18}-+-{'-'*10}-+-{'-'*11}-+-{'-'*11}-+-{'-'*14}")
    for name, info in layer_summary["sections"].items():
        status = "TRAINABLE" if info["trainable_params"] > 0 else "FROZEN"
        lr_str = ", ".join(f"{lr:.2e}" for lr in info["lrs"]) if info["lrs"] else "-"
        print(f"  {name:<18} | {status:<10} | {info['trainable_params']:>11,} | {info['frozen_params']:>11,} | {lr_str}")
    print(f"  {'-'*18}-+-{'-'*10}-+-{'-'*11}-+-{'-'*11}-+-{'-'*14}")
    print(
        f"  {'TOTAL':<18} | {'':<10} | {layer_summary['trainable_params']:>11,} | "
        f"{layer_summary['frozen_params']:>11,} | ({layer_summary['total_params']:,} total)"
    )
    print(f"{'-'*72}\n")

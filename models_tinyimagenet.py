import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.stats as stats
import random
from torchvision.models import resnet18

# Official Source: https://github.com/dicarlolab/vonenet
# Reference: Dapello, J., et al. (2020). Simulating a Primary Visual Cortex at the Front of CNNs Improves Robustness. NeurIPS.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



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
    def forward(self, x): return F.conv2d(x, self.weight, None, self.stride, self.padding)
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

# --- 4. CORTICAL HIERARCHY (V2/V4) ---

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
    def set_pool_k(self, k: int): self.pool = nn.Identity() if k <= 1 else nn.MaxPool2d(k)
    def set_gamma(self, gamma: float): self.norm.set_gamma(gamma)
    def forward(self, x): return self.pool(self.norm(F.relu(self.conv(x))))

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

class VOneResNet18(nn.Module):
    """VOneNet front-end (V1) integrated with a V2/V4 hierarchy and ResNet backend."""
    def __init__(self, num_classes=50, dropout=0.0):
        super().__init__()
        sf, theta, phase, nx, ny = generate_gabor_param(128)
        self.v1 = VOneBlock(sf, np.deg2rad(theta), nx, ny, np.deg2rad(phase), stride=2)
        self.v2 = V2V4Block(128, 128, pool_k=2) # Fixed spatial reduction 224->112->56
        self.v4 = V2V4Block(128, 256, pool_k=1)
        self.adapter = nn.Conv2d(256, 64, kernel_size=1)
        self.adapter_bn = nn.BatchNorm2d(64)  # Bridge: normalize features to match pretrained ResNet's expected distribution
        self.resnet = BaselineResNet18(num_classes=num_classes, dropout=dropout, skip_head=True)
        
    def set_developmental_stage(self, stage: str, progress: float = 0.0):
        """Fixed spatial resolution across all stages to ensure fair comparison with Baseline."""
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
        else: # mature / adult
            self.v2.set_gamma(0.8); self.v4.set_gamma(0.8)

    def set_gamma(self, gamma: float):
        self.v2.set_gamma(gamma)
        self.v4.set_gamma(gamma)
            
    def forward(self, x):
        x = self.v1(x)
        x = self.v2(x)
        x = self.v4(x)
        x = F.relu(self.adapter_bn(self.adapter(x)))  # Normalize + activate before ResNet
        return self.resnet(x)


class PureVOneResNet18(nn.Module):
    """
    Original (Pure) VOneNet architecture from Dapello et al. (2020) NeurIPS paper.
    Consists of:
    1. V1 front-end (VOneBlock: Gabor filter bank + neuronal noise) - 128 channels.
    2. MaxPool2d(3, stride=2, padding=1) to match standard ResNet stem spatial reduction (stride 4 total).
    3. 1x1 Conv Adapter bridge to map 128 channels to 64 channels.
    4. Standard ResNet18 backbone with conv1 stem bypassed (skip_head=True).
    No V2 or V4 blocks, no divisive normalization, and no developmental stages.
    """
    def __init__(self, num_classes=50, dropout=0.0):
        super().__init__()
        sf, theta, phase, nx, ny = generate_gabor_param(128)
        self.v1 = VOneBlock(sf, np.deg2rad(theta), nx, ny, np.deg2rad(phase), stride=2)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.adapter = nn.Conv2d(128, 64, kernel_size=1)
        self.adapter_bn = nn.BatchNorm2d(64)
        self.resnet = BaselineResNet18(num_classes=num_classes, dropout=dropout, skip_head=True)

    def forward(self, x):
        x = self.v1(x)
        x = self.pool(x)
        x = F.relu(self.adapter_bn(self.adapter(x)))
        return self.resnet(x)


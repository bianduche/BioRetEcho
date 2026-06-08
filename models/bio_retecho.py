"""
BioRetEcho: Biologically-Inspired Low-Light Enhancement
with Retinal Echo and Ganglion Cell Feedback

IEEE Transactions on Computational Imaging, 2026
Authors: Jian Song, Yanxin Xu, Ziling Shao

Strict implementation following the paper's formulas.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# 1. Retinal Echo Filter (REF) — Adaptive Gain Control Prior
# ============================================================
class RetinalEchoFilter(nn.Module):
    """
    Implements the Retinal Echo Filter as described in Section III-A.

    Given normalized input I ∈ R^{H×W×3}:
      Y(I) = Gray(I)                                          (2a)
      E(I) = Norm(|Sobel_x(G_σ(I))| + |Sobel_y(G_σ(I))|)     (2b)
      wecho = σ(Conv_{3×3}([I ⊕ Y(I) ⊕ E(I)]))               (3)
      If = I ⊙ (1 + wecho) + β · E(I),   β=0.1                (4)

    G_σ: Gaussian smoothing, kernel 5×5, σ=1.0
    """

    def __init__(self, in_channels=3, beta=0.1):
        super().__init__()
        self.beta = beta

        # 3×3 Conv: 7 input channels (3 RGB + 1 gray + 3 edge) → 3 output channels
        self.conv_echo = nn.Conv2d(7, 3, kernel_size=3, padding=1)

        # Fixed Gaussian kernel 5×5, σ=1.0 (not learned)
        gauss_kernel = self._gaussian_kernel(5, 1.0)
        self.register_buffer('gauss_kernel', gauss_kernel)

        # Fixed Sobel kernels (not learned)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))

    @staticmethod
    def _gaussian_kernel(kernel_size, sigma):
        """Generate a 2D Gaussian kernel."""
        ax = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, kernel_size, kernel_size)

    def forward(self, I):
        """
        Args:
            I: Input image tensor [B, 3, H, W], normalized to [0, 1]
        Returns:
            If: Pre-filtered feature [B, 3, H, W]
            wecho: Echo weight map [B, 3, H, W]
        """
        B, C, H, W = I.shape

        # --- Eq (2a): Luminance response Y(I) ---
        # Standard grayscale: 0.299R + 0.587G + 0.114B
        gray_weights = torch.tensor([0.299, 0.587, 0.114], device=I.device).view(1, 3, 1, 1)
        Y = (I * gray_weights).sum(dim=1, keepdim=True)  # [B, 1, H, W]

        # --- Eq (2b): Edge response E(I) ---
        # Apply Gaussian smoothing per channel, then Sobel
        I_gauss = F.conv2d(
            I.reshape(B * C, 1, H, W),
            self.gauss_kernel, padding=2, groups=1
        ).reshape(B, C, H, W)

        I_gauss_flat = I_gauss.reshape(B * C, 1, H, W)
        grad_x = F.conv2d(I_gauss_flat, self.sobel_x, padding=1)
        grad_y = F.conv2d(I_gauss_flat, self.sobel_y, padding=1)
        E_raw = (grad_x.abs() + grad_y.abs()).reshape(B, C, H, W)  # [B, 3, H, W]

        # Normalize to [0, 1]
        E_flat = E_raw.reshape(B, -1)
        E_min = E_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        E_max = E_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        E = (E_raw - E_min) / (E_max - E_min + 1e-8)

        # --- Eq (3): Dynamic echo weight ---
        # [I ⊕ Y(I) ⊕ E(I)]  → 3+1+3 = 7 channels
        concat = torch.cat([I, Y, E], dim=1)  # [B, 7, H, W]
        wecho = torch.sigmoid(self.conv_echo(concat))  # [B, 3, H, W]

        # --- Eq (4): REF output ---
        If = I * (1.0 + wecho) + self.beta * E

        return If, wecho


# ============================================================
# 2. RGCs-GRU — Conv-GRU with Center–Surround & Adaptive Threshold
# ============================================================
class RGCsGRU(nn.Module):
    """
    Implements the RGCs-GRU feedback unit as described in Section III-B.

    Eq (5):  Fspatial = Conv_surround(xt) ⊙ Conv_center(xt)
    Eq (6):
      zt = σ(Wz * [xt ⊕ ht-1] + bz)
      rt = σ(Wr * [xt ⊕ ht-1] + br)
      h̃t = tanh(Wh * [Fspatial ⊕ (rt ⊙ ht-1)] + bh)
      ht = (1 - zt) ⊙ ht-1 + zt ⊙ h̃t
      θt = 0.5 + α · ∇contrast(xt),  α=0.1
      st = ReLU(ht - θt)

    All convolutions are 3×3, padding=1 to preserve spatial dims.
    """

    def __init__(self, channels=64, alpha=0.1):
        super().__init__()
        self.channels = channels
        self.alpha = alpha

        # Center–surround: center = 3×3, surround = 5×5
        self.conv_center = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv_surround = nn.Conv2d(channels, channels, kernel_size=5, padding=2)

        # GRU gates: Wz, Wr each take [xt ⊕ ht-1] = 2*channels → channels
        # Wh takes [Fspatial ⊕ (rt ⊙ ht-1)] = 2*channels → channels
        self.Wz = nn.Conv2d(2 * channels, channels, kernel_size=3, padding=1)
        self.Wr = nn.Conv2d(2 * channels, channels, kernel_size=3, padding=1)
        self.Wh = nn.Conv2d(2 * channels, channels, kernel_size=3, padding=1)

    def forward(self, xt, T=3):
        """
        Args:
            xt: Encoded features [B, C, H, W]
            T: Number of recurrence steps (default 3)
        Returns:
            spikes: Aggregated pulse-like responses [B, C, H, W]
        """
        B, C, H, W = xt.shape
        ht = torch.zeros(B, C, H, W, device=xt.device)
        spikes_list = []

        for t in range(T):
            # --- Eq (5): Center–surround spatial response ---
            Fspatial = self.conv_surround(xt) * self.conv_center(xt)  # [B, C, H, W]

            # --- Eq (6): Conv-GRU recurrence ---
            concat_xh = torch.cat([xt, ht], dim=1)  # [B, 2C, H, W]
            zt = torch.sigmoid(self.Wz(concat_xh))
            rt = torch.sigmoid(self.Wr(concat_xh))

            concat_rh = torch.cat([Fspatial, rt * ht], dim=1)  # [B, 2C, H, W]
            ht_tilde = torch.tanh(self.Wh(concat_rh))
            ht = (1 - zt) * ht + zt * ht_tilde

            # --- Adaptive threshold θt ---
            # ∇contrast(xt) approximated by local standard deviation (3×3 window)
            mu = F.avg_pool2d(xt, kernel_size=3, stride=1, padding=1)
            mu_sq = F.avg_pool2d(xt ** 2, kernel_size=3, stride=1, padding=1)
            local_std = torch.sqrt(torch.relu(mu_sq - mu ** 2) + 1e-8)
            contrast = local_std.mean(dim=1, keepdim=True)  # [B, 1, H, W]
            theta_t = 0.5 + self.alpha * contrast  # [B, 1, H, W]

            # --- Pulse-like response ---
            st = torch.relu(ht - theta_t)
            spikes_list.append(st)

        # Aggregate spikes across T steps (average)
        if len(spikes_list) > 1:
            spikes = torch.stack(spikes_list, dim=0).mean(dim=0)  # [B, C, H, W]
        else:
            spikes = spikes_list[0]

        return spikes


# ============================================================
# 3. Retinex Decomposition Sub-networks
# ============================================================
class DecomSubNet(nn.Module):
    """
    Decom(·): Estimates reflectance map R from encoded features.
    Lightweight subnetwork with Conv+ReLU.
    """

    def __init__(self, in_channels=64, out_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class IllumSubNet(nn.Module):
    """
    Illum(·): Estimates illumination map S from encoded features.
    Lightweight subnetwork.
    """

    def __init__(self, in_channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 4. Gamma Adjustment Network
# ============================================================
class GammaNet(nn.Module):
    """
    Predicts adaptive gamma from feedback features for illumination adjustment.
    """

    def __init__(self, in_channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Output in [0, 1], then scaled to e.g. [0.5, 2.5] externally
        return self.net(x)


# ============================================================
# 5. BioRetEcho — Full Framework
# ============================================================
class BioRetEcho(nn.Module):
    """
    BioRetEcho: Biologically-Inspired Low-Light Enhancement with
    Retinal Echo and Ganglion Cell Feedback.

    Architecture (Section III, Fig. 1):
      Input I_l → REF → Encoder → RGCs-GRU (T=3) → Decoder (+ skip)
      → ON/OFF branches → Retinex decomposition (R, S, γ) → Î

    Encoder:  Conv+ReLU → Conv+ReLU+MaxPool → Conv+ReLU+MaxPool
              Output: xt ∈ R^{H/4 × W/4 × 64}

    Decoder:  Upsample + Skip fusion → Conv+ReLU → Upsample + Skip fusion
              Output: enhanced features → Retinex separation
    """

    def __init__(self, T=3):
        super().__init__()
        self.T = T

        # --- REF (Section III-A) ---
        self.ref = RetinalEchoFilter(in_channels=3, beta=0.1)

        # --- Encoder (Section III, Table I) ---
        # Stage 1: H×W → H×W, channels 3→32
        self.enc_conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # Stage 2: H×W → H/2×W/2, channels 32→64
        self.enc_conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Stage 3: H/2×W/2 → H/4×W/4, channels 64→64
        self.enc_conv3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # --- RGCs-GRU (Section III-B) ---
        self.rgcs_gru = RGCsGRU(channels=64, alpha=0.1)

        # --- Decoder with skip connections ---
        # Skip from stage1 (32 ch, H×W) and stage2 (64 ch, H/2×W/2)
        # Input: rgcs output (64 ch, H/4×W/4)
        self.dec_up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # Fuse with skip2 (64 ch) → 128 → 64
        self.dec_fuse1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.dec_up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # Fuse with skip1 (32 ch) → 64 → 64
        self.dec_fuse2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # --- Retinex sub-networks (Section III-C) ---
        self.decom = DecomSubNet(in_channels=64, out_channels=3)
        self.illum = IllumSubNet(in_channels=64)

        # --- Gamma adjustment (Section III-C) ---
        self.gamma_net = GammaNet(in_channels=64)

    def forward(self, x, inference_T=None):
        """
        Args:
            x: Low-light input image [B, 3, H, W], normalized [0, 1]
            inference_T: Override T for ablation (optional)
        Returns:
            dict with keys: enhanced, echo_weight, spikes,
                           reflectance, illumination, gamma
        """
        T = inference_T if inference_T is not None else self.T

        # --- Step 1: REF adaptive pre-filtering ---
        If, echo_weight = self.ref(x)  # If [B, 3, H, W]

        # --- Step 2: Encoder ---
        skip1 = self.enc_conv1(If)        # [B, 32, H, W]
        skip2 = self.enc_conv2(skip1)      # [B, 64, H/2, W/2]
        xt    = self.enc_conv3(skip2)      # [B, 64, H/4, W/4]

        # --- Step 3: RGCs-GRU feedback ---
        spikes = self.rgcs_gru(xt, T=T)    # [B, 64, H/4, W/4]

        # --- Step 4: Decoder with skip connections ---
        d1 = self.dec_up1(spikes)          # [B, 64, H/2, W/2]
        d1 = self.dec_fuse1(torch.cat([d1, skip2], dim=1))  # [B, 64, H/2, W/2]
        d2 = self.dec_up2(d1)              # [B, 32, H, W]
        enc_f = self.dec_fuse2(torch.cat([d2, skip1], dim=1))  # [B, 64, H, W]

        # --- Step 5: ON/OFF branches & Retinex separation (Eq 7) ---
        s = spikes  # Aggregate recurrent response

        # Interpolate spikes to match enc_f spatial size if needed
        if s.shape[2:] != enc_f.shape[2:]:
            s_resized = F.interpolate(s, size=enc_f.shape[2:], mode='bilinear',
                                      align_corners=False)
        else:
            s_resized = s

        ON  = torch.relu(s_resized)         # [B, 64, H, W]
        OFF = torch.relu(-s_resized)        # [B, 64, H, W]

        epsilon = 1e-8
        ON_OFF_sum = ON + OFF + epsilon

        # R = Decom(Enc_f) ⊙ (ON + OFF)    -- Eq (7)
        decom_out = self.decom(enc_f)       # [B, 3, H, W]
        R = decom_out * (ON.mean(dim=1, keepdim=True) + OFF.mean(dim=1, keepdim=True))

        # S = Illum(Enc_f) ⊙ (1 - OFF / (ON + OFF + ε))  -- Eq (7)
        illum_out = self.illum(enc_f)       # [B, 3, H, W]
        off_ratio = OFF.mean(dim=1, keepdim=True) / ON_OFF_sum.mean(dim=1, keepdim=True)
        S = illum_out * (1.0 - off_ratio)

        # --- Step 6: Gamma adjustment ---
        gamma = self.gamma_net(spikes) * 2.0 + 0.5  # range [0.5, 2.5]

        # --- Step 7: Final reconstruction: Î = R ⊙ S^γ  -- Eq (7) ---
        S_gamma = torch.pow(S.clamp(min=1e-8), gamma.view(-1, 1, 1, 1))
        enhanced = R.clamp(min=0) * S_gamma

        return {
            'enhanced': enhanced,
            'echo_weight': echo_weight,
            'spikes': spikes,
            'reflectance': R,
            'illumination': S,
            'gamma': gamma,
        }

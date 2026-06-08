"""
Data utilities for BioRetEcho training and evaluation.

Implements:
  - LowLightDataset: Paired low/normal-light dataset loader
  - PseudoLowLightGenerator: Physics-based pseudo-low-light generation
    following Eq (8) from the paper.
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

# ============================================================
# Physics-based Pseudo-Low-Light Generation (Section III-D, Eq 8)
# ============================================================
# Ip = clip((In ⊙ A)^γd + ηs + ηr, 0, 1)
#
# where:
#   A   = smooth spatial illumination attenuation mask
#   γd  = nonlinear intensity degradation (random)
#   ηs  = signal-dependent shot noise
#   ηr  = signal-independent read noise


def generate_pseudo_low_light(image_np, gamma_d=None, seed=None):
    """
    Generate a pseudo-low-light image from a normal-light radiance map.

    Args:
        image_np: Normal-light image as numpy array [H, W, 3] in [0, 1] (float32)
        gamma_d: Nonlinear degradation factor; if None, sampled from [1.8, 3.0]
        seed: Random seed for reproducibility (optional)

    Returns:
        pseudo_low: Pseudo-low-light image [H, W, 3] in [0, 1]
    """
    if seed is not None:
        np.random.seed(seed)

    H, W, C = image_np.shape
    img = image_np.astype(np.float32)

    # --- 1. Spatially smooth illumination attenuation mask A ---
    # Generate low-resolution random mask, then upsample with Gaussian blur
    low_res_h, low_res_w = max(4, H // 32), max(4, W // 32)
    A_low = np.random.uniform(0.03, 0.3, size=(low_res_h, low_res_w)).astype(np.float32)
    A = cv2.resize(A_low, (W, H), interpolation=cv2.INTER_LINEAR)
    # Gaussian smoothing to make it spatially smooth
    A = cv2.GaussianBlur(A, (31, 31), sigmaX=10.0, sigmaY=10.0)
    A = A[:, :, np.newaxis]  # [H, W, 1]

    # --- 2. Photon attenuation ---
    attenuated = img * A  # Element-wise product

    # --- 3. Nonlinear response degradation γd ---
    if gamma_d is None:
        gamma_d = np.random.uniform(1.8, 3.0)
    degraded = np.power(np.clip(attenuated, 0, 1), gamma_d)

    # --- 4. Signal-dependent shot noise ηs ---
    # Shot noise: Poisson-like, std proportional to sqrt(signal)
    shot_std = 0.03 * np.sqrt(np.clip(degraded, 0, 1))
    eta_s = np.random.randn(H, W, C).astype(np.float32) * shot_std

    # --- 5. Signal-independent read noise ηr ---
    read_std = 0.005
    eta_r = np.random.randn(H, W, C).astype(np.float32) * read_std

    # --- 6. Composite degradation ---
    pseudo_low = degraded + eta_s + eta_r

    # Clip to [0, 1]
    pseudo_low = np.clip(pseudo_low, 0.0, 1.0)

    return pseudo_low.astype(np.float32)


# ============================================================
# Dataset Loader
# ============================================================
class LowLightDataset(Dataset):
    """
    Dataset for low-light image enhancement.

    Two modes:
      1. Paired mode: Loads paired low/normal-light images from separate
         subdirectories (low/ and normal/ under data_path).
      2. Pseudo mode: Loads normal-light images and generates pseudo-low-light
         on-the-fly using the physics-based degradation model (Eq 8).

    Expected directory structure (paired mode):
        data_path/
          low/    ← low-light images
          normal/ ← normal-light ground truth
    """

    def __init__(self, data_path, img_size=(400, 600), paired=True, augment=False):
        """
        Args:
            data_path: Root directory containing images
            img_size: Target (H, W) for resizing
            paired: If True, load from low/ and normal/ subdirs.
                    If False, load normal images and generate pseudo-low-light.
            augment: Use data augmentation (random horizontal flip)
        """
        self.data_path = data_path
        self.img_size = img_size  # (H, W)
        self.paired = paired
        self.augment = augment

        if paired:
            self.low_dir = os.path.join(data_path, 'low')
            self.normal_dir = os.path.join(data_path, 'normal')
            self.low_images = sorted(os.listdir(self.low_dir))
            self.normal_images = sorted(os.listdir(self.normal_dir))
        else:
            self.normal_dir = os.path.join(data_path, 'normal')
            self.normal_images = sorted(os.listdir(self.normal_dir))
            self.low_images = None

    def __len__(self):
        return len(self.normal_images)

    def _load_and_resize(self, path):
        """Load image, resize to img_size, convert to [0, 1] float32 tensor."""
        img = Image.open(path).convert('RGB')
        img = img.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
        img_np = np.array(img).astype(np.float32) / 255.0
        return img_np

    def __getitem__(self, idx):
        if self.paired:
            low_path = os.path.join(self.low_dir, self.low_images[idx])
            normal_path = os.path.join(self.normal_dir, self.normal_images[idx])
            low_img = self._load_and_resize(low_path)
            normal_img = self._load_and_resize(normal_path)
        else:
            # Pseudo mode: load normal image, generate degraded version
            normal_path = os.path.join(self.normal_dir, self.normal_images[idx])
            normal_img = self._load_and_resize(normal_path)
            low_img = generate_pseudo_low_light(normal_img)

        # Data augmentation: random horizontal flip
        if self.augment and np.random.random() < 0.5:
            low_img = np.fliplr(low_img).copy()
            normal_img = np.fliplr(normal_img).copy()

        # Convert to tensors: [C, H, W]
        low_tensor = torch.from_numpy(low_img).permute(2, 0, 1).float()
        normal_tensor = torch.from_numpy(normal_img).permute(2, 0, 1).float()

        return low_tensor, normal_tensor


# ============================================================
# Convenience class for standalone pseudo-low-light generation
# ============================================================
class PseudoLowLightGenerator:
    """
    Wrapper around generate_pseudo_low_light() for batch use.
    """

    def __init__(self, gamma_d_range=(1.8, 3.0)):
        self.gamma_d_min, self.gamma_d_max = gamma_d_range

    def __call__(self, normal_image_path, output_path=None):
        """
        Generate a pseudo-low-light image from a normal-light image file.

        Args:
            normal_image_path: Path to normal-light image
            output_path: If provided, save the generated image to this path

        Returns:
            pseudo_low: numpy array [H, W, 3] in [0, 1]
        """
        img = Image.open(normal_image_path).convert('RGB')
        img_np = np.array(img).astype(np.float32) / 255.0
        gamma_d = np.random.uniform(self.gamma_d_min, self.gamma_d_max)
        pseudo = generate_pseudo_low_light(img_np, gamma_d=gamma_d)

        if output_path:
            save_img = (np.clip(pseudo, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(save_img).save(output_path)

        return pseudo

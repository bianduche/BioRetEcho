# BioRetEcho: Biologically-Inspired Low-Light Enhancement with Retinal Echo and Ganglion Cell Feedback

**Authors**: Jian Song, Yanxin Xu, Ziling Shao  
**Venue**: IEEE Transactions on Computational Imaging, 2026  
**Code Repository**: [https://github.com/bianduche/BioRetEcho](https://github.com/bianduche/BioRetEcho)

## Overview

BioRetEcho is a lightweight physics-guided computational imaging framework for low-light image enhancement under non-uniform illumination. The method integrates biologically inspired adaptive regularization into an encode–feedback–decode reconstruction pipeline.

Key innovations:
- **Retinal Echo Filter (REF)** — spatially adaptive preprocessing with Gaussian smoothing + Sobel edge detection
- **RGCs-GRU** — Conv-GRU feedback unit with center–surround response and adaptive threshold
- **ON/OFF branches** — guiding Retinex-based reflectance–illumination separation
- **Physics-based pseudo-low-light generation** — simulating photon starvation and sensor noise

## Model Architecture

```
Input I_l
  → REF (adaptive gain control)
  → Encoder (Conv+ReLU+MaxPool, H/4×W/4)
  → RGCs-GRU (T=3 recurrent feedback)
  → Decoder (with skip connections)
  → ON/OFF → Retinex Decomposition (R, S)
  → Gamma adjustment → Î
```

## Requirements

```
torch>=1.10.0
torchvision>=0.11.1
numpy>=1.21.0
Pillow>=8.4.0
opencv-python>=4.5.0
tqdm>=4.62.0
```

## Installation

```bash
pip install -r requirements.txt
```

## Training

```bash
# With paired low/normal-light data
python train.py --data_path ./dataset --epochs 50 --batch_size 8

# With pseudo-low-light generation (uses normal images + physics-based degradation)
python train.py --data_path ./dataset --pseudo --epochs 50 --batch_size 8
```

Training configuration follows the paper:
- 50 epochs, batch size 8, Adam optimizer (lr=1e-4)
- Input resolution: 600×400
- Loss: MSE reconstruction only (Eq 9)

## Testing

```bash
python test.py --input_dir ./low_light_images --output_dir ./results --checkpoint ./checkpoints/bioretecho_best.pth
```

Ablation study (control recurrence steps T):
```bash
python test.py --input_dir ./low_light_images --output_dir ./results_T1 --inference_T 1
python test.py --input_dir ./low_light_images --output_dir ./results_T2 --inference_T 2
python test.py --input_dir ./low_light_images --output_dir ./results_T3 --inference_T 3
```

## Directory Structure

```
BioRetEcho/
├── README.md
├── requirements.txt
├── train.py
├── test.py
├── models/
│   ├── __init__.py
│   └── bio_retecho.py     ← REF, RGCs-GRU, BioRetEcho
└── utils/
    ├── __init__.py
    └── data_utils.py       ← Dataset, pseudo-low-light generator
```

## Dataset

The IndusEnhance (IE) dataset containing 5,000 paired industrial low-light images is available at the repository URL above. For training with other datasets (e.g., LOL, ExDark), organize data as:

```
dataset/
├── low/      ← low-light images
└── normal/   ← ground truth normal-light images
```

## Citation

```bibtex
@article{song2026bioretecho,
  title   = {Biologically-Inspired Low-Light Enhancement with Retinal Echo and Ganglion Cell Feedback},
  author  = {Jian Song and Yanxin Xu and Ziling Shao},
  journal = {IEEE Transactions on Computational Imaging},
  volume  = {XX},
  number  = {X},
  month   = {2026},
  year    = {2026},
}
```

## License

MIT License.

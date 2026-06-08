"""
BioRetEcho Testing / Inference Script

Loads a trained checkpoint and enhances low-light images from an input directory.
Supports ablation study via --inference_T to control recurrence steps.

Usage:
    python test.py --input_dir ./low_light_images --output_dir ./results
                  --checkpoint ./checkpoints/bioretecho_best.pth
"""

import os
import glob
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

from models.bio_retecho import BioRetEcho


def enhance_image(model, image_path, device, output_size=None, inference_T=None):
    """
    Enhance a single low-light image.

    Returns:
        dict with: enhanced_image (uint8), original_image (uint8),
                  echo_weight, reflectance, illumination, gamma, inference_time
    """
    image = Image.open(image_path).convert('RGB')
    original_size = image.size  # (W, H)

    transform = transforms.Compose([transforms.ToTensor()])
    input_tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        if torch.cuda.is_available():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()

            outputs = model(input_tensor, inference_T=inference_T)

            end.record()
            torch.cuda.synchronize()
            inference_time = start.elapsed_time(end)
        else:
            t0 = time.time()
            outputs = model(input_tensor, inference_T=inference_T)
            inference_time = (time.time() - t0) * 1000

    if output_size is None:
        output_size = original_size  # (W, H)

    enhanced = F.interpolate(
        outputs['enhanced'],
        size=(output_size[1], output_size[0]),
        mode='bilinear',
        align_corners=False,
    )
    enhanced_np = enhanced.squeeze(0).cpu().permute(1, 2, 0).numpy()
    enhanced_np = np.clip(enhanced_np * 255, 0, 255).astype(np.uint8)

    return {
        'enhanced_image': enhanced_np,
        'original_image': np.array(image),
        'echo_weight': outputs['echo_weight'].squeeze(0).cpu().permute(1, 2, 0).numpy(),
        'reflectance': outputs['reflectance'].squeeze(0).cpu().permute(1, 2, 0).numpy(),
        'illumination': outputs['illumination'].squeeze(0).cpu().permute(1, 2, 0).numpy(),
        'gamma': outputs['gamma'].item(),
        'inference_time': inference_time,
    }


def visualize(results, save_path):
    """Generate and save a 2×3 visualization grid."""
    plt.rcParams['font.family'] = 'Times New Roman'

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    axes[0, 0].imshow(results['original_image'])
    axes[0, 0].set_title('Low-light Input', fontsize=14)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(results['enhanced_image'])
    axes[0, 1].set_title('Enhanced Output', fontsize=14)
    axes[0, 1].axis('off')

    echo_vis = np.mean(results['echo_weight'], axis=2)
    im = axes[0, 2].imshow(echo_vis, cmap='hot')
    axes[0, 2].set_title('Echo Weight Map', fontsize=14)
    axes[0, 2].axis('off')
    plt.colorbar(im, ax=axes[0, 2])

    axes[1, 0].imshow(np.clip(results['reflectance'], 0, 1))
    axes[1, 0].set_title('Reflectance R', fontsize=14)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(np.clip(results['illumination'], 0, 1))
    axes[1, 1].set_title(f'Illumination S (gamma={results["gamma"]:.2f})', fontsize=14)
    axes[1, 1].axis('off')

    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    os.makedirs(args.output_dir, exist_ok=True)

    model = BioRetEcho(T=3).to(device)

    # Load checkpoint
    if args.checkpoint and os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f'Loaded checkpoint: {args.checkpoint}')
    else:
        print('Warning: No checkpoint loaded, using untrained model.')

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Model parameters: {total_params:,} total, {trainable_params:,} trainable')

    # Gather image paths
    image_paths = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']:
        image_paths.extend(glob.glob(os.path.join(args.input_dir, ext)))

    if not image_paths:
        print(f'No images found in {args.input_dir}')
        return

    print(f'Found {len(image_paths)} images')

    total_time = 0.0
    success = 0

    for i, img_path in enumerate(image_paths):
        basename = os.path.basename(img_path)
        print(f'[{i+1}/{len(image_paths)}] {basename}', end=' ')

        try:
            results = enhance_image(model, img_path, device,
                                    inference_T=args.inference_T)
            total_time += results['inference_time']
            success += 1

            # Save enhanced image
            tag = f'_T{args.inference_T}' if args.inference_T else ''
            out_name = f'enhanced{tag}_{basename}'
            out_path = os.path.join(args.output_dir, out_name)
            Image.fromarray(results['enhanced_image']).save(out_path)

            print(f'- {results["inference_time"]:.1f}ms')

            # Visualization
            if i < args.visualize_count:
                vis_name = f'viz{tag}_{os.path.splitext(basename)[0]}.png'
                vis_path = os.path.join(args.output_dir, vis_name)
                visualize(results, vis_path)
        except Exception as e:
            print(f'- Error: {e}')

    print(f'\nDone: {success}/{len(image_paths)} images enhanced.')
    if success > 0:
        avg_time = total_time / success
        print(f'Average inference time: {avg_time:.2f} ms')
        print(f'Approx FPS: {1000 / avg_time:.2f}')
    print(f'Results saved to: {args.output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test BioRetEcho')

    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory with low-light images')
    parser.add_argument('--output_dir', type=str, default='enhanced_results',
                        help='Output directory')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to trained checkpoint (.pth)')
    parser.add_argument('--visualize_count', type=int, default=3,
                        help='Number of images to visualize')
    parser.add_argument('--inference_T', type=int, default=None,
                        help='Override recurrence steps (T=1,2,3 for ablation)')

    args = parser.parse_args()
    test(args)

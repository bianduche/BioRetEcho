"""
BioRetEcho Training Script

Trains the BioRetEcho model using MSE reconstruction loss (Eq 9).
Training configuration follows Section V-A of the paper:
  - 50 epochs, batch_size=8, Adam lr=1e-4
  - Input resolution: 600×400
  - Loss: Lrec = ||Î - In||²₂  (MSE)

Supports both paired data and pseudo-low-light generation.
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.bio_retecho import BioRetEcho
from utils.data_utils import LowLightDataset


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ---- Initialize model ----
    model = BioRetEcho(T=3).to(device)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f'Resumed from checkpoint: {args.resume}')

    # ---- Loss: MSE only (Eq 9) ----
    criterion = nn.MSELoss()

    # ---- Optimizer ----
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )

    # ---- Dataset ----
    dataset = LowLightDataset(
        args.data_path,
        img_size=(400, 600),  # H=400, W=600 per paper
        paired=not args.pseudo,
        augment=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ---- Training loop ----
    best_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(dataloader, desc=f'Epoch {epoch}/{args.epochs}')
        for low_imgs, normal_imgs in pbar:
            low_imgs = low_imgs.to(device)
            normal_imgs = normal_imgs.to(device)

            outputs = model(low_imgs)
            enhanced = outputs['enhanced']

            # MSE reconstruction loss (Eq 9)
            loss = criterion(enhanced, normal_imgs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.6f}')

        avg_loss = total_loss / len(dataloader)
        print(f'Epoch {epoch}/{args.epochs} - Avg Loss: {avg_loss:.6f}')

        scheduler.step(avg_loss)

        # Save best checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint_path = os.path.join(args.checkpoint_dir, 'bioretecho_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
            }, checkpoint_path)
            print(f'  -> Saved best checkpoint: {checkpoint_path}')

        # Save periodic checkpoint
        if epoch % args.save_interval == 0:
            checkpoint_path = os.path.join(
                args.checkpoint_dir, f'bioretecho_epoch_{epoch}.pth'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f'  -> Saved periodic checkpoint: {checkpoint_path}')

    # Save final checkpoint
    final_path = os.path.join(args.checkpoint_dir, 'bioretecho_final.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
    }, final_path)
    print(f'Training complete. Final model saved to {final_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train BioRetEcho')

    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (paper: 50)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size (paper: 8)')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate (paper: 1e-4)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Data loading workers')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='Epoch interval for saving periodic checkpoints')
    parser.add_argument('--pseudo', action='store_true',
                        help='Use pseudo-low-light generation instead of paired data')

    args = parser.parse_args()
    train(args)

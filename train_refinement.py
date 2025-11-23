"""
Train a simple ConvLSTM temporal refinement model that takes baseline mask logits and previous
masks to produce a refined mask for the current frame.
"""

import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.dataset import DAVISDataset
from src.refinement import ConvLSTMRefiner, refinement_train_step
from tqdm import tqdm


def parse_args():
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Train the ConvLSTM temporal refinement model.")
    p.add_argument('--data', required=True, help='Path to dataset (DAVIS-like structure)')
    p.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    p.add_argument('--batch-size', type=int, default=8, help='Training batch size')
    p.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='Device for training')
    p.add_argument('--save', default='refiner.pth', help='Path to save trained model weights')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    dataset = DAVISDataset(args.data, sequence_length=4)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    # Model setup
    model = ConvLSTMRefiner(in_channels=1, hidden_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    # Training loop
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0

        for batch in tqdm(loader, desc=f'Epoch {epoch + 1}/{args.epochs}'):
            # Each batch is a dict with 'images' [B, T, C, H, W] and 'masks' [B, T, 1, H, W]
            loss = refinement_train_step(model, batch, criterion, optimizer, device)
            epoch_loss += loss

        avg_loss = epoch_loss / len(loader)
        print(f'Epoch {epoch + 1}: Loss = {avg_loss:.4f}')

        # Save model checkpoint
        torch.save(model.state_dict(), args.save)

    print(f"Training complete. Model saved to {args.save}")


if __name__ == '__main__':
    main()

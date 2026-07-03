# os for file/folder operations
import os

# numpy for array math
import numpy as np

# torch is PyTorch
import torch

# torch.nn has loss functions
import torch.nn as nn

# optim has our optimizer (AdamW)
import torch.optim as optim

# DataLoader loads batches during training
from torch.utils.data import DataLoader

# Our own files
import sys
sys.path.append(os.path.dirname(__file__))

from dataset import ISICDataset, train_transform, val_transform
# from model import UNet
from model_pretrained import get_pretrained_unet
from model_attention  import AttentionUNet
# ─────────────────────────────────────────────
# DICE LOSS
# Standard loss for segmentation tasks
# Measures overlap between prediction and mask
# ─────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, prediction, target):
        # Apply sigmoid to convert raw output to 0-1 probabilities
        prediction = torch.sigmoid(prediction)

        # Flatten both tensors to 1D for easy calculation
        prediction = prediction.view(-1)
        target     = target.view(-1)

        # Calculate intersection (where both pred and target are 1)
        intersection = (prediction * target).sum()

        # Dice formula: 2 * intersection / (sum of both)
        # smooth=1 prevents division by zero
        smooth = 1.0
        dice = (2.0 * intersection + smooth) / (
                prediction.sum() + target.sum() + smooth)

        # We return 1 - dice because we want to MINIMIZE the loss
        # (higher dice = better, so lower 1-dice = better)
        return 1.0 - dice


# ─────────────────────────────────────────────
# COMBINED LOSS
# Dice Loss + Binary Cross Entropy together
# This trains more stably than either alone
# ─────────────────────────────────────────────

class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice_loss = DiceLoss()
        # BCEWithLogitsLoss applies sigmoid internally (more stable)
        self.bce_loss  = nn.BCEWithLogitsLoss()

    def forward(self, prediction, target):
        dice = self.dice_loss(prediction, target)
        bce  = self.bce_loss(prediction, target)
        # Equal weighting of both losses
        return dice + bce


# ─────────────────────────────────────────────
# DICE SCORE (for evaluation, not training)
# Higher is better — 1.0 = perfect prediction
# ─────────────────────────────────────────────

def dice_score(prediction, target, threshold=0.5):
    # Apply sigmoid then threshold to get binary mask
    prediction = torch.sigmoid(prediction)
    prediction = (prediction > threshold).float()

    prediction = prediction.view(-1)
    target     = target.view(-1)

    intersection = (prediction * target).sum()
    smooth = 1.0
    dice = (2.0 * intersection + smooth) / (
            prediction.sum() + target.sum() + smooth)
    return dice.item()


# ─────────────────────────────────────────────
# TRAINING SETTINGS
# Change these if needed
# ─────────────────────────────────────────────
MODEL_TYPE = "attention"
# How many images to process at once
BATCH_SIZE = 8

# How many times to go through the full dataset
NUM_EPOCHS = 40

# Learning rate — how fast the model updates its weights
LEARNING_RATE = 1e-4

PATIENCE      = 7 

# Where to save the best model
SAVE_PATH = f"models/best_model_{MODEL_TYPE}.pth"

# Data folder paths
PROCESSED_DIR = "D:/ISIC_DATA/data/processed"


# ─────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────

def train():

    # ── Step 1: Use GPU if available, otherwise CPU ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    # Note: if device says 'cpu' training will be slow but will still work

    # ── Step 2: Load dataset stats ──
    stats = np.load(
        os.path.join(PROCESSED_DIR, "stats.npy"),
        allow_pickle=True
    ).item()

    # ── Step 3: Create datasets ──
    train_dataset = ISICDataset(
        img_dir   = os.path.join(PROCESSED_DIR, "train/images"),
        mask_dir  = os.path.join(PROCESSED_DIR, "train/masks"),
        transform = train_transform,
        stats     = stats
    )
    val_dataset = ISICDataset(
        img_dir   = os.path.join(PROCESSED_DIR, "val/images"),
        mask_dir  = os.path.join(PROCESSED_DIR, "val/masks"),
        transform = val_transform,
        stats     = stats
    )

    # ── Step 4: Create DataLoaders ──
    train_loader = DataLoader(
        train_dataset,
        batch_size  = BATCH_SIZE,
        shuffle     = True,
        num_workers = 0   # keep 0 on Windows
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = BATCH_SIZE,
        shuffle     = False,
        num_workers = 0
    )

    # ── Step 5: Create model and move to device ──
    # model = UNet().to(device)
    # model = get_pretrained_unet(use_pretrained=True).to(device)
    # Change "pretrained" to "attention" or "scratch" to switch
    

    if MODEL_TYPE == "pretrained":
     model = get_pretrained_unet(use_pretrained=True).to(device)
    elif MODEL_TYPE == "attention":
     model = AttentionUNet().to(device)
    elif MODEL_TYPE == "scratch":
     from model import UNet
     model = UNet().to(device) 


 

    print(f"Model ready — {sum(p.numel() for p in model.parameters()):,} parameters")

    # ── Step 6: Create loss function and optimizer ──
    criterion = CombinedLoss()

    # AdamW is a good default optimizer
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # LR scheduler — reduces learning rate when val loss stops improving
    # patience=5 means: wait 5 epochs before reducing
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    # ── Step 7: Create folder to save model ──
    os.makedirs("models", exist_ok=True)

    # ── Step 8: Training loop ──
    best_val_loss = float("inf")  # track best validation loss

    # Lists to store history for plotting later
    train_losses = []
    val_losses   = []
    val_scores   = []

    print("\nStarting training...\n")

    epochs_no_improve = 0     # ← add before "for epoch in range..."

    for epoch in range(1, NUM_EPOCHS + 1):

        # ── TRAINING PHASE ──
        model.train()  # puts model in training mode
        running_train_loss = 0.0

        for batch_idx, (images, masks) in enumerate(train_loader):

            # Move data to same device as model
            images = images.to(device)
            masks  = masks.to(device)

            # Zero the gradients before each batch
            # (gradients accumulate so we must clear them)
            optimizer.zero_grad()

            # Forward pass — get predictions
            predictions = model(images)

            # Calculate loss
            loss = criterion(predictions, masks)

            # Backward pass — calculate gradients
            loss.backward()

            # Update model weights using gradients
            optimizer.step()

            # Accumulate loss for this epoch
            running_train_loss += loss.item()

            # Print progress every 50 batches
            if (batch_idx + 1) % 50 == 0:
                print(f"  Epoch {epoch} | Batch {batch_idx+1}"
                      f"/{len(train_loader)} | Loss: {loss.item():.4f}")

        # Average train loss for this epoch
        avg_train_loss = running_train_loss / len(train_loader)

        # ── VALIDATION PHASE ──
        model.eval()   # puts model in evaluation mode (no dropout etc.)
        running_val_loss  = 0.0
        running_val_score = 0.0

        # torch.no_grad() — don't calculate gradients during validation
        # saves memory and speeds things up
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks  = masks.to(device)

                predictions = model(images)

                loss  = criterion(predictions, masks)
                score = dice_score(predictions, masks)

                running_val_loss  += loss.item()
                running_val_score += score

        avg_val_loss  = running_val_loss  / len(val_loader)
        avg_val_score = running_val_score / len(val_loader)

        # Step the scheduler with validation loss
        scheduler.step(avg_val_loss)

        # Save history
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_scores.append(avg_val_score)

        # Print epoch summary
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        print(f"  Train Loss : {avg_train_loss:.4f}")
        print(f"  Val Loss   : {avg_val_loss:.4f}")
        print(f"  Val Dice   : {avg_val_score:.4f}")

        # Save model if validation loss improved
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0                    # ← add
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  *** Best model saved ***")
        else:
            epochs_no_improve += 1                   # ← add
            print(f"  No improvement for {epochs_no_improve} epoch(s)")

        # Early stopping check                       # ← add these 4 lines
        if epochs_no_improve >= PATIENCE:
            print(f"\nEarly stopping triggered after {epoch} epochs!")
            break    

        print()  # blank line for readability

    # Save training history so we can plot it later
    np.save("models/train_history.npy", {
        "train_losses" : train_losses,
        "val_losses"   : val_losses,
        "val_scores"   : val_scores
    })

    print("Training complete!")
    print(f"Best model saved at: {SAVE_PATH}")
    print(f"Best val loss      : {best_val_loss:.4f}")


# Run the training when this file is executed
if __name__ == "__main__":
    train()
# os helps us build file paths
import os

# numpy for array operations
import numpy as np

# PIL to open images
from PIL import Image

# torch is PyTorch — the main ML library
import torch

# Dataset is the base class we inherit from
from torch.utils.data import Dataset

# albumentations is our augmentation library
import albumentations as A

# This converts numpy arrays to PyTorch tensors at the end
from albumentations.pytorch import ToTensorV2


# ─────────────────────────────────────────────
# Define transforms (augmentations)
# These are applied to images during training
# ─────────────────────────────────────────────

# Training transform — lots of augmentation to prevent overfitting
# albumentations automatically applies same transform to BOTH image and mask
train_transform = A.Compose([

    # Resize every image to 256x256
    A.Resize(256, 256),

    # 50% chance to flip image left-right
    A.HorizontalFlip(p=0.5),

    # 50% chance to flip image upside down
    A.VerticalFlip(p=0.5),

    # 50% chance to rotate image slightly (max 15 degrees)
    A.Rotate(limit=15, p=0.5),

    # 30% chance to apply elastic deformation
    # This slightly warps the image — very useful for medical images
    A.ElasticTransform(p=0.3),

    # 40% chance to slightly change brightness and contrast
    A.ColorJitter(brightness=0.2, contrast=0.2, p=0.4),

    # 20% chance to add slight random noise
    A.GaussNoise(p=0.2),

    # Convert image and mask to PyTorch tensors
    # This must always be the LAST step
    ToTensorV2(),
])

# Validation and Test transform — NO augmentation, just resize
# We never augment val/test data — we want clean evaluation
val_transform = A.Compose([
    A.Resize(256, 256),
    ToTensorV2(),
])


# ─────────────────────────────────────────────
# The Dataset class
# ─────────────────────────────────────────────

class ISICDataset(Dataset):
    # This runs once when you create the dataset object
    # img_dir   = folder path to images
    # mask_dir  = folder path to masks
    # transform = which transform to apply (train or val)
    # stats     = the mean and std we computed earlier
    def __init__(self, img_dir, mask_dir, transform=None, stats=None):

        self.img_dir   = img_dir
        self.mask_dir  = mask_dir
        self.transform = transform
        self.stats     = stats

        # Get sorted list of all image filenames
        self.images = sorted(os.listdir(img_dir))

        print(f"Dataset loaded: {len(self.images)} images from {img_dir}")

    # This tells PyTorch how many items are in the dataset
    def __len__(self):
        return len(self.images)

    # This runs every time PyTorch needs one image-mask pair
    # idx = the index number (0, 1, 2, 3 ...)
    def __getitem__(self, idx):

        # Get the image filename at this index
        img_name = self.images[idx]

        # Build the matching mask filename
        # e.g. ISIC_0024306.jpg → ISIC_0024306_segmentation.png
        mask_name = img_name.replace(".jpg", "_segmentation.png")

        # Build full paths
        img_path  = os.path.join(self.img_dir,  img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # Open image as RGB (3 channels: Red, Green, Blue)
        image = np.array(Image.open(img_path).convert("RGB"))

        # Open mask as grayscale (1 channel, values 0 or 255)
        mask = np.array(Image.open(mask_path).convert("L"))

        # Binarise mask: make it strictly 0 or 1
        # 0 = background, 1 = lesion
        mask = (mask > 127).astype(np.uint8)

        # Apply augmentation/transform if provided
        # albumentations needs image and mask together
        # so it applies identical spatial transforms to both
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]   # tensor shape: (3, 256, 256)
            mask  = augmented["mask"]    # tensor shape: (256, 256)

        # Convert image to float and scale pixels from 0-255 to 0.0-1.0
        image = image.float() / 255.0

        # Standardise using training set mean and std
        # This helps the model train faster and more stably
        if self.stats is not None:
            mean = torch.tensor(self.stats["mean"]).view(3, 1, 1)
            std  = torch.tensor(self.stats["std"]).view(3, 1, 1)
            image = (image - mean) / (std + 1e-6)

        # Add channel dimension to mask: (256,256) → (1, 256, 256)
        # The model expects this shape
        mask = mask.unsqueeze(0).float()

        return image, mask
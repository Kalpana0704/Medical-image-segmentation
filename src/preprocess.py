# We need 'os' to work with folders and file paths
import os

# We need 'shutil' to copy files from one folder to another
import shutil

# We need 'random' to shuffle our data before splitting
import random

# numpy helps us work with image arrays (numbers)
import numpy as np

# PIL (Pillow) helps us open, resize, and save images
from PIL import Image


# ─────────────────────────────────────────────
# STEP 1 — Define all folder paths in one place
# ─────────────────────────────────────────────

# Where your raw downloaded images are
RAW_IMG_DIR  = "data/raw/images"

# Where your raw downloaded masks are
RAW_MASK_DIR = "data/raw/masks"

# Where processed files will be saved
PROCESSED_DIR = "data/processed"

# The size we want every image resized to
IMG_SIZE = (256, 256)

# Split percentages — 70% train, 15% val, 15% test
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# test gets the remaining 15% automatically


# ─────────────────────────────────────────────
# STEP 2 — Create all the output folders
# ─────────────────────────────────────────────

def create_folders():
    # List of all folders we need to create
    folders = [
        "data/processed/train/images",
        "data/processed/train/masks",
        "data/processed/val/images",
        "data/processed/val/masks",
        "data/processed/test/images",
        "data/processed/test/masks",
    ]
    # Loop through each folder path and create it
    # exist_ok=True means: don't crash if folder already exists
    for folder in folders:
        os.makedirs(folder, exist_ok=True)

    print("All folders created successfully!")


# ─────────────────────────────────────────────
# STEP 3 — Split filenames into train/val/test
# ─────────────────────────────────────────────

def split_data():
    # Get list of all image filenames
    all_images = sorted(os.listdir(RAW_IMG_DIR))

    # Fix random seed so you get same split every time you run
    random.seed(42)

    # Shuffle the list randomly
    random.shuffle(all_images)

    # Calculate how many files go into each split
    total     = len(all_images)
    n_train   = int(total * TRAIN_RATIO)
    n_val     = int(total * VAL_RATIO)

    # Slice the list into 3 parts
    train_files = all_images[:n_train]
    val_files   = all_images[n_train : n_train + n_val]
    test_files  = all_images[n_train + n_val:]

    print(f"Total images : {total}")
    print(f"Train        : {len(train_files)}")
    print(f"Val          : {len(val_files)}")
    print(f"Test         : {len(test_files)}")

    # Return all three lists so we can use them next
    return train_files, val_files, test_files


# ─────────────────────────────────────────────
# STEP 4 — Preprocess one image and save it
# ─────────────────────────────────────────────

def process_and_save_image(filename, split_name):
    # Build the full path to the raw image
    src_path = os.path.join(RAW_IMG_DIR, filename)

    # Open the image using Pillow
    # convert("RGB") makes sure it has 3 colour channels (Red, Green, Blue)
    img = Image.open(src_path).convert("RGB")

    # Resize to 256x256 using BILINEAR (smooth, good for photos)
    img = img.resize(IMG_SIZE, Image.BILINEAR)

    # Build the destination path where we will save it
    dst_path = os.path.join(PROCESSED_DIR, split_name, "images", filename)

    # Save the resized image
    img.save(dst_path)


# ─────────────────────────────────────────────
# STEP 5 — Preprocess one mask and save it
# ─────────────────────────────────────────────

def process_and_save_mask(filename, split_name):
    # Convert image filename to its matching mask filename
    # e.g. ISIC_0024306.jpg → ISIC_0024306_segmentation.png
    mask_filename = filename.replace(".jpg", "_segmentation.png")

    # Build full path to the raw mask
    src_path = os.path.join(RAW_MASK_DIR, mask_filename)

    # Open mask as grayscale (L mode = single channel, values 0-255)
    mask = Image.open(src_path).convert("L")

    # Resize using NEAREST — this is critical for masks
    # NEAREST does NOT blend pixel values, so 0 stays 0 and 255 stays 255
    # If we used BILINEAR, we'd get values like 127 which would break our labels
    mask = mask.resize(IMG_SIZE, Image.NEAREST)

    # Convert to numpy array so we can do math on it
    mask_arr = np.array(mask)

    # Binarise: any pixel > 127 becomes 255 (lesion), rest becomes 0 (background)
    # This ensures perfectly clean 0 or 255 values, nothing in between
    mask_arr = (mask_arr > 127).astype(np.uint8) * 255

    # Convert back to PIL image so we can save it
    mask_clean = Image.fromarray(mask_arr)

    # Build destination path
    dst_path = os.path.join(PROCESSED_DIR, split_name, "masks", mask_filename)

    # Save the cleaned mask
    mask_clean.save(dst_path)


# ─────────────────────────────────────────────
# STEP 6 — Process ALL files for one split
# ─────────────────────────────────────────────

def process_split(file_list, split_name):
    print(f"\nProcessing {split_name} split...")

    # Loop through every filename in this split
    for i, filename in enumerate(file_list):

        # Process and save the image
        process_and_save_image(filename, split_name)

        # Process and save the matching mask
        process_and_save_mask(filename, split_name)

        # Print progress every 100 files so you know it's working
        if (i + 1) % 100 == 0:
            print(f"  Done {i+1} / {len(file_list)}")

    print(f"  {split_name} complete — {len(file_list)} pairs saved.")


# ─────────────────────────────────────────────
# STEP 7 — Compute and save dataset statistics
# ─────────────────────────────────────────────

def compute_and_save_stats(train_files):
    print("\nComputing dataset mean and std from training images...")

    all_means = []
    all_stds  = []

    for filename in train_files:
        path = os.path.join(PROCESSED_DIR, "train", "images", filename)

        # Open the processed (already resized) training image
        img = Image.open(path).convert("RGB")

        # Convert to float array, scale to 0-1 range
        arr = np.array(img, dtype=np.float32) / 255.0

        # Compute mean and std per channel (axis 0,1 = height and width)
        all_means.append(arr.mean(axis=(0, 1)))
        all_stds.append(arr.std(axis=(0, 1)))

    # Average across all images
    dataset_mean = np.stack(all_means).mean(axis=0)
    dataset_std  = np.stack(all_stds).mean(axis=0)

    print(f"  Mean per channel (R,G,B) : {dataset_mean}")
    print(f"  Std  per channel (R,G,B) : {dataset_std}")

    # Save as a .npy file so we can load it during training
    stats = {"mean": dataset_mean, "std": dataset_std}
    np.save("data/processed/stats.npy", stats)
    print("  Stats saved to data/processed/stats.npy")


# ─────────────────────────────────────────────
# MAIN — runs everything in order
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # 1. Create all output folders
    create_folders()

    # 2. Split filenames into train / val / test
    train_files, val_files, test_files = split_data()

    # 3. Process and save each split
    process_split(train_files, "train")
    process_split(val_files,   "val")
    process_split(test_files,  "test")

    # 4. Compute and save mean/std stats from training images
    compute_and_save_stats(train_files)

    print("\nAll done! Your data/processed/ folder is ready.")
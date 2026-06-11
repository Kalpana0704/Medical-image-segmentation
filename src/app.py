# FastAPI — web framework for building APIs
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import uvicorn

# Image processing
from PIL import Image
import numpy as np
import io
import base64
import time

# ML
import torch
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ─────────────────────────────────────────────
# Load model once at startup
# ─────────────────────────────────────────────
print("Loading model...")

device = torch.device("cpu")
model  = smp.Unet(
    encoder_name    = "resnet34",
    encoder_weights = None,
    in_channels     = 3,
    classes         = 1,
)
model.load_state_dict(
    torch.load(
        "models/best_model_pretrained.pth",
        map_location=device
    )
)
model.eval()
print("Model loaded!")

# Load stats for normalisation
stats = np.load(
    "D:/ISIC_DATA/data/processed/stats.npy",
    allow_pickle=True
).item()

# Transform for inference
transform = A.Compose([
    A.Resize(256, 256),
    ToTensorV2(),
])

# ─────────────────────────────────────────────
# Create FastAPI app
# ─────────────────────────────────────────────
app = FastAPI(
    title       = "Skin Lesion Segmentation API",
    description = "Upload a dermoscopy image and get segmentation mask",
    version     = "1.0"
)

@app.get("/")
def home():
    return {"message": "Skin Lesion Segmentation API is running!"}

@app.get("/health")
def health():
    return {"status": "healthy", "model": "ResNet34 U-Net"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    start_time = time.time()

    # Read uploaded image
    contents = await file.read()
    image    = Image.open(io.BytesIO(contents)).convert("RGB")
    img_arr  = np.array(image)

    # Preprocess
    augmented = transform(image=img_arr)
    img_tensor = augmented["image"].float() / 255.0

    # Normalise
    mean = torch.tensor(stats["mean"]).view(3, 1, 1)
    std  = torch.tensor(stats["std"]).view(3, 1, 1)
    img_tensor = (img_tensor - mean) / (std + 1e-6)

    # Predict
    with torch.no_grad():
        output    = model(img_tensor.unsqueeze(0))
        pred_mask = torch.sigmoid(output)
        pred_mask = (pred_mask > 0.35).float()

    # Convert mask to image
    mask_arr = (pred_mask.squeeze().numpy() * 255).astype(np.uint8)
    mask_img = Image.fromarray(mask_arr)

    # Encode as base64 to send in JSON
    buffer = io.BytesIO()
    mask_img.save(buffer, format="PNG")
    mask_b64 = base64.b64encode(buffer.getvalue()).decode()

    # Calculate dice if needed
    inference_time = (time.time() - start_time) * 1000

    return JSONResponse({
        "mask_base64"    : mask_b64,
        "inference_time" : f"{inference_time:.1f}ms",
        "image_size"     : f"{image.width}x{image.height}",
        "status"         : "success"
    })

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
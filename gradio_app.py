import gradio as gr
import torch
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import io

# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────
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

stats = np.load(
    "D:/ISIC_DATA/data/processed/stats.npy",
    allow_pickle=True
).item()

transform = A.Compose([
    A.Resize(256, 256),
    ToTensorV2(),
])

# ─────────────────────────────────────────────
# Prediction function
# ─────────────────────────────────────────────
def predict(input_image):
    if input_image is None:
        return None, None, "Please upload an image"

    # Preprocess
    img_arr   = np.array(input_image)
    augmented = transform(image=img_arr)
    img_tensor = augmented["image"].float() / 255.0

    mean = torch.tensor(stats["mean"]).view(3, 1, 1)
    std  = torch.tensor(stats["std"]).view(3, 1, 1)
    img_tensor = (img_tensor - mean) / (std + 1e-6)

    # Predict
    with torch.no_grad():
        output    = model(img_tensor.unsqueeze(0))
        pred_prob = torch.sigmoid(output).squeeze().numpy()
        pred_mask = (pred_prob > 0.35).astype(np.uint8) * 255

    # Create overlay
    img_resized = np.array(
        input_image.resize((256, 256))
    )
    overlay = img_resized.copy()
    overlay[pred_mask > 0] = (
        overlay[pred_mask > 0] * 0.5 +
        np.array([255, 0, 0]) * 0.5
    ).astype(np.uint8)

    # Calculate coverage percentage
    coverage = (pred_mask > 0).mean() * 100

    mask_image  = Image.fromarray(pred_mask)
    overlay_img = Image.fromarray(overlay)
    info = (
        f"Lesion coverage: {coverage:.1f}% of image\n"
        f"Model: ResNet34 U-Net\n"
        f"Dice Score on test set: 0.8917"
    )

    return mask_image, overlay_img, info

# ─────────────────────────────────────────────
# Build Gradio interface
# ─────────────────────────────────────────────
with gr.Blocks(title="Skin Lesion Segmentation") as demo:

    gr.Markdown("""
    # 🔬 Skin Lesion Segmentation
    Upload a dermoscopy image to get an automatic segmentation mask.
    
    **Model:** U-Net with pretrained ResNet34 encoder  
    **Test Dice Score:** 0.8917 | **IoU:** 0.8231
    """)

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                type  = "pil",
                label = "Upload Skin Lesion Image"
            )
            segment_btn = gr.Button(
                "🔍 Segment Lesion",
                variant = "primary"
            )

        with gr.Column():
            output_mask    = gr.Image(label="Predicted Mask")
            output_overlay = gr.Image(label="Overlay on Original")
            output_info    = gr.Textbox(label="Results", lines=3)

    segment_btn.click(
        fn      = predict,
        inputs  = [input_image],
        outputs = [output_mask, output_overlay, output_info]
    )

    gr.Markdown("""
    ### How to use
    1. Upload a dermoscopy image
    2. Click **Segment Lesion**
    3. View the predicted mask and overlay
    
    ### Model Performance
    | Metric | Score |
    |--------|-------|
    | Dice Score | 0.8917 |
    | IoU Score | 0.8231 |
    | Hausdorff | 18.06px |
    """)

    gr.Examples(
        examples = [],
        inputs   = [input_image]
    )

if __name__ == "__main__":
    demo.launch(share=True)
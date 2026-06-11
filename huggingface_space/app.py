import gradio as gr
import torch
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ── Load model ──
device = torch.device("cpu")
model  = smp.Unet(
    encoder_name    = "resnet34",
    encoder_weights = None,
    in_channels     = 3,
    classes         = 1,
)
model.load_state_dict(
    torch.load(
        "best_model_pretrained.pth",
        map_location=device
    )
)
model.eval()

# ── Load stats ──
stats = np.load("stats.npy", allow_pickle=True).item()

# ── Transform ──
transform = A.Compose([
    A.Resize(256, 256),
    ToTensorV2(),
])

# ── Prediction function ──
def predict(input_image):
    if input_image is None:
        return None, None, "Please upload an image"

    img_arr    = np.array(input_image)
    augmented  = transform(image=img_arr)
    img_tensor = augmented["image"].float() / 255.0

    mean = torch.tensor(stats["mean"]).view(3, 1, 1)
    std  = torch.tensor(stats["std"]).view(3, 1, 1)
    img_tensor = (img_tensor - mean) / (std + 1e-6)

    with torch.no_grad():
        output    = model(img_tensor.unsqueeze(0))
        pred_prob = torch.sigmoid(output).squeeze().numpy()
        pred_mask = (pred_prob > 0.35).astype(np.uint8) * 255

    img_resized = np.array(input_image.resize((256, 256)))
    overlay     = img_resized.copy()
    overlay[pred_mask > 0] = (
        overlay[pred_mask > 0] * 0.5 +
        np.array([255, 0, 0]) * 0.5
    ).astype(np.uint8)

    coverage    = (pred_mask > 0).mean() * 100
    mask_image  = Image.fromarray(pred_mask)
    overlay_img = Image.fromarray(overlay)
    info = (
        f"Lesion coverage : {coverage:.1f}% of image\n"
        f"Model           : ResNet34 U-Net\n"
        f"Test Dice Score : 0.8917\n"
        f"Test IoU Score  : 0.8231"
    )
    return mask_image, overlay_img, info

# ── Gradio UI ──
with gr.Blocks(title="Skin Lesion Segmentation") as demo:
    gr.Markdown("""
    # 🔬 Skin Lesion Segmentation
    Automatic segmentation of skin lesions from dermoscopy images.

    **Model:** U-Net with pretrained ResNet34 encoder
    **Test Dice Score:** 0.8917 — matches 2020 state of the art
    **Dataset:** ISIC 2018 Challenge
    """)

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                type  = "pil",
                label = "Upload Dermoscopy Image"
            )
            btn = gr.Button(
                "🔍 Segment Lesion",
                variant = "primary"
            )

        with gr.Column():
            out_mask    = gr.Image(label="Predicted Mask")
            out_overlay = gr.Image(label="Overlay on Original")
            out_info    = gr.Textbox(label="Results", lines=4)

    btn.click(
        fn      = predict,
        inputs  = [input_image],
        outputs = [out_mask, out_overlay, out_info]
    )

    gr.Markdown("""
    ### Model Performance vs Published Papers
    | Method | Dice Score |
    |--------|-----------|
    | Standard U-Net (2015) | 0.647 |
    | Attention U-Net (2018) | 0.665 |
    | BCDU-Net (2019) | 0.847 |
    | **Our Model** | **0.892** |
    | MCGU-Net (2020) | 0.895 |

    ### How to use
    1. Upload a dermoscopy skin lesion image
    2. Click Segment Lesion
    3. View predicted mask and red overlay
    """)

demo.launch()
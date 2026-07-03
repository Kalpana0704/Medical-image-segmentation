import gradio as gr
import torch
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.cm as cm                    # ← fix 1: added this import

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

# ── Risk assessment ──
def assess_risk(coverage, mean_confidence, pred_prob):
    risk_score = 0

    if coverage > 30:
        risk_score += 3
    elif coverage > 15:
        risk_score += 2
    elif coverage > 5:
        risk_score += 1

    if mean_confidence > 85:
        risk_score += 2
    elif mean_confidence > 70:
        risk_score += 1

    boundary     = np.gradient(pred_prob.astype(float))
    irregularity = np.sqrt(
        boundary[0]**2 + boundary[1]**2
    ).mean()

    if irregularity > 0.15:
        risk_score += 2
    elif irregularity > 0.08:
        risk_score += 1

    if risk_score >= 6:
        return "🔴 HIGH — Please consult a dermatologist"
    elif risk_score >= 3:
        return "🟡 MODERATE — Monitor and review"
    else:
        return "🟢 LOW — Routine monitoring recommended"

# ── Prediction function ──
def predict(input_image):

    # Input validation
    if input_image is None:
        return None, None, None, "⚠️ Please upload an image first"

    if input_image.size[0] < 64 or input_image.size[1] < 64:
        return None, None, None, "⚠️ Image too small. Minimum 64×64"

    if input_image.mode != "RGB":
        input_image = input_image.convert("RGB")

    try:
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

        # Binary mask
        mask_image = Image.fromarray(pred_mask)

        # Red overlay
        img_resized = np.array(input_image.resize((256, 256)))
        overlay     = img_resized.copy()
        overlay[pred_mask > 0] = (
            overlay[pred_mask > 0] * 0.5 +
            np.array([255, 0, 0]) * 0.5
        ).astype(np.uint8)
        overlay_img = Image.fromarray(overlay)

        # Confidence heatmap
        heatmap     = cm.jet(pred_prob)[:, :, :3]
        heatmap_img = Image.fromarray(
            (heatmap * 255).astype(np.uint8)
        )

        # Stats
        coverage  = (pred_mask > 0).mean() * 100
        mean_conf = pred_prob[pred_prob > 0.35].mean() * 100 \
                    if (pred_prob > 0.35).any() else 0
        high_conf = (pred_prob > 0.8).mean() * 100
        risk      = assess_risk(coverage, mean_conf, pred_prob)

        info = (
            f"Lesion coverage      : {coverage:.1f}%\n"
            f"Mean confidence      : {mean_conf:.1f}%\n"
            f"High confidence area : {high_conf:.1f}%\n"
            f"Risk assessment      : {risk}\n"
            f"⚠️ Not a medical diagnosis\n"
            f"Model: ResNet34 U-Net | Dice: 0.8917"
        )

        return mask_image, overlay_img, heatmap_img, info

    except Exception as e:
        return None, None, None, f"Error: {str(e)}"

# ── Gradio UI ──                              # ← fix 2: removed extra space
with gr.Blocks(
    title = "Skin Lesion Segmentation",
    theme = gr.themes.Soft()
) as demo:

    gr.Markdown("""
    # 🔬 Skin Lesion Segmentation System
    ### Automated dermoscopy analysis using Deep Learning
    """)

    with gr.Tabs():

        # ── Tab 1: Segmentation ──
        with gr.TabItem("🔍 Segmentation"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_image = gr.Image(
                        type  = "pil",
                        label = "Upload Dermoscopy Image"
                    )
                    btn = gr.Button(
                        "🔍 Segment Lesion",
                        variant = "primary",
                        size    = "lg"
                    )

                with gr.Column(scale=2):
                    with gr.Row():
                        out_mask    = gr.Image(label="Predicted Mask")
                        out_overlay = gr.Image(label="Red Overlay")
                    out_heatmap = gr.Image(label="Confidence Heatmap")
                    out_info    = gr.Textbox(
                        label = "Analysis Results",
                        lines = 6
                    )

            btn.click(
                fn      = predict,
                inputs  = [input_image],
                outputs = [
                    out_mask,
                    out_overlay,
                    out_heatmap,
                    out_info
                ]
            )

            gr.Examples(
                examples = [
                    ["example1.jpg"],
                    ["example2.jpg"],
                    ["example3.jpg"],
                ],
                inputs = [input_image],
                label  = "Click any example to test"
            )

        # ── Tab 2: Model Performance ──
        with gr.TabItem("📊 Model Performance"):
            gr.Markdown("""
            ## Model Architecture
            **U-Net with pretrained ResNet34 encoder**
            - Encoder: ResNet34 pretrained on ImageNet
            - Decoder: 4 upsampling blocks with skip connections
            - Parameters: 24,436,369
            - Input size: 256×256 RGB

            ## Training Details
            | Setting | Value |
            |---------|-------|
            | Dataset | ISIC 2018 Challenge |
            | Training images | 1,815 |
            | Optimizer | AdamW |
            | Loss function | Dice + BCE |
            | Epochs | 27 (early stopping) |
            | Hardware | Google Colab T4 GPU |

            ## Evaluation Results
            | Metric | Score |
            |--------|-------|
            | Dice Score | 0.8917 |
            | IoU Score | 0.8231 |
            | Hausdorff Distance | 18.06px |
            | Best Dice | 0.9881 |

            ## vs Published Papers
            | Method | Year | Dice |
            |--------|------|------|
            | Standard U-Net | 2015 | 0.647 |
            | Attention U-Net | 2018 | 0.665 |
            | R2U-Net | 2018 | 0.691 |
            | BCDU-Net | 2019 | 0.847 |
            | **Our Model** | **2024** | **0.892** |
            | MCGU-Net | 2020 | 0.895 |
            """)

        # ── Tab 3: How It Works ──
        with gr.TabItem("ℹ️ How It Works"):
            gr.Markdown("""
            ## How the Model Works

            ### 1. Preprocessing
            Image resized to 256×256 and normalised
            using training set statistics.

            ### 2. Encoder (ResNet34)
            Pretrained ResNet34 extracts features at
            4 scales — edges, textures, shapes, context.

            ### 3. Bottleneck
            Deepest representation captures global
            context — where the lesion roughly is.

            ### 4. Decoder with Skip Connections
            Skip connections restore spatial detail
            for precise boundary predictions.

            ### 5. Output
            Sigmoid converts raw outputs to
            probabilities. Pixels above 0.35
            threshold classified as lesion.

            ### Understanding the outputs
            - **Predicted Mask** — white = lesion
            - **Red Overlay** — lesion on original
            - **Confidence Heatmap** — red = high
              confidence, blue = low confidence

            ### ⚠️ Disclaimer
            Research purposes only.
            Not a medical diagnosis.
            Always consult a dermatologist.
            """)

demo.launch()
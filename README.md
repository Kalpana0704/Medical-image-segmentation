# Skin Lesion Segmentation using Deep Learning

[![HuggingFace](https://img.shields.io/badge/Demo-HuggingFace-yellow)](https://huggingface.co/spaces/USERNAME/skin-lesion-segmentation)
[![Python](https://img.shields.io/badge/Python-3.10-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red)]()
[![License](https://img.shields.io/badge/License-MIT-green)]()

## Live Demo
🔗 [Try it on Hugging Face Spaces](https://huggingface.co/spaces/USERNAME/skin-lesion-segmentation)

## Results

| Model | Dice Score | IoU | Hausdorff |
|-------|-----------|-----|-----------|
| Standard U-Net (2015) | 0.647 | — | — |
| Attention U-Net (2018) | 0.665 | — | — |
| Scratch U-Net (ours) | 0.846 | 0.756 | 22.3px |
| **Pretrained ResNet34 (ours)** | **0.8917** | **0.8231** | **18.06px** |
| BCDU-Net (2019) | 0.847 | — | — |
| MCGU-Net (2020) | 0.895 | — | — |

## Architecture
- U-Net with pretrained ResNet34 encoder
- Custom combined Dice + BCE loss
- Grad-CAM explainability
- ONNX export for production inference

## Project Structure
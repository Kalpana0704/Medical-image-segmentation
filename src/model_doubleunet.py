import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class DoubleUNet(nn.Module):
    """
    Two U-Nets in series.
    Network 1: VGG19 encoder, outputs mask1
    Network 2: scratch encoder, takes
               original * mask1 as input,
               outputs mask2
    Final: mask1 + mask2 combined
    """
    def __init__(self):
        super().__init__()

        # First U-Net with pretrained VGG19
        self.unet1 = smp.Unet(
            encoder_name    = "vgg19",
            encoder_weights = "imagenet",
            in_channels     = 3,
            classes         = 1,
        )

        # Second U-Net from scratch
        self.unet2 = smp.Unet(
            encoder_name    = "resnet34",
            encoder_weights = None,
            in_channels     = 3,
            classes         = 1,
        )

        # ASPP module for multi-scale context
        self.aspp = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1)
        )

    def forward(self, x):
        # First network prediction
        out1  = torch.sigmoid(self.unet1(x))

        # Multiply input by first prediction
        # Forces second network to focus on
        # lesion region
        x2    = x * out1

        # Second network refines prediction
        out2  = torch.sigmoid(self.unet2(x2))

        # Combine both predictions
        final = out1 + out2
        return final
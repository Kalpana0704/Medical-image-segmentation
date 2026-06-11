# torch is the main PyTorch library
import torch

# torch.nn contains all the building blocks for neural networks
import torch.nn as nn


# ─────────────────────────────────────────────
# BLOCK 1 — The basic double convolution block
# This is the repeated unit inside U-Net
# Every encoder and decoder level uses this
# ─────────────────────────────────────────────

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        # in_channels  = how many channels coming IN
        # out_channels = how many channels going OUT
        super().__init__()

        # nn.Sequential runs layers one after another automatically
        self.conv_block = nn.Sequential(

            # First convolution
            # kernel_size=3 means 3x3 filter
            # padding=1 keeps the spatial size the same (256 stays 256)
            # bias=False because BatchNorm handles the bias
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),

            # BatchNorm stabilises training — always after Conv
            nn.BatchNorm2d(out_channels),

            # ReLU adds non-linearity — inplace saves memory
            nn.ReLU(inplace=True),

            # Second convolution — same settings
            nn.Conv2d(out_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
        )

    def forward(self, x):
        # x is the input tensor
        # just pass it through the conv block
        return self.conv_block(x)


# ─────────────────────────────────────────────
# BLOCK 2 — One Encoder level
# = DoubleConv + MaxPool
# MaxPool halves the spatial size (256→128→64→32)
# ─────────────────────────────────────────────

class EncoderBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        # The double conv processes the features
        self.conv = DoubleConv(in_channels, out_channels)

        # MaxPool2d(2) halves height and width
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        # First apply double conv — save this as the skip connection
        features = self.conv(x)

        # Then pool to get the downsampled output
        pooled = self.pool(features)

        # Return BOTH:
        # pooled   → goes DOWN to next encoder level
        # features → goes SIDEWAYS to decoder (skip connection)
        return pooled, features


# ─────────────────────────────────────────────
# BLOCK 3 — One Decoder level
# = Upsample + concatenate skip + DoubleConv
# Upsample doubles the spatial size (32→64→128→256)
# ─────────────────────────────────────────────

class DecoderBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        # ConvTranspose2d is the "learnable upsample"
        # kernel_size=2, stride=2 doubles the spatial size
        self.upsample = nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size=2, stride=2
        )

        # After upsampling we concatenate the skip connection
        # so the input to DoubleConv is out_channels * 2
        self.conv = DoubleConv(out_channels * 2, out_channels)

    def forward(self, x, skip):
        # x    = tensor coming up from the level below
        # skip = tensor from the matching encoder level

        # Step 1: upsample x (doubles spatial size)
        x = self.upsample(x)

        # Step 2: concatenate skip connection along channel dimension
        # x shape:    (batch, out_channels, H, W)
        # skip shape: (batch, out_channels, H, W)
        # after cat:  (batch, out_channels*2, H, W)
        x = torch.cat([x, skip], dim=1)

        # Step 3: apply double conv to mix the features
        x = self.conv(x)

        return x


# ─────────────────────────────────────────────
# THE FULL U-NET
# Puts encoder, bottleneck, decoder together
# ─────────────────────────────────────────────

class UNet(nn.Module):

    def __init__(self):
        super().__init__()

        # ── ENCODER (going DOWN) ──
        # Each level: doubles channels, halves spatial size
        # Level 1: 3 channels in  → 64 channels out,  256x256 → 128x128
        # Level 2: 64 channels in → 128 channels out, 128x128 → 64x64
        # Level 3: 128 → 256,  64x64  → 32x32
        # Level 4: 256 → 512,  32x32  → 16x16
        self.enc1 = EncoderBlock(3,   64)
        self.enc2 = EncoderBlock(64,  128)
        self.enc3 = EncoderBlock(128, 256)
        self.enc4 = EncoderBlock(256, 512)

        # ── BOTTLENECK (deepest point) ──
        # No pooling here — just double conv
        # 512 → 1024 channels,  16x16 spatial size stays
        self.bottleneck = DoubleConv(512, 1024)

        # ── DECODER (going UP) ──
        # Each level: halves channels, doubles spatial size
        # Skip connections come from matching encoder level
        self.dec4 = DecoderBlock(1024, 512)
        self.dec3 = DecoderBlock(512,  256)
        self.dec2 = DecoderBlock(256,  128)
        self.dec1 = DecoderBlock(128,  64)

        # ── FINAL OUTPUT LAYER ──
        # 1x1 conv reduces 64 channels to 1 channel (our mask)
        # Output shape: (batch, 1, 256, 256)
        # Each pixel value = probability of being a lesion
        self.final_conv = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # x shape coming in: (batch, 3, 256, 256)

        # ── ENCODER ──
        # Each encoder returns (pooled_output, skip_features)
        x, skip1 = self.enc1(x)   # x: (B,64,128,128)  skip1: (B,64,256,256)
        x, skip2 = self.enc2(x)   # x: (B,128,64,64)   skip2: (B,128,128,128)
        x, skip3 = self.enc3(x)   # x: (B,256,32,32)   skip3: (B,256,64,64)
        x, skip4 = self.enc4(x)   # x: (B,512,16,16)   skip4: (B,512,32,32)

        # ── BOTTLENECK ──
        x = self.bottleneck(x)    # x: (B,1024,16,16)

        # ── DECODER ──
        # Each decoder takes x from below + skip from matching encoder
        x = self.dec4(x, skip4)   # x: (B,512,32,32)
        x = self.dec3(x, skip3)   # x: (B,256,64,64)
        x = self.dec2(x, skip2)   # x: (B,128,128,128)
        x = self.dec1(x, skip1)   # x: (B,64,256,256)

        # ── FINAL OUTPUT ──
        x = self.final_conv(x)    # x: (B,1,256,256)

        # We don't apply sigmoid here
        # We do it inside the loss function (more numerically stable)
        return x
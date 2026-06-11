import segmentation_models_pytorch as smp
import os

def get_pretrained_unet(use_pretrained=True):

    # Set cache location to D drive
    os.environ["HUGGINGFACE_HUB_CACHE"] = "D:/model_cache"
    os.environ["HF_HUB_CACHE"]          = "D:/model_cache"

    # During training: use imagenet weights
    # During inference: use None (no download needed)
    encoder_weights = "imagenet" if use_pretrained else None

    model = smp.Unet(
        encoder_name    = "resnet34",
        encoder_weights = encoder_weights,
        in_channels     = 3,
        classes         = 1,
    )
    return model
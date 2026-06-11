import torch
import numpy as np
import segmentation_models_pytorch as smp
import os

def export_to_onnx():

    print("Loading model...")
    device = torch.device("cpu")

    # Load model architecture
    model = smp.Unet(
        encoder_name    = "resnet34",
        encoder_weights = None,
        in_channels     = 3,
        classes         = 1,
    )

    # Load trained weights
    model.load_state_dict(
        torch.load(
            "models/best_model_pretrained.pth",
            map_location=device
        )
    )
    model.eval()
    print("Model loaded!")

    # Create dummy input — same size as training
    # batch=1, channels=3, height=256, width=256
    dummy_input = torch.randn(1, 3, 256, 256)

    # Export to ONNX
    os.makedirs("models", exist_ok=True)
    onnx_path = "models/model.onnx"

    print("Exporting to ONNX...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params   = True,      # save weights inside file
        opset_version   = 11,        # ONNX version
        do_constant_folding = True,  # optimise constants
        input_names     = ["input"],
        output_names    = ["output"],
        dynamic_axes    = {
            "input"  : {0: "batch_size"},
            "output" : {0: "batch_size"}
        }
    )
    print(f"ONNX model saved to: {onnx_path}")

    # Verify export worked
    import onnx
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model verified successfully!")

    # Check file size
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"Model size: {size_mb:.1f} MB")

    # Test ONNX inference speed
    import onnxruntime as ort
    import time

    print("\nTesting ONNX inference speed...")
    session = ort.InferenceSession(onnx_path)
    test_input = np.random.randn(1, 3, 256, 256).astype(np.float32)

    # Warmup
    session.run(None, {"input": test_input})

    # Time 10 runs
    start = time.time()
    for _ in range(10):
        session.run(None, {"input": test_input})
    elapsed = (time.time() - start) / 10

    print(f"Average inference time: {elapsed*1000:.1f}ms per image")
    print("\nONNX export complete!")

if __name__ == "__main__":
    export_to_onnx()
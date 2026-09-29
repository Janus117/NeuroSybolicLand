import torch
import numpy as np
from marker_detection.tphyolo.models.experimental import attempt_load
from marker_detection.tphyolo.utils.augmentations import letterbox
from marker_detection.tphyolo.utils.general import check_img_size

# --- Configuration ---
PYTORCH_MODEL_PATH = "../config/tphyolo.pt"  # Your PyTorch model file
ONNX_MODEL_PATH = "tphyolo_detector.onnx"        # Desired output ONNX file path
IMG_HEIGHT = 640                                 # Input image height for the model
IMG_WIDTH = 640                                  # Input image width for the model
DEVICE = 'cpu'                                   # Device for loading model ('cpu' or 'cuda')

def convert_model():
    print(f"Loading PyTorch model from {PYTORCH_MODEL_PATH}...")
    device = torch.device(DEVICE)
    model = attempt_load(PYTORCH_MODEL_PATH, map_location=device)
    model.eval()  # Set the model to evaluation mode

    # Determine model stride and checked image size (consistent with inference)
    stride = int(model.stride.max())
    imgsz = check_img_size([IMG_HEIGHT, IMG_WIDTH], s=stride)
    print(f"Model stride: {stride}, Checked image size: {imgsz}")

    # Create a dummy input tensor that matches the model's expected input
    # This mimics the preprocessing steps in your TphyoloGeneralDectector
    dummy_bgr_image = np.zeros((480, 640, 3), dtype=np.uint8) # HWC, BGR
    
    # Preprocessing (mirroring your detector's logic)
    img = letterbox(dummy_bgr_image, imgsz, stride=stride)[0] # Use auto=False if you want exact imgsz
    img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
    img = np.ascontiguousarray(img)
    
    dummy_input = torch.from_numpy(img).to(device).float()
    dummy_input /= 255.0  # Normalize
    if dummy_input.ndim == 3:
        dummy_input = dummy_input.unsqueeze(0)  # Add batch dimension: (1, C, H, W)

    print(f"Dummy input shape: {dummy_input.shape}")

    # Define input and output names for the ONNX model (optional but good practice)
    input_names = ["images"]
    output_names = ["output"] # Assuming the model(..., augment, visualize)[0] is the desired single output tensor

    print(f"Exporting model to ONNX format at {ONNX_MODEL_PATH}...")
    
    # The TPH-YOLO model's forward pass might take (self, x, augment=False, visualize=False)
    # We need to provide these additional arguments to torch.onnx.export
    # The model object itself is 'model'. Its forward method will be traced.
    torch.onnx.export(
        model,
        (dummy_input, False, False),  # Arguments for model.forward(x, augment, visualize)
        ONNX_MODEL_PATH,
        verbose=False,
        input_names=input_names,
        output_names=output_names,
        opset_version=12,  # Common opset version, 11 or higher is usually fine
        # dynamic_axes={'images': {0: 'batch_size'},  # Optional: for dynamic batch size
        #               'output': {0: 'batch_size'}}
    )
    print(f"ONNX model saved to {ONNX_MODEL_PATH}")

    # Optional: Verify the ONNX model
    try:
        import onnx
        onnx_model = onnx.load(ONNX_MODEL_PATH)
        onnx.checker.check_model(onnx_model)
        print("ONNX model integrity checked successfully.")
    except ImportError:
        print("ONNX Python package not found, skipping model check.")
    except Exception as e:
        print(f"ONNX model check failed: {e}")

if __name__ == '__main__':
    # Before running, ensure you have 'onnx' package installed: pip install onnx
    # Replace 'path/to/your/tphyolo_model.pt' with the actual path
    PYTORCH_MODEL_PATH = "../config/tphyolo.pt" # <<< CHANGE THIS
    if PYTORCH_MODEL_PATH == "YOUR_PYTORCH_MODEL_WEIGHTS.pt":
        print("Please update PYTORCH_MODEL_PATH in the script before running.")
    else:
        convert_model()
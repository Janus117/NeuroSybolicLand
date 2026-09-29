#!/usr/bin/env python3
"""
Convert PyTorch model to ONNX format for TensorRT conversion
"""

import torch
import torch.onnx
import argparse
import os

def convert_pytorch_to_onnx(model_path, output_path, input_size=(1, 3, 640, 640)):
    """
    Convert PyTorch model to ONNX format
    
    Args:
        model_path: Path to PyTorch model (.pt or .pth)
        output_path: Output path for ONNX model (.onnx)
        input_size: Input tensor size (batch, channels, height, width)
    """
    
    # Load PyTorch model
    print(f"Loading PyTorch model from {model_path}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model - handle different saving formats
    model = None
    
    try:
        # Method 1: Try loading as complete model
        print("Attempting to load as complete model...")
        model = torch.load(model_path, map_location=device)
        print("Successfully loaded complete model")
        
        # Check if it's a state dict wrapped in a dictionary
        if isinstance(model, dict):
            if 'model' in model:
                model = model['model']
                print("Extracted model from 'model' key")
            elif 'state_dict' in model:
                print("Found state_dict, but need model architecture...")
                print("Please provide the model class definition or use a complete model file")
                raise ValueError("State dict found but no model architecture")
            
    except Exception as e:
        print(f"Failed to load as complete model: {e}")
        print("Please ensure your model is saved as a complete model, not just state_dict")
        print("Use: torch.save(model, 'model.pt') instead of torch.save(model.state_dict(), 'model.pt')")
        raise
    
    # Ensure model is in eval mode
    if hasattr(model, 'eval'):
        model.eval()
    else:
        print("Warning: Model doesn't have eval() method")
    
    model = model.to(device)
    
    # Test the model with dummy input to verify it works
    dummy_input = torch.randn(input_size, device=device)
    print(f"Testing model with input shape: {input_size}")
    
    try:
        with torch.no_grad():
            test_output = model(dummy_input)
            if isinstance(test_output, tuple):
                print(f"Model outputs {len(test_output)} tensors")
                for i, out in enumerate(test_output):
                    print(f"  Output {i}: {out.shape}")
            else:
                print(f"Model output shape: {test_output.shape}")
    except Exception as e:
        print(f"Model test failed: {e}")
        raise
    
    # Define input and output names
    input_names = ['images']  # Use 'images' as default to match common models
    
    # Handle multiple outputs
    if isinstance(test_output, tuple):
        output_names = [f'output_{i}' for i in range(len(test_output))]
    else:
        output_names = ['output']
    
    print(f"Input names: {input_names}")
    print(f"Output names: {output_names}")
    
    # Dynamic axes for variable batch size (optional)
    dynamic_axes = {
        'images': {0: 'batch_size'}
    }
    for name in output_names:
        dynamic_axes[name] = {0: 'batch_size'}
    
    print(f"Converting to ONNX format...")
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,  # Use opset 11 for better TensorRT compatibility
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print(f"Successfully converted to {output_path}")
    
    # Verify the ONNX model
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model verification passed!")
    
    # Print ONNX model info
    print("\nONNX Model Information:")
    for input_tensor in onnx_model.graph.input:
        print(f"  Input: {input_tensor.name} - {[dim.dim_value for dim in input_tensor.type.tensor_type.shape.dim]}")
    for output_tensor in onnx_model.graph.output:
        print(f"  Output: {output_tensor.name} - {[dim.dim_value for dim in output_tensor.type.tensor_type.shape.dim]}")

def main():
    parser = argparse.ArgumentParser(description='Convert PyTorch model to ONNX')
    parser.add_argument('--model', required=True, help='Path to PyTorch model (.pt/.pth)')
    parser.add_argument('--output', required=True, help='Output ONNX model path (.onnx)')
    parser.add_argument('--input-size', nargs=4, type=int, default=[1, 3, 640, 640],
                       help='Input size (batch channels height width)')
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    convert_pytorch_to_onnx(
        args.model, 
        args.output, 
        tuple(args.input_size)
    )

if __name__ == '__main__':
    main() 
#!/usr/bin/env python3
"""
Convert ONNX model to TensorRT engine format
"""

import tensorrt as trt
import argparse
import os
import numpy as np

def build_engine(onnx_path, engine_path, precision='fp16', max_batch_size=1, 
                workspace_size=1<<30, verbose=False):
    """
    Build TensorRT engine from ONNX model
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Output path for TensorRT engine
        precision: Precision mode ('fp32', 'fp16', 'int8')
        max_batch_size: Maximum batch size
        workspace_size: Maximum workspace size in bytes (default 1GB)
        verbose: Enable verbose logging
    """
    
    # Create TensorRT logger
    TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    
    # Create builder and network
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX model
    print(f"Loading ONNX model from {onnx_path}")
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            print("Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    print(f"Successfully parsed ONNX model")
    print(f"Network inputs: {[network.get_input(i).name for i in range(network.num_inputs)]}")
    print(f"Network outputs: {[network.get_output(i).name for i in range(network.num_outputs)]}")
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Set workspace size - handle both old and new TensorRT API
    try:
        # TensorRT 8.0+
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
        print(f"Using new TensorRT API - Workspace size: {workspace_size} bytes")
    except AttributeError:
        # TensorRT 7.x and older
        config.max_workspace_size = workspace_size
        print(f"Using legacy TensorRT API - Workspace size: {workspace_size} bytes")
    
    # Set precision
    if precision == 'fp16':
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("Using FP16 precision")
        else:
            print("FP16 not supported on this platform, using FP32")
    elif precision == 'int8':
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            print("Using INT8 precision")
            # Note: For INT8, you need to provide calibration data
            # This is a simplified version - you may need a calibration dataset
        else:
            print("INT8 not supported on this platform, using FP32")
    else:
        print("Using FP32 precision")
    
    # Set optimization profiles for dynamic shapes (if needed)
    profile = builder.create_optimization_profile()
    
    # Configure input shapes - adjust based on your model
    input_tensor = network.get_input(0)
    input_shape = input_tensor.shape
    print(f"Input tensor shape: {input_shape}")
    
    # For dynamic batch size
    if input_shape[0] == -1:
        min_shape = (1,) + input_shape[1:]
        opt_shape = (max_batch_size//2,) + input_shape[1:] 
        max_shape = (max_batch_size,) + input_shape[1:]
        
        profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)
        print(f"Dynamic batch size: min={min_shape}, opt={opt_shape}, max={max_shape}")
    
    # Build engine
    print("Building TensorRT engine... This may take a while.")
    
    # Handle both old and new TensorRT API for engine building
    try:
        # TensorRT 8.0+
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            print("Failed to build TensorRT engine")
            return False
        
        # Save engine
        print(f"Saving TensorRT engine to {engine_path}")
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
        
        # For engine info, we need to deserialize it
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        
    except AttributeError:
        # TensorRT 7.x and older
        engine = builder.build_engine(network, config)
        
        if engine is None:
            print("Failed to build TensorRT engine")
            return False
        
        # Save engine
        print(f"Saving TensorRT engine to {engine_path}")
        with open(engine_path, 'wb') as f:
            f.write(engine.serialize())
    
    print("TensorRT engine built successfully!")
    
    # Print engine info
    print(f"Engine info:")
    
    # Handle both old and new TensorRT API for engine properties
    try:
        # TensorRT 8.0+
        print(f"  Num I/O tensors: {engine.num_io_tensors}")
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shape = engine.get_tensor_shape(name)
            dtype = engine.get_tensor_dtype(name)
            mode = engine.get_tensor_mode(name)
            print(f"  Tensor {i}: {name} - shape: {shape}, dtype: {dtype}, mode: {mode}")
    except AttributeError:
        # TensorRT 7.x and older
        print(f"  Max batch size: {engine.max_batch_size}")
        print(f"  Num bindings: {engine.num_bindings}")
        for i in range(engine.num_bindings):
            name = engine.get_binding_name(i)
            shape = engine.get_binding_shape(i)
            dtype = engine.get_binding_dtype(i)
            print(f"  Binding {i}: {name} - shape: {shape}, dtype: {dtype}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Convert ONNX model to TensorRT engine')
    parser.add_argument('--onnx', required=True, help='Path to ONNX model')
    parser.add_argument('--engine', required=True, help='Output TensorRT engine path')
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'int8'], default='fp16',
                       help='Precision mode (default: fp16)')
    parser.add_argument('--max-batch-size', type=int, default=1,
                       help='Maximum batch size (default: 1)')
    parser.add_argument('--workspace-size', type=int, default=1<<30,
                       help='Maximum workspace size in bytes (default: 1GB)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.engine), exist_ok=True)
    
    success = build_engine(
        args.onnx,
        args.engine,
        args.precision,
        args.max_batch_size,
        args.workspace_size,
        args.verbose
    )
    
    if success:
        print(f"\nConversion completed successfully!")
        print(f"TensorRT engine saved to: {args.engine}")
        print(f"\nTo use in your ROS2 node, set the engine_file_path parameter:")
        print(f"  ros2 run autoland_marker_detection marker_detector_node --ros-args -p engine_file_path:={args.engine}")
    else:
        print("Conversion failed!")
        exit(1)

if __name__ == '__main__':
    main() 
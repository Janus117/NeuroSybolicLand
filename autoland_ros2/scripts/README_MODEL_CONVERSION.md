# Model Conversion and Loading Guide

This guide explains how to convert PyTorch or ONNX models to TensorRT format and load them in the `autoland_marker_detection` ROS2 node.

## Prerequisites

### System Dependencies
```bash
# Install TensorRT (Ubuntu 20.04/22.04)
sudo apt-get update
sudo apt-get install tensorrt python3-libnvinfer-dev

# Verify CUDA installation
nvcc --version
nvidia-smi
```

### Python Dependencies
```bash
pip install torch torchvision onnx tensorrt
```

## Quick Start

### Option 1: Using the All-in-One Script
```bash
# Convert PyTorch model to TensorRT
./scripts/convert_model_to_tensorrt.sh --input your_model.pt --output models/detector.engine

# Convert ONNX model to TensorRT  
./scripts/convert_model_to_tensorrt.sh --input your_model.onnx --output models/detector.engine

# With custom settings
./scripts/convert_model_to_tensorrt.sh \
    --input your_model.pt \
    --output models/detector.engine \
    --input-size "1 3 640 640" \
    --precision fp16 \
    --verbose
```

### Option 2: Step-by-Step Conversion

#### Step 1: PyTorch → ONNX (if needed)
```bash
./scripts/convert_pytorch_to_onnx.py \
    --model your_model.pt \
    --output your_model.onnx \
    --input-size 1 3 640 640
```

#### Step 2: ONNX → TensorRT
```bash
./scripts/convert_onnx_to_tensorrt.py \
    --onnx your_model.onnx \
    --engine models/detector.engine \
    --precision fp16 \
    --max-batch-size 1
```

## Running the ROS2 Node

### Basic Usage
```bash
# Source ROS2 environment
source /opt/ros/humble/setup.bash
source install/setup.bash

# Run with default parameters (you must specify engine path)
ros2 run autoland_marker_detection marker_detector_node \
    --ros-args -p engine_file_path:=/path/to/your/detector.engine
```

### Advanced Configuration
```bash
ros2 run autoland_marker_detection marker_detector_node \
    --ros-args \
    -p engine_file_path:=/path/to/detector.engine \
    -p input_image_topic:=/camera/color/image_raw \
    -p depth_topic:=/camera/depth/image_raw \
    -p detection_topic:=/marker_detection \
    -p camera_frame:=camera_link \
    -p world_frame:=map
```

### Using Launch Files
Create a launch file for easier configuration:

```python
# launch/marker_detection.launch.py
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'engine_path',
            default_value='/path/to/your/detector.engine',
            description='Path to TensorRT engine file'
        ),
        
        Node(
            package='autoland_marker_detection',
            executable='marker_detector_node',
            name='marker_detector',
            parameters=[{
                'engine_file_path': LaunchConfiguration('engine_path'),
                'input_image_topic': '/camera/color/image_raw',
                'depth_topic': '/camera/depth/image_raw',
                'detection_topic': '/marker_detection',
                'camera_frame': 'camera_link',
                'world_frame': 'map'
            }],
            output='screen'
        )
    ])
```

Run with launch file:
```bash
ros2 launch autoland_marker_detection marker_detection.launch.py engine_path:=/path/to/detector.engine
```

## Model Requirements

### Input Format
Your model should accept input tensors with the following specifications:
- **Shape**: `(batch_size, 3, height, width)` - typically `(1, 3, 640, 640)`
- **Data Type**: `float32`
- **Range**: `[0.0, 1.0]` (normalized)
- **Channel Order**: RGB
- **Tensor Name**: `input` (configurable in TensorRT conversion)

### Output Format
Your model should output detection results with:
- **Shape**: `(batch_size, num_detections, 9)` - typically `(1, 18900, 9)`
- **Format**: `[x1, y1, x2, y2, confidence, class_id, ...]`
- **Coordinates**: Pixel coordinates in input image space
- **Tensor Name**: `output` (configurable in TensorRT conversion)

### Expected Model Architecture
The current implementation expects object detection models similar to YOLO:
- Input: RGB images
- Output: Bounding boxes with confidence scores and class IDs
- Preprocessing: Letterbox resizing, RGB conversion, normalization

## Conversion Options

### Precision Modes
- **FP32**: Full precision (largest size, highest accuracy)
- **FP16**: Half precision (recommended for RTX cards)
- **INT8**: 8-bit quantization (smallest size, requires calibration data)

### Optimization Tips
1. **Use FP16** for modern GPUs (RTX 20/30/40 series)
2. **Set appropriate workspace size** (1-4GB recommended)
3. **Optimize batch size** based on your use case
4. **Use dynamic shapes** if you need variable input sizes

### Custom Input Sizes
If your model uses different input dimensions:
```bash
# For 416x416 input
./scripts/convert_model_to_tensorrt.sh \
    --input your_model.pt \
    --output models/detector.engine \
    --input-size "1 3 416 416"
```

You may also need to modify the preprocessing in `tensorrt_infer.cpp`:
```cpp
// In preprocessImage function, change:
cv::Mat resized_img = letterbox(img_float, cv::Size(416, 416));  // Instead of 640, 640
```

## Troubleshooting

### Common Issues

#### 1. "No module named tensorrt"
```bash
# Install TensorRT Python bindings
sudo apt-get install python3-libnvinfer-dev
pip install tensorrt
```

#### 2. "Failed to deserialize CUDA engine"
- Engine was built for different GPU architecture
- TensorRT version mismatch
- Rebuild engine on target system

#### 3. "Invalid input or output tensor name"
- Check tensor names in your ONNX model
- Modify `TensorRTInference.cpp` to use correct names

#### 4. Performance Issues
- Use FP16 precision mode
- Increase workspace size
- Optimize batch size
- Check GPU memory usage

### Debugging
Enable verbose logging:
```bash
# During conversion
./scripts/convert_model_to_tensorrt.sh --input model.pt --output model.engine --verbose

# During inference (modify logger level in code)
```

### Verification
Test your converted model:
```bash
# Check engine info
python3 -c "
import tensorrt as trt
engine = trt.Logger()
with open('your_model.engine', 'rb') as f:
    runtime = trt.Runtime(engine)
    engine = runtime.deserialize_cuda_engine(f.read())
    print(f'Max batch size: {engine.max_batch_size}')
    for i in range(engine.num_bindings):
        print(f'Binding {i}: {engine.get_binding_name(i)} - {engine.get_binding_shape(i)}')
"
```

## Performance Optimization

### Inference Speed Tips
1. **Use appropriate precision**: FP16 typically 2x faster than FP32
2. **Batch processing**: Process multiple images together if possible
3. **GPU memory management**: Pre-allocate buffers when possible
4. **Asynchronous execution**: Use CUDA streams for overlap

### Memory Optimization
1. **Workspace size**: Balance between compilation time and optimization
2. **Dynamic shapes**: Only use if necessary (adds overhead)
3. **Engine caching**: Save and reuse engines to avoid rebuild time

## Examples

### YOLOv5 Model Conversion
```bash
# Export YOLOv5 to ONNX first
python export.py --weights yolov5s.pt --include onnx --img 640

# Convert to TensorRT
./scripts/convert_model_to_tensorrt.sh \
    --input yolov5s.onnx \
    --output models/yolov5s.engine \
    --precision fp16
```

### Custom Detection Model
```bash
# For a custom PyTorch detection model
./scripts/convert_model_to_tensorrt.sh \
    --input custom_detector.pth \
    --output models/custom_detector.engine \
    --input-size "1 3 512 512" \
    --precision fp16 \
    --max-batch-size 2
```

## Support

For issues with model conversion or loading:
1. Check that your model follows the expected input/output format
2. Verify TensorRT and CUDA versions are compatible
3. Test with a simple model first
4. Enable verbose logging for detailed error messages

## References
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [ONNX Documentation](https://onnx.ai/onnx/)
- [PyTorch Model Export](https://pytorch.org/tutorials/advanced/super_resolution_with_onnxruntime.html) 
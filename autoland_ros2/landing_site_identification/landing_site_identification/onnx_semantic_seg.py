import time
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime
import os
n_classes = 23 
color = np.array([[  0,   0,   0],
 [128,  64, 128],
 [130,  76,   0],
 [  0, 102,   0],
 [112, 103,  87],
 [ 28,  42, 168],
 [ 48,  41,  30],
 [  0,  50,  89],
 [107, 142,  35],
 [ 70,  70,  70],
 [102, 102, 156],
 [254, 228,  12],
 [254, 148,  12],
 [190, 153, 153],
 [153, 153, 153],
 [255,  22,  96],
 [102,  51,   0],
 [  9, 143, 150],
 [119,  11,  32],
 [ 51,  51,   0],
 [190, 250, 190],
 [112, 150, 146],
 [  2, 135, 115],
 [255,   0,   0]])

labels = ['unlabeled', 'paved-area', 'dirt', 'grass', 'gravel', 'water', 'rocks', 'pool', 'roof', 'wall', 'window', 'door', 'fence', 'fence-pole', 'person', 'dog', 'car', 'bicycle', 'tree', 'bald-tree', 'ar-marker', 'obstacle', 'conflicting']


def load_model(model_path):
    """
    Load the ONNX model with optimized settings for Jetson Nano
    """
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    
    # Optimize CUDA provider settings for Jetson Nano
    cuda_provider_options = {
        'device_id': 0,
        # 'gpu_mem_limit': 512 * 1024 * 1024,  # 512MB - reduced from 1GB
        'arena_extend_strategy': 'kSameAsRequested',  # Changed strategy
        'cudnn_conv_algo_search': 'HEURISTIC',
        'do_copy_in_default_stream': True,
    }
    
    providers = [
        ('CUDAExecutionProvider', cuda_provider_options),
        'CPUExecutionProvider'
    ]

    available = onnxruntime.get_available_providers()
    # if "TensorrtExecutionProvider" in available:
    #     trt_provider_options = {
    #         "device_id": 0,
    #         "trt_fp16_enable": False,
    #         "trt_int8_enable": True,
    #         # Engine + timing caches speed up subsequent runs
    #         "trt_engine_cache_enable": True,
    #         "trt_engine_cache_path": "./trt_engine_cache",
    #         "trt_timing_cache_enable": True,
    #         "trt_timing_cache_path": "./trt_engine_cache/timing.cache",
    #         # Nano has no DLA; keep disabled
    #         "trt_dla_enable": False,
    #         # More predictable build on small devices:
    #         "trt_force_sequential_engine_build": True,
    #         # Helpful when diagnosing partitioning:
    #         "trt_dump_subgraphs": False,
    #     }
    #     providers.append(("TensorrtExecutionProvider", trt_provider_options))

    return onnxruntime.InferenceSession(model_path, options, providers=providers)

def get_input_details(session):
    """
    Get input details from the model
    """
    model_inputs = session.get_inputs()
    input_names = [input.name for input in model_inputs]
    return input_names

def process_image(image, size=(1152, 768), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Process image and ensure it's on GPU memory
    """
    # print(f"Processing image with size: {size}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[0] != size[1] or image.shape[1] != size[0]:
        image = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    image = image.astype(np.float32)
    image = image / 255.0
    
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    image = (image - mean) / std
    image = image.transpose(2, 0, 1)
    image = image.reshape(1, 3, size[1], size[0])
    
    # Ensure contiguous memory for better GPU performance
    image = np.ascontiguousarray(image)
    # print("Image processing completed")
    return image

def run_inference(session, image, size=(640, 480)):
    """
    Run inference on the input data
    """
    input_names = get_input_details(session)
    # print(f"Input names: {input_names}")
    input_data = process_image(image, size=size)
    
    outputs = session.run(None, {input_names[0]: input_data})

    return outputs[0]

def generate_mask(outputs):
    """
    Generate the mask from the outputs
    """
    mask = np.argmax(outputs, axis=1).squeeze()
    seg = mask_to_semantic(mask)
    return seg

def mask_to_semantic(mask):
    output_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    # color = np.array([[class_dict[i][' r'], class_dict[i][' g'], class_dict[i][' b']] for i in range(len(class_dict))])
    # print(color)
    output_rgb[:] = color[mask]
    
    return output_rgb

if __name__ == '__main__':
    model = load_model('models/unet-mobilenet_v2_quantized.onnx')
    # print model input and output shape
    print(model.get_inputs()[0].shape)
    print(model.get_outputs()[0].shape)
    
        # Warm-up run to initialize CUDA
    image = cv2.imread('test_images/001.jpg')
    for i in range(10):
        _ = run_inference(model, image)

    
    # Actual inference with timing
    times = []
    n_runs = 10  # Number of runs for averaging
    
    for i in range(n_runs):
        time_1 = time.time()
        pred_mask = run_inference(model, image, size=(640, 480))
        print(f"Pred mask shape: {pred_mask.shape}")
        time_2 = time.time()
        times.append(time_2 - time_1)

    # Print performance statistics
    avg_time = np.mean(times)
    std_time = np.std(times)
    fps = 1.0 / avg_time
    
    print(f'Average inference time: {avg_time:.4f}s ± {std_time:.4f}s')
    print(f'FPS: {fps:.2f}')

    # image = cv2.imread('rgb_img.png')

    # Generate and save mask
    pred_mask = generate_mask(pred_mask)
    # plt.imshow(pred_mask)
    # plt.savefig('pred_mask.png')
    cv2.imwrite('pred_mask.png', cv2.cvtColor(pred_mask, cv2.COLOR_RGB2BGR))
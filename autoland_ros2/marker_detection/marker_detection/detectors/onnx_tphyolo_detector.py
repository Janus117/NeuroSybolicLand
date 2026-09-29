import onnxruntime
import numpy as np
import cv2
import torch # Still needed for NMS if using the PyTorch version of NMS

from marker_detection.result import PixelResult
from marker_detection.tphyolo.utils.augmentations import letterbox
from marker_detection.tphyolo.utils.general import non_max_suppression, check_img_size, scale_coords
# Re-use YoloOptions if it's defined elsewhere and applicable
# from marker_detection.detectors.tphyolo_general_detector import YoloOptions
from marker_detection.detectors.marker_general_detector import MarkerGeneralDetector
# If YoloOptions is not imported, define it here or pass parameters individually
class YoloOptions:
    def __init__(self):
        self.imgsz = [640, 640]
        self.conf_thres = 0.25
        self.iou_thres = 0.45
        self.classes = None  # List of class indices to filter by, or None for all
        self.agnostic_nms = False
        self.max_det = 1000

class ONNXTphyoloDetector(MarkerGeneralDetector):
    def __init__(self, onnx_model_path, class_names, name='onnx_tphyolo_detector', device_preference='cuda', target_marker_id=0):
        self.name = name
        self.target_marker_id = target_marker_id
        self.detector_options = YoloOptions() # Using the defined YoloOptions
        self.class_names = class_names # Dict: {index: "name"}, e.g., {0: "marker0", 1: "marker1"}

        # Initialize ONNX Runtime session
        providers = ['CPUExecutionProvider']
        if device_preference.lower() == 'cuda':
            if onnxruntime.get_device() == 'GPU':
                providers.insert(0, 'CUDAExecutionProvider')
            else:
                print("Warning: CUDA device preference selected, but ONNXRuntime is not using GPU. Falling back to CPU.")
        
        self.ort_session = onnxruntime.InferenceSession(onnx_model_path, providers=providers)
        self.input_name = self.ort_session.get_inputs()[0].name
        
        # Stride and image size should ideally match what was used for ONNX export
        # For TPH-YOLO, stride is often 32, but it's best if this can be configured or derived
        self.stride = 32 # Default, adjust if known to be different for your model
        self.img_size_onnx = check_img_size(self.detector_options.imgsz, s=self.stride)
        print(f"ONNX Detector initialized. Input: '{self.input_name}', Image Size: {self.img_size_onnx}, Stride: {self.stride}")
        print(f"Using ONNX Runtime with providers: {self.ort_session.get_providers()}")


    def detect(self, image_bgr:np.ndarray) -> PixelResult:  
        """Expects a BGR image (OpenCV default)"""
        img_letterboxed = letterbox(image_bgr.copy(), new_shape=self.img_size_onnx, stride=self.stride)[0]
        # Convert HWC (BGR) to CHW (RGB)
        img_chw_rgb = img_letterboxed.transpose((2, 0, 1))[::-1]
        img_contiguous = np.ascontiguousarray(img_chw_rgb)
        
        # Normalize and add batch dimension
        input_tensor_np = img_contiguous.astype(np.float32) / 255.0
        input_tensor_np = np.expand_dims(input_tensor_np, axis=0)

        # ONNX Runtime inference
        ort_inputs = {self.input_name: input_tensor_np}
        ort_outs = self.ort_session.run(None, ort_inputs) # Get all outputs
        
        # Output from ONNX is a list of numpy arrays.
        # For YOLO, this is typically the raw prediction tensor [batch_size, num_detections, 5 + num_classes]
        pred_numpy = ort_outs[0]

        # Convert NumPy output to PyTorch tensor to use the existing non_max_suppression from tphyolo.utils
        # This requires PyTorch to be available in the environment.
        # NMS will run on CPU here by default unless the tensor is moved to CUDA and NMS supports it.
        pred_tensor = torch.from_numpy(pred_numpy).to(torch.device('cpu'))

        # Apply Non-Maximum Suppression
        pred_nms = non_max_suppression(
            pred_tensor,
            self.detector_options.conf_thres,
            self.detector_options.iou_thres,
            self.detector_options.classes, # Filter by class (e.g., [0] for only class 0)
            self.detector_options.agnostic_nms,
            max_det=self.detector_options.max_det
        )
        # pred_nms is a list of detections per image. For batch size 1, access pred_nms[0].

        pixel_result = PixelResult() # Default empty result
        detected_target = False
        
        if pred_nms and len(pred_nms[0]): # Check if any detections for the first image
            detections = pred_nms[0] # Detections for the first image: [x1, y1, x2, y2, conf, cls_idx]
            
            # Scale coordinates from img_size_onnx (letterboxed) back to original image shape
            # detections[:, :4] = scale_coords(input_tensor_np.shape[2:], detections[:, :4], original_shape).round()

            for det_result in detections:
                x1, y1, x2, y2, conf, cls_idx_tensor = det_result
                
                cls_idx = int(cls_idx_tensor.item())
                confidence = conf.item()

                # Get marker ID from class name (e.g., "marker0" -> 0)
                # This assumes self.class_names is like {0: "marker0", 1: "marker1", ...}
                marker_id_from_name = -1
                if cls_idx in self.class_names:
                    class_name_str = self.class_names[cls_idx]
                    if class_name_str.startswith("marker") and class_name_str[len("marker"):].isdigit():
                        try:
                            marker_id_from_name = int(class_name_str[len("marker"):])
                        except ValueError:
                            print(f"Warning: Could not parse marker ID from class name: {class_name_str}")
                    # else: # Handle other class name formats if necessary
                    #     marker_id_from_name = cls_idx # Or treat cls_idx as the ID
                else:
                    print(f"Warning: Detected class index {cls_idx} not in provided class_names.")


                if marker_id_from_name == self.target_marker_id:
                    pixel_result = PixelResult(marker_id_from_name, confidence, 
                                             x1.item(), y1.item(), x2.item(), y2.item())
                    break # Found target marker


        return pixel_result



    # Optional: A method to update YoloOptions if needed at runtime
    def set_detection_options(self, conf_thres=None, iou_thres=None, max_det=None):
        if conf_thres is not None:
            self.detector_options.conf_thres = conf_thres
        if iou_thres is not None:
            self.detector_options.iou_thres = iou_thres
        if max_det is not None:
            self.detector_options.max_det = max_det
from marker_detection.detectors.marker_general_detector import MarkerGeneralDetector
from marker_detection.result import PixelResult
import rospy
import tf
from geometry_msgs.msg import PoseStamped
import message_filters
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Path
from cv_bridge import CvBridge
from std_msgs.msg import Bool, String
# from marker_detection.tphyolo.models.experimental import attempt_load
from marker_detection.tphyolo.utils.general import (check_img_size, non_max_suppression)
from marker_detection.tphyolo.utils.augmentations import letterbox
from marker_detection.tphyolo.utils.plots import Annotator, Colors
from marker_detection.nms import non_max_suppression_numpy
import numpy as np
import torch
import math
import cv2
import tensorrt as trt
import pycuda.driver as cuda
import copy
import time
import datetime

class YoloOptions:
    def __init__(self):
        self.imgsz = [640, 640]
        self.conf_thres = 0.25
        self.iou_thres = 0.45
        self.classes = None
        self.agnostic_nms = False
        self.max_det =  1000


class TrtGeneralDectector(MarkerGeneralDetector):
    def __init__(self, engine_path, name='trt_detector', target_marker_id=0):
        self.name = name
        self.target_marker_id = target_marker_id
        self.cls_names = ['marker_0', 'marker_1', 'marker_2', 'marker_3']
        # self.model = attempt_load(model_path)
        # self.model.to(torch.device(device))
        self.detector_options = YoloOptions()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        cuda.init() 
        device = cuda.Device(0)
        self.ctx = device.make_context()
        # device = cuda.Device(0) 
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        # Determine dimensions and create page-locked memory buffers
        self.host_inputs = []
        self.cuda_inputs = []
        self.host_outputs = []
        self.cuda_outputs = []
        self.bindings = []
        
        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding)) * self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            host_mem = cuda.pagelocked_empty(size, dtype)
            cuda_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(cuda_mem))
            if self.engine.binding_is_input(binding):
                self.host_inputs.append(host_mem)
                self.cuda_inputs.append(cuda_mem)
            else:
                self.host_outputs.append(host_mem)
                self.cuda_outputs.append(cuda_mem)

        self.stream = cuda.Stream()
        # ctx.pop()
        self.warm_up()


    def warm_up(self):
        dummy_input = np.zeros((1, 3, 480, 640), dtype=np.float32)
        self.infer(dummy_input)
    
    def infer(self, img):
        # Copy input data to host buffer
        np.copyto(self.host_inputs[0], img.ravel())
        # print('input shape:', self.host_inputs[0].shape)
        # Transfer input data to GPU
        self.ctx.push()
        cuda.memcpy_htod_async(self.cuda_inputs[0], self.host_inputs[0], self.stream)
        
        # Run inference
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        
        # Transfer predictions back from GPU
        cuda.memcpy_dtoh_async(self.host_outputs[3], self.cuda_outputs[3], self.stream)
        
        # Synchronize the stream
        self.stream.synchronize()
        
        pred = self.host_outputs[3].reshape(1, -1, 9)
        # print('pred shape:', pred.shape)
        # Return the output
        return pred

    def preprocess_img(self, image):
        stride = int(32)  # model stride
        image = image.astype(np.float32)
        # print('image: ', np.max(image), np.min(image))
        # names = self.model.module.names if hasattr(self.model, 'module') else self.model.names  # get class names
        img_size = self.detector_options.imgsz
        img_size = check_img_size(img_size,
                                s=stride)  # check image size: check whether the original image size is the multiple of the stride, if not satisfy, a satisfied imgsz will be calculated automatically
        img = letterbox(image, img_size, stride=stride)[0]  ## img: the resized image
        # Convert
        img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        img = np.ascontiguousarray(
            img)  ## convert the incontinuous memory to continuous memory, to speed the computation speed
        # img = torch.from_numpy(
        #     img).cuda()  ## e.g., img: torch.Size([3,640, 480]), 3 is channel, 640 is the height, 480 is the width of the image
        # img = img.float()
        img /= 255.0  # 0 - 255 to 0.0 - 1.0
        if len(img.shape) == 3:
            img = img[None]
        
        return img

    def detect(self, image:np.ndarray) -> PixelResult:  
        # current_time = datetime.datetime.now()
    
        # Format the time as a string
        # time_str = current_time.strftime("%Y%m%d_%H%M%S")
        # cv2.imwrite(time_str+'.png', image)
        # image_to_show = copy.deepcopy(image)
        image = self.preprocess_img(image)
        # print("input image: ", image.shape)
        pred = self.infer(image)
        # print('pred: ', pred)

        pred = non_max_suppression_numpy(pred, self.detector_options.conf_thres, self.detector_options.iou_thres,
                                     self.detector_options.classes, self.detector_options.agnostic_nms,
                                max_det=self.detector_options.max_det)  ## max_det is the default maximum bounding boxes
        pixel_result = PixelResult() # Default empty result

        # Convert pred[0] to a NumPy array if it's not already
        pred_array = np.array(pred[0])

        # Extract marker IDs and confidences using vectorized operations
        marker_ids = np.array([int(self.cls_names[int(result[-1])][-1]) for result in pred_array])
        confidences = pred_array[:, -2]

        # Find the index of the target marker
        target_index = np.where(marker_ids == self.target_marker_id)[0]

        if len(target_index) > 0:
            # Get the first occurrence of the target marker
            i = target_index[0]
            result = pred_array[i]
            
            # Extract coordinates once
            x1, y1, x2, y2 = map(int, result[:4])
            
            # Draw rectangle
            # cv2.rectangle(image_to_show, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Create PixelResult object
            pixel_result = PixelResult(
                self.target_marker_id,
                confidences[i],
                x1, y1, x2, y2,
                # image_to_show
            )
            
        return pixel_result

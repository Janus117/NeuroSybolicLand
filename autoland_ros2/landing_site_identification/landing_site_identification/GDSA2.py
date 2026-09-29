
import random
from dataclasses import dataclass
from typing import Any, List, Dict, Optional, Union, Tuple

import cv2
import torch
import requests
import numpy as np
from PIL import Image
import plotly.express as px

import matplotlib.pyplot as plt
import plotly.graph_objects as go
from transformers import AutoModelForMaskGeneration, AutoProcessor, pipeline, GPTQConfig
from sam2.sam2_image_predictor import SAM2ImagePredictor
import time

@dataclass
class BoundingBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def xyxy(self) -> List[float]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]

@dataclass
class DetectionResult:
    score: float
    label: str
    box: BoundingBox
    mask: Optional[np.array] = None

    @classmethod
    def from_dict(cls, detection_dict: Dict) -> 'DetectionResult':
        return cls(score=detection_dict['score'],
                label=detection_dict['label'],
                box=BoundingBox(xmin=detection_dict['box']['xmin'],
                                ymin=detection_dict['box']['ymin'],
                                xmax=detection_dict['box']['xmax'],
                                ymax=detection_dict['box']['ymax']))
     

def annotate(image: Union[Image.Image, np.ndarray], detection_results: List[DetectionResult]) -> np.ndarray:
    # Convert PIL Image to OpenCV format
    image_cv2 = np.array(image) if isinstance(image, Image.Image) else image
    image_cv2 = cv2.cvtColor(image_cv2, cv2.COLOR_RGB2BGR)
    # print(f"detection_results: {detection_results} \n\n")
    print(f"type: {type(detection_results)}")
    # Iterate over detections and add bounding boxes and masks
    for detection in detection_results:
        label = detection.label
        score = detection.score
        box = detection.box
        mask = detection.mask

        # Debug: print bounding box and mask info
        print(f"Detection: label={label}, score={score}, box=({box.xmin},{box.ymin},{box.xmax},{box.ymax})")
        if mask is not None:
            print(f"  Mask shape: {mask.shape}, dtype: {mask.dtype}, min: {mask.min()}, max: {mask.max()}")
        else:
            print("  No mask attached.")

        # Check bounding box validity
        h, w = image_cv2.shape[:2]
        if not (0 <= box.xmin < box.xmax <= w and 0 <= box.ymin < box.ymax <= h):
            print(f"  WARNING: Bounding box out of image bounds! Image size: ({w},{h})")

        # Sample a random color for each detection
        color = np.random.randint(0, 256, size=3)

        # Draw bounding box
        # cv2.rectangle(image_cv2, (box.xmin, box.ymin), (box.xmax, box.ymax), color.tolist(), 2)
        y_offset = random.randint(-10, 10)
        cv2.putText(
            image_cv2,
            f'{label}: {score:.2f}',
            (int((box.xmax + box.xmin)/2), int((box.ymax + box.ymin)/2) + y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color.tolist(),
            2
        )

        # If mask is available, apply it
        if mask is not None:
            print(f"  Mask shape: {mask.shape}, dtype: {mask.dtype}, min: {mask.min()}, max: {mask.max()}")
            # Check mask shape
            if mask.shape[0] != h or mask.shape[1] != w:
                print(f"  WARNING: Mask shape {mask.shape} does not match image shape ({h},{w})!")
            try:
                mask_uint8 = (mask * 255).astype(np.uint8)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image_cv2, contours, -1, color.tolist(), 2)
            except Exception as e:
                print(f"  ERROR applying mask/contours: {e}")

    return cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)

def annotate_and_save(
    image: Union[Image.Image, np.ndarray],
    detections: List[DetectionResult],
    save_name: Optional[str] = None
) -> None:
    annotated_image = annotate(image, detections)
    plt.imsave("annotated_image.png", annotated_image)
    # plt.axis('off')
    # if save_name:
        # plt.savefig(save_name, bbox_inches='tight')
    # plt.show()
     

def random_named_css_colors(num_colors: int) -> List[str]:
    """
    Returns a list of randomly selected named CSS colors.

    Args:
    - num_colors (int): Number of random colors to generate.

    Returns:
    - list: List of randomly selected named CSS colors.
    """
    # List of named CSS colors
    named_css_colors = [
        'aliceblue', 'antiquewhite', 'aqua', 'aquamarine', 'azure', 'beige', 'bisque', 'black', 'blanchedalmond',
        'blue', 'blueviolet', 'brown', 'burlywood', 'cadetblue', 'chartreuse', 'chocolate', 'coral', 'cornflowerblue',
        'cornsilk', 'crimson', 'cyan', 'darkblue', 'darkcyan', 'darkgoldenrod', 'darkgray', 'darkgreen', 'darkgrey',
        'darkkhaki', 'darkmagenta', 'darkolivegreen', 'darkorange', 'darkorchid', 'darkred', 'darksalmon', 'darkseagreen',
        'darkslateblue', 'darkslategray', 'darkslategrey', 'darkturquoise', 'darkviolet', 'deeppink', 'deepskyblue',
        'dimgray', 'dimgrey', 'dodgerblue', 'firebrick', 'floralwhite', 'forestgreen', 'fuchsia', 'gainsboro', 'ghostwhite',
        'gold', 'goldenrod', 'gray', 'green', 'greenyellow', 'grey', 'honeydew', 'hotpink', 'indianred', 'indigo', 'ivory',
        'khaki', 'lavender', 'lavenderblush', 'lawngreen', 'lemonchiffon', 'lightblue', 'lightcoral', 'lightcyan', 'lightgoldenrodyellow',
        'lightgray', 'lightgreen', 'lightgrey', 'lightpink', 'lightsalmon', 'lightseagreen', 'lightskyblue', 'lightslategray',
        'lightslategrey', 'lightsteelblue', 'lightyellow', 'lime', 'limegreen', 'linen', 'magenta', 'maroon', 'mediumaquamarine',
        'mediumblue', 'mediumorchid', 'mediumpurple', 'mediumseagreen', 'mediumslateblue', 'mediumspringgreen', 'mediumturquoise',
        'mediumvioletred', 'midnightblue', 'mintcream', 'mistyrose', 'moccasin', 'navajowhite', 'navy', 'oldlace', 'olive',
        'olivedrab', 'orange', 'orangered', 'orchid', 'palegoldenrod', 'palegreen', 'paleturquoise', 'palevioletred', 'papayawhip',
        'peachpuff', 'peru', 'pink', 'plum', 'powderblue', 'purple', 'rebeccapurple', 'red', 'rosybrown', 'royalblue', 'saddlebrown',
        'salmon', 'sandybrown', 'seagreen', 'seashell', 'sienna', 'silver', 'skyblue', 'slateblue', 'slategray', 'slategrey',
        'snow', 'springgreen', 'steelblue', 'tan', 'teal', 'thistle', 'tomato', 'turquoise', 'violet', 'wheat', 'white',
        'whitesmoke', 'yellow', 'yellowgreen'
    ]

    # Sample random named CSS colors
    return random.sample(named_css_colors, min(num_colors, len(named_css_colors)))


def mask_to_polygon(mask: np.ndarray) -> List[List[int]]:
    # Find contours in the binary mask
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Find the contour with the largest area
    largest_contour = max(contours, key=cv2.contourArea)

    # Extract the vertices of the contour
    polygon = largest_contour.reshape(-1, 2).tolist()

    return polygon

def polygon_to_mask(polygon: List[Tuple[int, int]], image_shape: Tuple[int, int]) -> np.ndarray:
    """
    Convert a polygon to a segmentation mask.

    Args:
    - polygon (list): List of (x, y) coordinates representing the vertices of the polygon.
    - image_shape (tuple): Shape of the image (height, width) for the mask.

    Returns:
    - np.ndarray: Segmentation mask with the polygon filled.
    """
    # Create an empty mask
    mask = np.zeros(image_shape, dtype=np.uint8)

    # Convert polygon to an array of points
    pts = np.array(polygon, dtype=np.int32)

    # Fill the polygon with white color (255)
    cv2.fillPoly(mask, [pts], color=(255,))

    return mask

def load_image(image_str: str) -> Image.Image:
    if image_str.startswith("http"):
        image = Image.open(requests.get(image_str, stream=True).raw).convert("RGB")
    else:
        image = Image.open(image_str).convert("RGB")

    return image

def get_boxes(results: DetectionResult) -> List[List[List[float]]]:
    boxes = []
    for result in results:
        xyxy = result.box.xyxy
        boxes.append(xyxy)

    return [boxes]

def refine_masks(masks: torch.BoolTensor, polygon_refinement: bool = False) -> List[np.ndarray]:
    masks = masks.cpu().float()
    masks = masks.permute(0, 2, 3, 1)
    masks = masks.mean(axis=-1)
    masks = (masks > 0).int()
    masks = masks.numpy().astype(np.uint8)
    masks = list(masks)

    if polygon_refinement:
        for idx, mask in enumerate(masks):
            shape = mask.shape
            polygon = mask_to_polygon(mask)
            mask = polygon_to_mask(polygon, shape)
            masks[idx] = mask

    return masks
     
class GDSA2:

    def __init__(self, detector_id: Optional[str] = None, segmenter_id: Optional[str] = None):
        self.segmenter_id = segmenter_id
        self.detector_id = detector_id
        self.segmentor = None
        self.detector = None
        
        self.detector = self.initialise_detector(detector_id)
        print("initialised detector")
        
        if segmenter_id is not None:
            if segmenter_id.startswith("facebook/sam-"):
                self.segmentor = self.initialise_sam1(segmenter_id)
            elif segmenter_id.startswith("facebook/sam2-"):
                self.segmentor = self.initialise_sam2(segmenter_id)
            print("initialised segmentor")
        pass

    def initialise_detector(self,detector_id = None):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        detector_id = detector_id if detector_id is not None else "IDEA-Research/grounding-dino-tiny"
        object_detector = pipeline(model=detector_id, task="zero-shot-object-detection", device=device)

        return object_detector

    def detect(self,
        object_detector: Any,
        image: Image.Image,
        labels: List[str],
        threshold: float = 0.3,
    ) -> List[Dict[str, Any]]:
        """
        Use Grounding DINO to detect a set of labels in an image in a zero-shot fashion.
        """
        labels = [label if label.endswith(".") else label+"." for label in labels]
        results = object_detector(image,  candidate_labels=labels, threshold=threshold)
        results = [DetectionResult.from_dict(result) for result in results]
        return results

    def initialise_sam1(self,segmenter_id: Optional[str] = None):
        """
        Use Segment Anything (SAM) to generate masks given an image + a set of bounding boxes.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"  # Force CPU to avoid CUDA OOM
        segmenter_id = segmenter_id if segmenter_id is not None else "facebook/sam2-hiera-tiny" #"facebook/sam-vit-base"

        segmentator = AutoModelForMaskGeneration.from_pretrained(segmenter_id).to(device)
        processor = AutoProcessor.from_pretrained(segmenter_id)

        return((segmentator, processor))

    def segment_sam1(self,
        mask_segmentor_tuple: tuple,
        image: Image.Image,
        detection_results: List[Dict[str, Any]],
        polygon_refinement: bool = False,
        
    ) -> List[DetectionResult]:
        """
        Use Segment Anything (SAM) to generate masks given an image + a set of bounding boxes.
        """
        segmentator = mask_segmentor_tuple[0]
        processor = mask_segmentor_tuple[1]
        device = "cuda" if torch.cuda.is_available() else "cpu"  # Force CPU to avoid CUDA OOM
        boxes = get_boxes(detection_results)
        inputs = processor(images=image, input_boxes=boxes, return_tensors="pt").to(device)

        outputs = segmentator(**inputs)
        # print(f"outputs: {outputs} \n\n")
        masks = processor.post_process_masks(
            masks=outputs.pred_masks,
            original_sizes=inputs.original_sizes,
            reshaped_input_sizes=inputs.reshaped_input_sizes
        )[0]

        masks = refine_masks(masks, polygon_refinement)

        for detection_result, mask in zip(detection_results, masks):
            detection_result.mask = mask

        return detection_result

    def initialise_sam2(self,segmenter_id: Optional[str] = None):
        predictor = SAM2ImagePredictor.from_pretrained(segmenter_id)
        return predictor

    def segment_sam2(
        self,
        sam2_image_predictor: SAM2ImagePredictor,
        image: Image.Image,
        detection_results: List[Dict[str, Any]],
        polygon_refinement: bool = False,
    ) -> List[DetectionResult]:
        predictor = sam2_image_predictor
        predictor.set_image(image)
        labels_array = np.array([detection.label for detection in detection_results])
        boxes_array = np.array([detection.box.xyxy for detection in detection_results])
        masks = predictor.predict(point_labels=labels_array, box=boxes_array)[0][0]
        # masks = refine_masks(masks, polygon_refinement)
        for result, mask in zip(detection_results, masks):
            result.mask = mask
        print(f"type: {type(detection_results)}")
        return detection_results
    # def segment_nanosam()

    def grounded_segmentation(
        self,
        image: Union[Image.Image, str],
        labels: List[str],
        threshold: float = 0.3,
        polygon_refinement: bool = False,
    ) -> Tuple[np.ndarray, List[DetectionResult]]:
        if isinstance(image, str):
            image = load_image(image)
        if isinstance(image, np.ndarray):
            print("converting np array to PIL image")
            image = Image.fromarray(image)
        start_time = time.time_ns()
        
        detections = self.detect(self.detector,image, labels, threshold)
        end_time = time.time_ns()
        

        if self.segmenter_id.startswith("facebook/sam2-"):
            detections = self.segment_sam2(self.segmentor, image, detections, polygon_refinement)
        elif self.segmenter_id.startswith("facebook/sam-"):
            detections = self.segment_sam1(self.segmentor, image, detections, polygon_refinement)

        end_time2 = time.time_ns()

        print(f"Segmentation time for model {self.segmenter_id}: {(end_time2 - end_time) / 1_000_000} ms")
        print(f"Detection time for model {self.detector_id}: {(end_time - start_time) / 1_000_000} ms")
        return np.array(image), detections


def main():

    image_url = "/home/research/Downloads/Lake.jpg"
    labels = ["tree.","grass.","water."]
    threshold = 0.3

    detector_id = "IDEA-Research/grounding-dino-tiny"
    segmenter_id = "facebook/sam2-hiera-tiny" # facebook/sam-vit-base
    markerless = GDSA2(detector_id=detector_id, segmenter_id=segmenter_id)
    

    image_array, detections = markerless.grounded_segmentation(image_url, labels, threshold, polygon_refinement=True)

    print(f"type: {type(detections)}")

    annotate_and_save(image_array, detections)
        

    # plot_detections_plotly(image_array, detections)

if __name__ == "__main__":
    main()

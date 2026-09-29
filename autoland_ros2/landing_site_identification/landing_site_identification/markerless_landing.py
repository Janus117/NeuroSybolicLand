from landing_site_identification.models.optical_flow.multiframe_optical_flow import distance_transform_from_obstacles, make_visuals, pick_tiles, semantic_landable_and_obstacle_masks
from landing_site_identification.old_markerless_landing_node import roi_mean_flat
from onnxruntime.capi.onnxruntime_inference_collection import InferenceSession
from rclpy.impl.rcutils_logger import RcutilsLogger
from typing import Any
from landing_site_identification.scallop.neurosym import NeuroSymLand
from landing_site_identification.scallop.scallopneurosym import ScallopNeuroSymLand
from landing_site_identification.models.semantic_segmentation.onnx_semantic_seg import load_model, run_inference, generate_mask
from landing_site_identification.models.optical_flow.optical_flow import cov_flatness_from_frames, flatness_heatmap
from landing_site_identification.models.oneformer.oneformer import load_oneformer, oneformer_predict
from landing_site_identification.models.segment_anything.GDSA2 import GDSA2,annotate
from landing_site_identification.models.phi35.phi import Phi35Lander
import torch
from threading import Lock
import numpy as np

class MarkerlessLandingInternal():
    def __init__(self,config_:dict[str,float|str],logger:RcutilsLogger,image_buffer:int=10) -> None:
        """constructor

        Args:
            config_ (dict[str,float | str]): a dictonary of configuration values
            logger (RcutilsLogger): a ros logger to log msgs to
            image_buffer (int): the number of images to keep in the internal buffer
        """
        self.model = None
        self.model_type_:str = str(config_["model"])
        self.model_path_:str = str(config_["model_path"])
        self.images:list[np.ndarray] = []
        self.landable_semantics:list[str] = config_["landable_semantics"]
        self.obstacle_semantics:list[str] = config_["obstacle_semantics"]
        self.logger:RcutilsLogger = logger
        self.config_: dict[str, int | float | str] = config_

        self.buffer_size:int = image_buffer
        self.image_lock:Lock = Lock()
        self.neurosym: NeuroSymLand|ScallopNeuroSymLand|None = None
        self.neurosym_context:str = config_["context"]
        
    
    def load_model(self) -> None:
        """loads relevent models into memory based on the values provided in the config.

        Raises:
            RuntimeError: if you attempt to load a model that is unrecognised 
        """
        
        match self.model_type_:
            case 'unet'| 'segformer':
                self.model: InferenceSession = load_model(model_path=self.model_path_)
            case 'oneformer':
                self.model = load_oneformer(device=torch.device('cuda'),model_path=self.model_path_)
            case 'sam'|'sam2':
                detector:str = "IDEA-Research/grounding-dino-tiny"
                segmenter:str = "facebook/sam2-hiera-tiny"
                self.model = GDSA2(detector_id=detector,segmenter_id=segmenter)
            case 'llm':
                llm_model_path = "/media/yao/17c1bbfa-4cdf-4d43-967a-a3e86f29a8e71/phi3.5/gpu/gpu-int4-rtn-block-32"
                self.model = Phi35Lander(model_dir=llm_model_path)
            case _:
                self.logger.warn(message=f"model type {self.model_type_} not recognised")
                raise RuntimeError(f"model type {self.model_type_} not recognised")
            
                
        pass
    def add_image(self, image):
        """
        Add an image to the cyclic buffer, removing oldest image if buffer is full.
        
        Args:
            image: numpy array representing the image
        """
        # Add new image
        with self.image_lock:
            self.images.append(image)
            # Remove oldest image if buffer exceeds max size
            if len(self.images) > self.buffer_size:
                self.images.pop(0)  # Remove the oldest (first) image
        
        return
    
    def process_image_multiframe(self,logic_type) -> tuple[list,tuple,np.ndarray|None,np.ndarray|None]:
        """
        Dispatch multi-frame processing by strategy:
            - 'optical_flow' : flow CoV flatness + tile ranking (implemented)
            - 'neurosym'     : TODO (currently falls back to single-frame)
            - 'scallop'      : TODO (currently falls back to single-frame)
        Returns: (landing_regions, (decision_img, semantic_img, flatness_img))
        """
        match logic_type:
            case 'optical_flow':
                _,_,_,semantic_map =self.process_image()
                num_frames:int = 5
                landing_regions, visualization_images = self.multiframe_optical_flow(num_frames=num_frames,semantic_map=semantic_map)
                return landing_regions, visualization_images, None, semantic_map
            case 'llm':
                self.logger.info(message=f"method type {logic_type}, defaulting to single frame process")
                return self.process_image()
            case 'neurosym' | 'scallop':
                landing_regions,_,_,_=self.process_image()
                return self.candidate_selection(landing_regions=landing_regions)
            case _:
                self.logger.warn(message=f"unknown method {logic_type}, defaulting to single frame process")
                return self.process_image()
                
            
        return () 
    
    def process_image(self) -> tuple[list,tuple,np.ndarray|None,np.ndarray|None]:
        """Processes the most recent image

        Returns:
            tuple: a tuple of [landing regions, visualisation images, probability values and a semantic map], some values can be None depending on the process used.
            [landing_regions,visualization_images,prob,semantic_map]
        """
        landing_regions:list = []
        visualization_images:list = []
        prob = None
        semantic_map = None
        with self.image_lock: # obtain the lock before doing anything
            match self.model_type_:
                case 'unet'| 'segformer':
                    logits = run_inference(self.model, image=self.images[-1])
                    prob = np.max(softmax(logits, axis=1), axis=1).squeeze()
                    semantic_map = np.argmax(logits, axis=1).squeeze()
                case 'oneformer':
                    semantic_map, prob = oneformer_predict(self.model, self.images[-1], torch.device('cuda'))
                case 'sam' | 'sam2':
                    image_array , detections = self.model.grounded_segmentation(self.images[-1],self.obstacle_semantics+self.landable_semantics)  # ty:ignore[possibly-missing-attribute]
                    visualization_images = annotate(image_array, detections)
                case 'llm':
                    res:dict[str,Any] = self.model.infer(self.images[-1])  # ty:ignore[possibly-missing-attribute]
                    if res['decision'] == 'land':
                        landing_regions:list = [(res['center']['x'], res['center']['y'], 50, 50)]
                    else:
                        landing_regions = []
                    
        return landing_regions,tuple(visualization_images),prob,semantic_map

    def process_fol(self,semantic_map,scallop_logic=True,prob=None) -> tuple[list[list],tuple[np.ndarray,np.ndarray,np.ndarray]]:
        """_summary_

        Args:
            semantic_map (_type_): semantic map from process_image
            scallop (bool, optional): Whether to use Scallop logic or regular NeuroSymLand. Defaults to True.
            prob (_type_, optional): Probablistic Values from process_image function. Defaults to None.

        Returns:
            tuple[list[list],list[np.ndarray]]: a tuple containing a list of landing regions and a list of visualisation images generated by the process.
        """
        landing_regions:list = []
        visualization_images:list = []
        if scallop_logic is True and type(self.neurosym) is not ScallopNeuroSymLand:
            self.neurosym = ScallopNeuroSymLand(context=self.neurosym_context,params=self.config_)
        if scallop_logic is False and type(self.neurosym) is not NeuroSymLand:
            self.neurosym = NeuroSymLand(context=self.neurosym_context,params=self.config_)
            
        
        if self.model_type_ in ['unet', 'segformer', 'oneformer']:
            assert self.neurosym is not None
            with self.image_lock:
                landing_regions, visualization_images = self.neurosym.run(self.images[-1],semantic_map,prob=prob)  # ty:ignore[unknown-argument]
        else:
            raise self.logger.warn(message=f"attempted to generate scenegraph on model: {self.model_type_}")
        
        return landing_regions, visualization_images

    def multiframe_optical_flow(self,num_frames,semantic_map)-> tuple[list[tuple],tuple[np.ndarray,np.ndarray,np.ndarray]]:
        """determine landing regions by observing flatness of regions using optical flow
        Args:
            num_frames (_type_): number of frames to use in optical flow
            semantic_map (): semantic map from the process_frame function 
        """
        # 1) Optical flow CoV -> Flatness confidence [0,1]
        with self.image_lock:
            _, flat_conf ,_= cov_flatness_from_frames(frames=self.images[-num_frames:],downscale=0.5,use_cuda=True,min_motion_thresh=2.0)
        # 2) Landable/Obstacle masks and distance transform
        landable_mask,obstacle_mask= semantic_landable_and_obstacle_masks(
            semantic_map=semantic_map,
            land_semantic_ids=self.config_["landable_semantics_idx"],
            obst_semantic_ids=self.config_["obstacle_semantics_idx"])
        
        dist_map = distance_transform_from_obstacles(obstacle_mask)
        # 3) Score and pick tiles
        score_map = flat_conf * landable_mask.astype(np.float32)
        candidates = pick_tiles(score_map, flat_conf, dist_map, landable_mask,
                                tile_height=int(self.config_["tile_height"]),
                                tile_width=int(self.config_["tile_width"]),
                                stride=int(self.config_.get("stride", 16)),
                                score_weights=tuple(self.config_["score_weights"]),  # ty:ignore[invalid-argument-type]
                                topk_candidates=int(self.config_.get("topk_candidates", 5)))
        # 4) visuals
        with self.image_lock:
            decision_img, semantic_img, flatness_img = make_visuals(self.images[-1], semantic_map, flat_conf, candidates)
        landing_regions = [(rect, s, fs, ods, cds) for (rect, s, fs, ods, cds) in candidates]
        
        return landing_regions, (decision_img, semantic_img, flatness_img)
    
    def candidate_selection(self,landing_regions:list)-> list:
        """removes candidates from the landing_regions that don't meet the flatness standard
        Args:
            landing_regions (list): A list of possible landing regions
        Returns:
            list: a list of valid landing regions, i 
        """
        with self.image_lock:
            _, flat_conf, is_valid = cov_flatness_from_frames(self.images,downscale=0.5,use_cuda=True,min_motion_thresh=2.0)
        flat_conf: np.ndarray
        is_valid: bool
        H, W = flat_conf.shape[:2]
        self.logger.info(message=f"[FOL] top-1 is_valid={is_valid}")
        if not is_valid:
            return landing_regions
        while landing_regions:
            rect = landing_regions[0][0]
            mean_flat = roi_mean_flat(rect,H,W,flat_conf)
            self.logger.info(message=f"[FOL] top-1 flat_conf={mean_flat:.3f} thr={self.config_['flow_region_flay_thresh']} bbox={rect}")
            if mean_flat >= self.config_["flow_region_flay_thresh"]:
                return landing_regions
            else:
                landing_regions.pop(0)
        self.logger.warn(message="All candidates rejected by flow flatness theshold")
        return []
    
                
        
        
        

def softmax(x, axis=1):
    e_x:float = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

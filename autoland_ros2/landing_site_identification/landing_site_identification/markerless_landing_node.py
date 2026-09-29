#! /usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
import numpy as np
import os
import sys
import time
from landing_site_identification.neurosym import NeuroSymLand
from landing_site_identification.scallopneurosym import ScallopNeuroSymLand, PerfLogger
from landing_site_identification.onnx_semantic_seg import load_model, run_inference, generate_mask
from landing_site_identification.optical_flow import cov_flatness_from_frames, flatness_heatmap
import torch
import tf2_ros
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from geometry_msgs.msg import PoseStamped, Pose
from diagnostic_msgs.msg import DiagnosticArray
from autoland_interfaces.srv import MarkerlessLanding
from autoland_interfaces.msg import DetectionResult
import yaml
from rclpy.qos import qos_profile_sensor_data
from collections import deque
import threading
# from landing_site_identification.phi import Phi35Lander
import uuid
import pandas as pd
import traceback
from vision_msgs.msg import BoundingBox2D
import cProfile
import pstats
import io
from setproctitle import setproctitle


import csv
from pathlib import Path
import cProfile
import pstats

def profile_call_to_csv(fn, *args, csv_path="run_profile_top.csv",
                        frame_id=0, top_n=20, sort_by="cumulative", **kwargs):
    pr = cProfile.Profile()
    pr.enable()
    out = fn(*args, **kwargs)
    pr.disable()

    stats = pstats.Stats(pr)
    stats.sort_stats("cumulative" if sort_by != "tottime" else "tottime")

    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    file_exists = Path(csv_path).exists()

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_id",
                "func",
                "ncalls",
                "tottime_s",
                "cumtime_s",
            ],
        )
        if not file_exists:
            writer.writeheader()

        for i, func in enumerate(stats.fcn_list[:top_n]):
            cc, nc, tt, ct, callers = stats.stats[func]
            filename, line, funcname = func
            writer.writerow({
                "frame_id": frame_id,
                "func": f"{funcname} ({filename}:{line})",
                "ncalls": nc,
                "tottime_s": tt,
                "cumtime_s": ct,
            })

    return out


def quaternion_to_rotation_matrix(q):
    qw, qx, qy, qz = q
    R = np.zeros((3, 3))
    R[0, 0] = 1 - 2 * qy ** 2 - 2 * qz ** 2
    R[0, 1] = 2 * qx * qy - 2 * qw * qz
    R[0, 2] = 2 * qx * qz + 2 * qw * qy
    R[1, 0] = 2 * qx * qy + 2 * qw * qz
    R[1, 1] = 1 - 2 * qx ** 2 - 2 * qz ** 2
    R[1, 2] = 2 * qy * qz - 2 * qw * qx
    R[2, 0] = 2 * qx * qz - 2 * qw * qy
    R[2, 1] = 2 * qy * qz + 2 * qw * qx
    R[2, 2] = 1 - 2 * qx ** 2 - 2 * qy ** 2
    return R


def roi_mean_flat(rect, H, W, flat_conf):
    x, y, w, h = map(int, rect)
    x1 = max(0, min(W, x))
    y1 = max(0, min(H, y))
    x2 = max(0, min(W, x + w))
    y2 = max(0, min(H, y + h))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = flat_conf[y1:y2, x1:x2]
    return float(roi.mean()) if roi.size else 0.0


def profile_function(func):
    """Decorator to profile a specific function."""

    def wrapper(*args, **kwargs):
        profiler = cProfile.Profile()
        profiler.enable()
        result = func(*args, **kwargs)
        profiler.disable()

        # Save the profiling results to a file
        with open(f"{func.__name__}_profile.prof", "w") as f:
            stats = pstats.Stats(profiler, stream=f)
            stats.strip_dirs().sort_stats('cumulative').print_stats()

        return result

    return wrapper


def transformation_matrix(R, t):
    T = np.identity(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def pixel_to_coord(x, y, d, T, K):
    # 1) back-project pixel to camera frame
    uv1 = np.linalg.inv(K).dot([x, y, 1.0]) * d
    X, Y, Z = uv1[0], uv1[1], d
    # 2) to homogeneous
    P_camera = np.array([X, Y, Z, 1.0]).reshape(4, 1)
    # 3) camera->world
    P_world = np.matmul(T, P_camera)
    coord = [float(P_world[0][0]), float(P_world[1][0]), float(P_world[2][0])]
    return coord


def softmax(x, axis=1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


class MarkerlessLandingNode(Node):
    def __init__(self, single_shot=True):
        super().__init__('markerless_landing_node')

        self.declare_parameter(
            'config_file',
            os.path.join(get_package_share_directory('landing_site_identification'), 'config', 'params_hil.yaml')
        )
        config_file = self.get_parameter('config_file').value
        if not os.path.exists(config_file):
            self.get_logger().error(f"Config file not found at {config_file}")
            raise FileNotFoundError(f"Config file not found at {config_file}")
        self.config = self.load_config(config_file)

        # Model defaults
        if self.config['model'] == 'unet':
            default_model_path = os.path.join(get_package_share_directory('landing_site_identification'), 'config',
                                              'unet-mobilenet_v2_quantized.onnx')
        elif self.config['model'] == 'segformer':
            default_model_path = os.path.join(get_package_share_directory('landing_site_identification'), 'config',
                                              'segformer_b0_512_int8_qdq.onnx')
        elif self.config['model'] == 'oneformer':
            from landing_site_identification.oneformer import load_oneformer, oneformer_predict  # noqa: F401
            default_model_path = os.path.join(get_package_share_directory('landing_site_identification'), 'config',
                                              'fine_tuned_model')
        else:
            default_model_path = ''

        test_only = self.config['test_only']
        self.declare_parameter('test_only', test_only)

        llm_model_path = "/media/yao/17c1bbfa-4cdf-4d43-967a-a3e86f29a8e71/phi3.5/gpu/gpu-int4-rtn-block-32"
        self.declare_parameter('llm_model_path', llm_model_path)
        # General params
        self.declare_parameter('model_path', default_model_path)
        self.declare_parameter('context', 'delivery')
        self.declare_parameter('tile_height', 50)
        self.declare_parameter('tile_width', 50)
        self.declare_parameter('stride', 10)
        self.declare_parameter('flatness_method', 'sobel')

        self.llm_model_path = self.get_parameter('llm_model_path').get_parameter_value().string_value
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.context_value = self.get_parameter('context').get_parameter_value().string_value
        self.tile_height = self.get_parameter('tile_height').get_parameter_value().integer_value
        self.tile_width = self.get_parameter('tile_width').get_parameter_value().integer_value
        self.stride = self.get_parameter('stride').get_parameter_value().integer_value
        self.flatness_method = self.get_parameter('flatness_method').get_parameter_value().string_value

        self.test_only = self.get_parameter('test_only').get_parameter_value().bool_value
        self.single_shot = single_shot

        # Publishers (latched)
        qos_profile_latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST
        )
        self.decision_pub = self.create_publisher(Image, self.config['output_decision_topic'], qos_profile_latched)
        self.semantic_pub = self.create_publisher(Image, self.config['output_semantic_topic'], qos_profile_latched)
        self.flatness_pub = self.create_publisher(Image, self.config['output_flatness_topic'], qos_profile_latched)
        self.logging_pub = self.create_publisher(DetectionResult, self.config['output_logging_topic'],
                                                 qos_profile_latched)

        # Latest input, service flag, frame buffer
        self.latest_image = None
        self.latest_image_name = None
        self.latest_timestamp = None
        self.service_currently_processing = False

        # --- Multi-frame / optical flow params ---
        self.declare_parameter('use_multi_frame', True)
        self.declare_parameter('multi_frame_window', 5)
        self.declare_parameter('tile_score_threshold', 0.30)
        self.declare_parameter('topk_candidates', 5)
        self.declare_parameter('score_weights', [0.4, 0.4, 0.2])
        self.declare_parameter('flow_debug_save', False)
        self.declare_parameter('flow_region_flat_thresh', 0.5)

        self.flow_region_flat_thresh = self.get_parameter('flow_region_flat_thresh').get_parameter_value().double_value
        self.use_multi_frame = self.get_parameter('use_multi_frame').get_parameter_value().bool_value
        self.multi_frame_window = self.get_parameter('multi_frame_window').get_parameter_value().integer_value
        self.tile_score_threshold = self.get_parameter('tile_score_threshold').get_parameter_value().double_value
        self.topk_candidates = self.get_parameter('topk_candidates').get_parameter_value().integer_value
        self.score_weights = [float(x) for x in
                              self.get_parameter('score_weights').get_parameter_value().double_array_value]
        self.flow_debug_save = self.get_parameter('flow_debug_save').get_parameter_value().bool_value

        self.buffer_lock = threading.Lock()
        # Ensure buffer large enough for multiframe window (+ some headroom)
        default_buf = int(self.config.get('frame_buffer_size', 10))
        self.frame_buffer = deque(maxlen=max(default_buf, self.multi_frame_window + 2))  # (stamp, RGB)

        # Service
        self.landing_service = self.create_service(
            MarkerlessLanding,
            self.config['output_service'],
            self.landing_service_callback
        )

        # Diagnostics subscriber
        self.diagnostic_sub = self.create_subscription(
            DiagnosticArray,
            self.config['input_diagnostic_topic'],
            self.diagnostic_callback,
            10,
        )
        self.diagnostic_data = DiagnosticArray()
        params = {
            'IMG_SIZE_X': self.config['img_size_x'],
            'IMG_SIZE_Y': self.config['img_size_y'],
            'PIXEL_RESOLUTION': self.config['pixel_resolution'],
            'AREA_THRESHOLD': self.config['area_threshold'],
            'LANDABLE_SEMANTICS': self.config['landable_semantics'],
            'OBSTACLE_SEMANTICS': self.config['obstacle_semantics']
        }

        # Initialize logic modules
        if not self.model_path:
            if self.config['model'] in ['unet', 'segformer', 'oneformer']:
                self.get_logger().error("Model path not specified. Please set the model_path parameter.")
                raise RuntimeError("Model path not specified")

        self.get_logger().warn(
            f"Initializing NeuroSymLand with model: {self.config['model']} at {self.model_path}"
        )
        self.neurosym = NeuroSymLand(context=self.context_value, params=params)
        self.scallopneurosym = ScallopNeuroSymLand(context=self.context_value, params=params)
        # self.llm_model = Phi35Lander(model_dir=self.llm_model_path)

        if self.config['model'] in ['unet', 'segformer']:
            self.semantic_model = load_model(self.model_path)
        elif self.config['model'] == 'oneformer':
            from landing_site_identification.oneformer import load_oneformer  # noqa: F401
            self.semantic_model = load_oneformer(torch.device('cuda'), self.model_path)
        elif self.config['model'] == 'sam':
            detector = "IDEA-Research/grounding-dino-tiny"
            segmenter = "facebook/sam2-hiera-tiny"
            from landing_site_identification.GDSA2 import GDSA2
            self.semantic_model = GDSA2(detector, segmenter)
        elif self.config['model'] == 'sam2':
            detector = "IDEA-Research/grounding-dino-tiny"
            segmenter = "facebook/sam2-hiera-tiny"
            from landing_site_identification.GDSA2 import GDSA2
            self.semantic_model = GDSA2(detector, segmenter)

        # CV bridge & subscription
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(
            Image, self.config['input_image_topic'], self.image_callback,
            # 10
            qos_profile_sensor_data
        )

        # Camera intrinsics & TF
        self.camera_intrinsics = np.array([[320, 0.0, 320.0],
                                           [0.0, 320, 240.0],
                                           [0.0, 0.0, 1.0]])
        self.drone_height = 0.0
        self.drone_pose = None
        self.landing_result = None
        self.camera_frame = self.config['camera_frame']
        self.world_frame = self.config['world_frame']
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.get_logger().warn("Markerless landing node initialized with service")

    # ---------------------- ROS plumbing ----------------------

    def diagnostic_callback(self, msg):
        self.diagnostic_data = msg

    def image_callback(self, msg):
        """Store a copy in RGB and push into the ring buffer."""
        try:
            # bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            # rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = self.bridge.imgmsg_to_cv2(msg)
            self.latest_image = rgb
            self.latest_timestamp = msg.header.stamp
            with self.buffer_lock:
                self.frame_buffer.append((msg.header.stamp, rgb.copy()))
        except CvBridgeError as e:
            self.get_logger().error(f"CV Bridge error: {e}")
        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")

    # ---------------------- Geometry utils ----------------------

    def convert_best_region_to_world_frame(self, camera_pose, best_region, drone_height):
        t = [camera_pose.pose.position.x, camera_pose.pose.position.y, camera_pose.pose.position.z]
        orientation = [camera_pose.pose.orientation.w,
                       camera_pose.pose.orientation.x,
                       camera_pose.pose.orientation.y,
                       camera_pose.pose.orientation.z]
        R = quaternion_to_rotation_matrix(orientation)
        T_camera_to_world = transformation_matrix(R, t)

        center_x = best_region[0] + best_region[2] / 2.0
        center_y = best_region[1] + best_region[3] / 2.0

        self.get_logger().info(f"Best region: {best_region} | center=({center_x:.1f},{center_y:.1f})")

        coord = pixel_to_coord(center_x, center_y, drone_height, T_camera_to_world, self.camera_intrinsics)
        return coord

    def get_cam_pose(self, specific_time_sec=0.0):
        try:
            query_time = rclpy.time.Time(seconds=specific_time_sec) if specific_time_sec != 0.0 else rclpy.time.Time()
            transform_stamped = self.tf_buffer.lookup_transform(self.world_frame, self.camera_frame, query_time)
        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().warn(f"Failed to get camera pose: {e}")
            return None

        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = self.world_frame
        pose_msg.pose.position.x = transform_stamped.transform.translation.x
        pose_msg.pose.position.y = transform_stamped.transform.translation.y
        pose_msg.pose.position.z = transform_stamped.transform.translation.z
        pose_msg.pose.orientation.x = transform_stamped.transform.rotation.x
        pose_msg.pose.orientation.y = transform_stamped.transform.rotation.y
        pose_msg.pose.orientation.z = transform_stamped.transform.rotation.z
        pose_msg.pose.orientation.w = transform_stamped.transform.rotation.w
        return pose_msg

    # ---------------------- Single-frame path (unchanged) ----------------------

    def process_image(self, cv_image, logic_type='scallop'):
        landing_regions = None
        visualization_images = None
        start_time = time.time_ns()
        prob = None
        semantic_map = None
        if self.single_shot and self.landing_result is not None:
            return  # already processed in single-shot

        self.get_logger().info(f"using model {self.config['model']} with logic type: {logic_type}")

        if self.config['model'] in ['unet', 'segformer']:
            perf=PerfLogger(True, 'segformer.csv')
            with perf.span(name="segformer"):
                logits = run_inference(self.semantic_model, cv_image)
                prob = np.max(softmax(logits, axis=1), axis=1).squeeze()
                semantic_map = np.argmax(logits, axis=1).squeeze()
            perf.append_csv_row()
        elif logic_type == 'llm':
            res = self.llm_model.infer(cv_image)
            self.get_logger().info(f"Decision: {res['decision']}, confidence: {res['confidence']}, "
                                   f"reasons: {res['reasons']}, violations: {res['violations']},"
                                   f" description: {res['description']}")
            if res['decision'] == 'land':
                landing_regions = [(res['center']['x'], res['center']['y'], 50, 50)]
            else:
                landing_regions = []
        elif self.config['model'] == 'oneformer':
            from landing_site_identification.oneformer import oneformer_predict
            semantic_map, prob = oneformer_predict(self.semantic_model, cv_image, torch.device('cuda'))

        elif self.config['model'] in ['sam', 'sam2']:
            image_array, detections = self.semantic_model.grounded_segmentation(
                cv_image, ["car.", "tree.", "water.", "road.", "grass.", "house."], 0.3
            )
            self.get_logger().info(f"Detections: {detections}")
            from landing_site_identification.GDSA2 import annotate
            visualization_images = annotate(image_array, detections)

        if self.config['model'] in ['unet', 'segformer', 'oneformer']:
            if logic_type == 'scallop':
                # landing_regions, visualization_images = self.scallopneurosym.run(
                #     cv_image,
                #     semantic_map,
                #     prob,
                #     tile_height=self.tile_height,
                #     tile_width=self.tile_width,
                #     flatness_method=self.flatness_method,
                #     stride=self.stride
                # )
                self.frame_id = getattr(self, "frame_id", 0) + 1

                out = profile_call_to_csv(
                    self.scallopneurosym.run,
                    cv_image, semantic_map, prob,
                    tile_height=self.tile_height, tile_width=self.tile_width,
                    flatness_method=self.flatness_method, stride=self.stride,
                    csv_path="scallop_run_top.csv",
                    frame_id=self.frame_id,
                    top_n=50,
                    sort_by="cumulative"
                )
                landing_regions, visualization_images = out
            elif logic_type == 'rulefree':
                landing_regions, visualization_images = self.scallopneurosym.run(
                    cv_image,
                    semantic_map,
                    prob,
                    tile_height=self.tile_height,
                    tile_width=self.tile_width,
                    flatness_method=self.flatness_method,
                    stride=self.stride,
                    rule_flag=False
                )
            else:
                landing_regions, visualization_images = self.neurosym.run(
                    cv_image,
                    semantic_map,
                    tile_height=self.tile_height,
                    tile_width=self.tile_width,
                    flatness_method=self.flatness_method,
                    stride=self.stride
                )
        end_time = time.time_ns()
        self.get_logger().info(f"Image processing time: {(end_time - start_time) / 1e6:.2f} ms")
        # Publish logging
        if self.logging_pub:
            detection_result = DetectionResult()
            detection_result.model_name = self.config['model']
            detection_result.header.stamp = self.get_clock().now().to_msg()
            detection_result.raw_image = self.convert_image_to_msg(cv_image)
            if visualization_images is not None:
                if isinstance(visualization_images, (tuple, list)):
                    for img in visualization_images:
                        detection_result.mask_images.append(self.convert_image_to_msg(img))
                else:
                    detection_result.mask_images.append(self.convert_image_to_msg(visualization_images))
            detection_result.inference_time_ms = (end_time - start_time) / 1e6
            detection_result.jtop_info = self.diagnostic_data
            detection_result.detected_objects = []
            # if landing_regions is not None:
            # for region in landing_regions:
            #     box = BoundingBox2D()
            #     box.center.position.x = float(region.window_rect[0] + region.window_rect[2] / 2.0)
            #     box.center.position.y = float(region.window_rect[1] + region.window_rect[3] / 2.0)
            #     box.size_x = float(abs(region.window_rect[2]-region.window_rect[0]))
            #     box.size_y = float(abs(region.window_rect[3]-region.window_rect[1]))
            #     detection_result.detected_objects.append(box)
            self.get_logger().warn("Publishing logging information")
            self.logging_pub.publish(detection_result)

        return (landing_regions, visualization_images, end_time - start_time)

    def _segment_last_frame(self, last_rgb):
        """Run your semantic model on the most recent RGB frame. Returns (semantic_map[int32], prob[float32])."""
        if self.config['model'] in ['unet', 'segformer']:
            logits = run_inference(self.semantic_model, last_rgb)
            prob = np.max(softmax(logits, axis=1), axis=1).squeeze().astype(np.float32)
            semantic_map = np.argmax(logits, axis=1).squeeze().astype(np.int32)
            return semantic_map, prob
        elif self.config['model'] == 'oneformer':
            from landing_site_identification.oneformer import oneformer_predict
            semantic_map, prob = oneformer_predict(self.semantic_model, last_rgb, torch.device('cuda'))
            return semantic_map.astype(np.int32), prob.astype(np.float32)
        else:
            raise RuntimeError("Multi-frame mode requires a semantic model: unet/segformer/oneformer.")

    # ---------------------- Multi-frame path (new) ----------------------

    def _semantic_landable_and_obstacle_masks(self, semantic_map):
        landable_ids = set(self.config['landable_semantics_idx'])
        obstacle_ids = set(self.config['obstacle_semantics_idx'])
        landable_mask = np.isin(semantic_map, list(landable_ids)).astype(np.uint8)
        obstacle_mask = np.isin(semantic_map, list(obstacle_ids)).astype(np.uint8)
        return landable_mask, obstacle_mask

    def _distance_transform_from_obstacles(self, obstacle_mask):
        free = (1 - obstacle_mask).astype(np.uint8) * 255
        dist = cv2.distanceTransform(free, cv2.DIST_L2, 3)
        if dist.max() > 1e-6:
            dist = dist / dist.max()
        return dist.astype(np.float32)

    def _center_bias_score(self, H, W, cx, cy):
        nx = (cx - W * 0.5) / (W * 0.5)
        ny = (cy - H * 0.5) / (H * 0.5)
        d = np.sqrt(nx * nx + ny * ny)
        return float(np.clip(1.0 - d, 0.0, 1.0))  # 1 is best (center)

    def _pick_tiles(self, score_map, flat_conf, dist_map, landable_mask):
        H, W = score_map.shape[:2]
        th, tw, st = self.tile_height, self.tile_width, self.stride
        w_flat, w_obs, w_ctr = self.score_weights

        candidates = []
        for y in range(0, max(1, H - th + 1), st):
            for x in range(0, max(1, W - tw + 1), st):
                tile_flat = flat_conf[y:y + th, x:x + tw]
                tile_land = landable_mask[y:y + th, x:x + tw]
                tile_dist = dist_map[y:y + th, x:x + tw]
                if tile_flat.size == 0:
                    continue
                flat_score = float(tile_flat.mean())
                land_ratio = float(tile_land.mean())
                obs_dist = float(tile_dist.mean())
                cx, cy = x + tw / 2.0, y + th / 2.0
                ctr_score = self._center_bias_score(H, W, cx, cy)
                combined = land_ratio * (w_flat * flat_score + w_obs * obs_dist + w_ctr * ctr_score)
                if combined >= self.tile_score_threshold:
                    candidates.append(((x, y, tw, th), combined, flat_score, obs_dist, ctr_score))

        candidates.sort(key=lambda t: t[1], reverse=True)
        return candidates[: self.topk_candidates]

    def _make_visuals(self, base_rgb, semantic_map, flat_conf, candidates):
        flat_vis = flatness_heatmap(flat_conf)  # BGR heatmap
        # semantic color map
        try:
            sem_vis = generate_mask(semantic_map).astype(np.uint8)
        except Exception:
            uniq = np.unique(semantic_map)
            lut = np.zeros((256, 3), np.uint8)
            rng = np.random.default_rng(0)
            lut[uniq] = rng.integers(0, 255, (len(uniq), 3))
            sem_vis = lut[semantic_map]

        bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(bgr, 0.6, flat_vis, 0.4, 0)

        for i, (rect, score, fs, ods, cds) in enumerate(candidates):
            x, y, w, h = map(int, rect)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"{i + 1}: {score:.2f} (F{fs:.2f}, O{ods:.2f}, C{cds:.2f})"
            cv2.putText(overlay, label, (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1,
                        cv2.LINE_AA)

        return overlay, sem_vis, flat_vis

    def _multiframe_optical_flow(self, frames_rgb):
        """
        Strategy: optical_flow
        Uses N frames → flow CoV flatness on last frame → tile ranking.
        Returns (landing_regions, (decision, semantic, flatness), latency_ns)
        """
        t0 = time.time_ns()
        last_rgb = frames_rgb[-1]

        # 1) Segment last frame
        semantic_map, prob = self._segment_last_frame(last_rgb)

        # 2) Optical flow CoV -> flatness confidence [0,1]
        cov, flat_conf, is_valid = cov_flatness_from_frames(
            frames_rgb,
            downscale=0.5,
            use_cuda=True,
            min_motion_thresh=2.0
        )

        # 3) Landable/obstacle masks & distance transform
        landable_mask, obstacle_mask = self._semantic_landable_and_obstacle_masks(semantic_map)
        dist_map = self._distance_transform_from_obstacles(obstacle_mask)

        # 4) Score and pick tiles
        score_map = flat_conf * landable_mask.astype(np.float32)
        candidates = self._pick_tiles(score_map, flat_conf, dist_map, landable_mask)

        # 5) Visuals
        decision_img, semantic_img, flatness_img = self._make_visuals(last_rgb, semantic_map, flat_conf, candidates)
        landing_regions = [(rect, s, fs, ods, cds) for (rect, s, fs, ods, cds) in candidates]

        t1 = time.time_ns()

        if self.flow_debug_save:
            os.makedirs("visualization_outputs", exist_ok=True)
            now_ns = self.get_clock().now().nanoseconds
            cv2.imwrite(f"visualization_outputs/frame0_{now_ns}.png", frames_rgb[0])
            cv2.imwrite(f"visualization_outputs/frame-1_{now_ns}.png", frames_rgb[-1])
            cv2.imwrite(f"visualization_outputs/multiframe_decision_{now_ns}.png", decision_img)
            cv2.imwrite(f"visualization_outputs/multiframe_semantic_{now_ns}.png", semantic_img)
            cv2.imwrite(f"visualization_outputs/multiframe_flatness_{now_ns}.png", flatness_img)

        return landing_regions, (decision_img, semantic_img, flatness_img), (t1 - t0)

    def _multiframe_fol(self, frames_rgb, logic_type):

        last_rgb = frames_rgb[-1]


        landing_regions, visualization_images, time_dur = self.process_image(last_rgb, logic_type)
        if not landing_regions:
            return [], visualization_images, time_dur
        cov, flat_conf, is_valid = cov_flatness_from_frames(
            frames_rgb,
            downscale=0.5,
            use_cuda=True,
            min_motion_thresh=2.0
        )

        H, W = flat_conf.shape[:2]
        self.get_logger().info(
            f"[FOL] top-1 is_valid={is_valid}")
        if not is_valid:
            return landing_regions, visualization_images, time_dur
        while is_valid and landing_regions:
            rect = landing_regions[0][0]
            mean_flat = roi_mean_flat(rect, H, W, flat_conf)
            self.get_logger().info(
                f"[FOL] top-1 flat_conf={mean_flat:.3f} thr={self.flow_region_flat_thresh} bbox={rect}")

            if mean_flat >= self.flow_region_flat_thresh:
                return landing_regions, visualization_images, time_dur
            else:
                landing_regions.pop(0)

        self.get_logger().warn("All candidates rejected by flow flatness threshold.")
        return [], visualization_images, time_dur

    def process_image_multiframe(self, logic_type):
        """
        Dispatch multi-frame processing by strategy:
          - 'optical_flow' : flow CoV flatness + tile ranking (implemented)
          - 'neurosym'     : TODO (currently falls back to single-frame)
          - 'scallop'      : TODO (currently falls back to single-frame)
        Returns: (landing_regions, (decision_img, semantic_img, flatness_img), latency_ns)
        """
        with self.buffer_lock:
            if len(self.frame_buffer) < max(2, self.multi_frame_window):
                raise RuntimeError(f"Need at least {self.multi_frame_window} frames; have {len(self.frame_buffer)}")
            frames_rgb = [f for _, f in list(self.frame_buffer)[-self.multi_frame_window:]]

        method = logic_type
        if method == 'optical_flow':
            return self._multiframe_optical_flow(frames_rgb)
        elif method == 'llm':
            return self.process_image(frames_rgb[-1], method)
        elif method in ['neurosym', 'scallop','rulefree']:
            return self._multiframe_fol(frames_rgb, method)
        else:
            self.get_logger().warn(
                f"Unknown method '{method}', using defaulting to single frame process.")
            return self._process_image(frames_rgb[-1], method)

    # ---------------------- Service ----------------------
    # @profile_function
    def landing_service_callback(self, request, response):
        """Service callback for markerless landing detection"""
        start_time:float = time.time()
        self.get_logger().info("Landing detection service called")
        response.success = False
        response.landing_site_found = False
        response.confidence_score = 0.0
        

        try:
            if self.latest_image is None:
                self.service_currently_processing = False
                response.message = "No image available for processing"
                return response
            if request.logic_type == "take_shot":
                os.makedirs("visualization_outputs", exist_ok=True)
                file_name = uuid.uuid4().hex[:8]
                self.latest_image_name = f"{file_name}.png"
                cv2.imwrite(f"visualization_outputs/{file_name}.png", self.latest_image)
                self.get_logger().info(f"Take the shot {self.latest_image_name}")
                return response

            self.service_currently_processing = True
            self.get_logger().info("Processing latest image for landing site detection")

            # if self.config['model'] in ['sam', 'sam2']:
            #     response.message = "Landing site detection not supported for SAM/SAM2 model"
            #     return response

            # Branch: multi-frame vs single
            start_time:float = time.time()
            if self.use_multi_frame:
                try:
                    landing_regions, visualization_images, _ = self.process_image_multiframe(
                        logic_type=request.logic_type)
                except Exception as e:
                    import traceback
                    tb = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
                    print(tb, file=sys.stderr, flush=True)
                    self.get_logger().warn(f"Multi-frame path failed: {e}; falling back to single-frame.")
                    landing_regions, visualization_images, _ = self.process_image(self.latest_image,
                                                                                  logic_type=request.logic_type)
            else:
                landing_regions, visualization_images, _ = self.process_image(self.latest_image,
                                                                              logic_type=request.logic_type)
                
            response.time_used = time.time() - start_time # calculate the time taken directly afterwards to reduce the impact of other elements.
            if visualization_images is not None:
                decision_image, semantic_image, flatness_image = visualization_images
                self.publish_image(self.decision_pub, decision_image, None)
                self.publish_image(self.semantic_pub, semantic_image, None)

            if self.test_only:
                csv_path = "experiment_result.csv"
                if landing_regions:
                    landing_rect = landing_regions[0][0]
                    x, y, w, h = landing_rect
                    rows = [{"x": x, "y": y,
                             "is_existed": True,
                             "file_name": self.latest_image_name,
                             "method": request.logic_type,
                             }]
                else:
                    rows = [{"x": 0, "y": 0,
                             "is_existed": False,
                             "file_name": self.latest_image_name,
                             "method": request.logic_type,
                             }]
                df = pd.DataFrame(rows)
                write_header = not os.path.exists(csv_path)
                df.to_csv(csv_path, mode="a", header=write_header, index=False)

            if request.log_only:
                self.get_logger().info("Logging only mode activated")
                response.message = "Logging only mode activated"
                return response

            if not landing_regions:
                response.message = "No safe landing sites found"
                return response

            best_region, best_score, flatness_score, obstacle_distance_score, drone_distance_score = landing_regions[0]
            camera_pose = self.get_cam_pose()
            if camera_pose is None:
                response.message = "Failed to get camera pose"
                return response

            pose_result = self.convert_best_region_to_world_frame(
                camera_pose, best_region, camera_pose.pose.position.z
            )

            response.landing_pose.position.x = float(pose_result[0])
            response.landing_pose.position.y = float(pose_result[1])
            response.landing_pose.position.z = 0.0
            response.landing_pose.orientation.w = 1.0

            response.success = True
            response.message = f"Landing site detected with score: {best_score:.2f}"
            response.landing_site_found = True
            response.confidence_score = float(best_score)

            self.get_logger().info(
                f"Service: Landing position ({pose_result[0]:.2f}, {pose_result[1]:.2f}) | score={best_score:.2f}"
            )

        except Exception as e:
            self.get_logger().error(f"Service processing error: {e}")
            traceback.print_exc()
            response.success = False
            response.message = f"Processing error: {str(e)}"
            response.landing_site_found = False
            response.confidence_score = 0.0
        finally:
            self.service_currently_processing = False
        
        return response

    # ---------------------- Helpers ----------------------

    def publish_image(self, publisher, image, timestamp):
        ros_image = self.convert_image_to_msg(image)
        if ros_image is not None:
            publisher.publish(ros_image)

    def convert_image_to_msg(self, image):
        try:
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            ros_image = self.bridge.cv2_to_imgmsg(image, "bgr8")
            return ros_image
        except CvBridgeError as e:
            self.get_logger().error(f"Error converting image: {e}")

    def load_config(self, config_path):
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)


def main(args=None):
    setproctitle("markerless_LAND")
    rclpy.init(args=args)
    single_shot_arg = False
    try:
        node = MarkerlessLandingNode(single_shot=single_shot_arg)
        rclpy.spin(node)
    except KeyboardInterrupt:
        if 'node' in locals() and node:
            node.get_logger().info('Keyboard interrupt, shutting down.')
    except RuntimeError as e:
        if 'node' in locals() and node:
            node.get_logger().error(f"Runtime error during node execution: {e}")
        else:
            print(f"Runtime error before/during node initialization: {e}", file=sys.stderr)
    finally:
        if 'node' in locals() and node and rclpy.ok():
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ament_index_python.packages import get_package_share_directory
import os
import yaml
from cv_bridge import CvBridge
import cv2
from geometry_msgs.msg import PoseStamped
import numpy as np
if not hasattr(np, 'float'):
    np.float = float  # Add the missing alias

import tf2_ros


from marker_detection.detectors.marker_general_detector import MarkerGeneralDetector
from marker_detection.marker_utils import calculate_marker_pose, refine_marker_corners, transform_to_world_frame
class MarkerDetector(Node):
    def __init__(self):
        super().__init__('marker_detector')
        
        # Declare parameters
        self.declare_parameter('config_file', 'config/params_sitl.yaml')

        # Get configuration file path
        config_file = self.get_parameter('config_file').value
        
        # Try to find the config file in the package share directory
        self.package_share_dir = get_package_share_directory('marker_detection')
        config_path = os.path.join(self.package_share_dir, config_file)
        
        if not os.path.exists(config_path):
            self.get_logger().error(f"Config file not found at {config_path}")
            raise FileNotFoundError(f"Config file not found at {config_path}")

        self.config: dict = self.load_config(config_path)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Create subscribers
        self.image_subscription = self.create_subscription(Image,self.config['input_image_topic'],self.image_callback,10)
        # Create publishers
        self.marker_publisher = self.create_publisher(Image,self.config['output_image_topic'],10)
        self.marker_pose_publisher = self.create_publisher(PoseStamped,self.config.get('marker_pose_topic','/marker/pose'),10)
        
        self.camera_matrix = np.array(self.config.get('camera_matrix', [[320, 0.0, 320.0], [0.0, 320, 240.0], [0.0, 0.0, 1.0]])).reshape(3, 3)
        self.dist_coeffs = np.array(self.config.get('dist_coeffs', [0.0, 0.0, 0.0, 0.0, 0.0]))
        self.marker_detector: MarkerGeneralDetector = self.load_model(self.config['detector'], os.path.join(self.package_share_dir, self.config['engine_file_path']))
        self.detection_threshold: float = self.config.get('detection_threshold', 0.8)
        self.marker_size: float = self.config.get('marker_size', 1.5)
        self.world_frame_id: str = self.config.get('world_frame_id', 'map')
        self.camera_frame_id: str = self.config.get('camera_frame_id', 'downward_custom_optical')


        self.bridge = CvBridge()
        self.get_logger().info('Marker detector node initialized')


    def load_model(self, detector:str, model_path:str) -> MarkerGeneralDetector:
        """Load a marker detection model.
        Args:
            detector (str): The type of detector to load. should be set in  the config file
            model_path (str): path to the model file should be absolute.
        Returns:
            MarkerGeneralDetector: the loaded marker detection model
        """
        if detector == 'tphyolo':
            from marker_detection.detectors.tphyolo_general_detector import TphyoloGeneralDectector
            self.get_logger().info("Using TPHYolo detector")
            return TphyoloGeneralDectector(model_path)
            
        elif detector == 'onnx_tphyolo':
            from marker_detection.detectors.onnx_tphyolo_detector import ONNXTphyoloDetector
            class_names = {0: "marker0", 1: "marker1", 2: "marker2", 3: "marker3"}
            self.get_logger().info("Using ONNX TPHYolo detector")
            return ONNXTphyoloDetector( model_path, class_names)
            
        else:
            self.get_logger().error(f"Detector {detector} not found")
            raise ValueError(f"Detector {detector} not found")

    def load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)    
        
    def image_callback(self, msg: Image) -> None:
        """
        Callback function for image subscription. search for markers in the image and publish their poses.
        Args:
            msg (Image): The input image message.
        Returns:
            None: as callback there is no return value.
        """
        cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8") # convert the image to an opencv image
        if cv_image is None:
            self.get_logger().warn('Received image is None')
            return

        pixel_result = self.marker_detector.detect(cv_image)
        # pixel_result.marker_corners = self.refine_marker_corners(cv_image, pixel_result.marker_corners)
        image_to_pub = cv_image.copy()
        if (pixel_result.confidence < self.detection_threshold):
            return  #! No marker detected with sufficient confidence

        cv2.rectangle(image_to_pub, (pixel_result.marker_corners[0][0], pixel_result.marker_corners[0][1]), (pixel_result.marker_corners[2][0], pixel_result.marker_corners[2][1]), (0, 0, 255), 2)
        debug_msg = self.bridge.cv2_to_imgmsg(image_to_pub, 'bgr8')
        self.marker_publisher.publish(debug_msg)

        if (self.camera_matrix is None):
            self.get_logger().warn('Camera parameters not set')
            return  #! Cannot compute pose without camera parameters
        
        camera_marker_pose = calculate_marker_pose(
            pixel_result.marker_corners, self.camera_matrix, self.dist_coeffs, self.marker_size, self.camera_frame_id, msg.header.stamp)
        if (not camera_marker_pose):
            self.get_logger().warn('Pose calculation failed')
            return  #! Pose calculation failed
        
        # Transform to world frame and publish
        world_marker_pose_msg = transform_to_world_frame(camera_marker_pose)
        
        if (not world_marker_pose_msg):
            self.get_logger().warn('Transform to world frame failed')
        self.marker_pose_publisher.publish(world_marker_pose_msg)




    
def main(args=None):
    rclpy.init(args=args)
    marker_detector = MarkerDetector()
    
    try:
        rclpy.spin(marker_detector)
    except KeyboardInterrupt:
        pass
    finally:
        marker_detector.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
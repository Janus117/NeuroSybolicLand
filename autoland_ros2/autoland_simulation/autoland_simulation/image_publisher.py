"""Publishes images from AirSim to ROS topics."""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import airsim
from airsim.scenario_generation.scenario_manager import ScenarioManager
from airsim import ImageRequest
import numpy as np
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
from std_msgs.msg import Header

class AirSimImagePublisher(Node):
    def __init__(self):
        super().__init__('airsim_image_publisher')
        
        # Initialize CV Bridge for image conversion
        self.bridge = CvBridge()
        
        # Create publishers for each camera/image type
        self.forward_rgb_pub = self.create_publisher(Image, '/airsim/forward/rgb', 10)
        self.forward_depth_pub = self.create_publisher(Image, '/airsim/forward/depth', 10)
        self.downward_rgb_pub = self.create_publisher(Image, '/airsim/downward/rgb', 10)
        self.downward_depth_pub = self.create_publisher(Image, '/airsim/downward/depth', 10)
        
        # Create AirSim clients and managers
        self.client1 = airsim.VehicleClient()
        self.client2 = airsim.VehicleClient()
        self.client3 = airsim.VehicleClient()
        self.client4 = airsim.VehicleClient()
        
        self.mgr1 = ScenarioManager(self.client1)  # Forward RGB
        self.mgr2 = ScenarioManager(self.client2)  # Forward Depth
        self.mgr3 = ScenarioManager(self.client3)  # Downward RGB
        self.mgr4 = ScenarioManager(self.client4)  # Downward Depth
        
        # Define the capture configurations with publishers
        self.capture_configs = [
            (self.mgr1, 'forward_custom', 0, 'Forward RGB', self.forward_rgb_pub),
            (self.mgr2, 'forward_custom', 1, 'Forward Depth', self.forward_depth_pub),
            (self.mgr3, 'downward_custom', 0, 'Downward RGB', self.downward_rgb_pub),
            (self.mgr4, 'downward_custom', 1, 'Downward Depth', self.downward_depth_pub)
        ]
        
        # Create timer for periodic image capture and publishing
        self.timer_period = 0.1  # 10 Hz
        self.timer = self.create_timer(self.timer_period, self.capture_and_publish_images)
        
        self.get_logger().info('AirSim Image Publisher Node initialized')

    def capture_scene(self, mgr, camera_name, scene_type, thread_id, publisher):
        """Capture a scene and publish to ROS topic"""
        try:
            start_time = time.time()
            result, _ = mgr.get_current_scene(camera_name, scene_type)
            end_time = time.time()
            duration = end_time - start_time
            
            # Convert AirSim image to ROS Image message
            if result is not None:
                ros_image = self.airsim_to_ros_image(result, scene_type, camera_name)
                if ros_image is not None:
                    publisher.publish(ros_image)
            
            return {
                'thread_id': thread_id,
                'camera_name': camera_name,
                'scene_type': scene_type,
                'duration': duration,
                'success': result is not None
            }
        except Exception as e:
            self.get_logger().error(f"Error capturing scene: {e}")
            return {
                'thread_id': thread_id,
                'camera_name': camera_name,
                'scene_type': scene_type,
                'duration': 0,
                'success': False
            }
    def airsim_to_ros_image(self, airsim_image, scene_type, camera_name):
        """Convert AirSim image to ROS Image message"""
        try:
            # Create ROS Image message
            ros_image = Image()
            
            # Set common fields
            ros_image.width = airsim_image.shape[1]
            ros_image.height = airsim_image.shape[0]
            ros_image.is_bigendian = False
            
            # Set header
            ros_image.header = Header()
            ros_image.header.stamp = self.get_clock().now().to_msg()
            ros_image.header.frame_id = camera_name
            
            if scene_type == 0:  # RGB
                # Convert to numpy array and then to ROS Image
                # img_array = np.frombuffer(airsim_image.image_data_uint8, dtype=np.uint8)
                # img_array = img_array.reshape(airsim_image.height, airsim_image.width, 3)
                # Convert BGR to RGB if needed
                img_array = airsim_image
                # img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                
                ros_image.encoding = "rgb8"
                ros_image.data = img_array.tobytes()
                ros_image.step = ros_image.width * 3  # 3 bytes per pixel for RGB
                
            elif scene_type == 1:  # Depth - following C++ pattern
                # Convert depth image following the C++ code pattern
                # float_data = np.array(airsim_image.image_data_float, dtype=np.float32)
                float_data = airsim_image
                ros_image.encoding = "32FC1"
                ros_image.data = float_data.tobytes()
                ros_image.step = len(ros_image.data) // airsim_image.shape[0]
                
            return ros_image
        
        except Exception as e:
            self.get_logger().error(f"Error converting image: {e}")
            return None      
          
    def capture_and_publish_images(self):
        """Capture images from all cameras and publish to ROS topics"""
        overall_start = time.time()
        
        # Use ThreadPoolExecutor to run all captures simultaneously
        with ThreadPoolExecutor(max_workers=4) as executor:
            # Submit all tasks
            futures = []
            for i, (mgr, scene_name, scene_type, description, publisher) in enumerate(self.capture_configs):
                future = executor.submit(self.capture_scene, mgr, scene_name, scene_type, i, publisher)
                futures.append((future, description))
            
            # Collect results as they complete
            results = []
            for future, description in futures:
                try:
                    result = future.result(timeout=5)  # 5 second timeout
                    result['description'] = description
                    results.append(result)
                except Exception as e:
                    self.get_logger().error(f"Error in {description}: {e}")
        
        overall_end = time.time()
        overall_duration = overall_end - overall_start
        
        # Log timing results (optional, can be commented out for performance)
        if overall_duration > 0.05:  # Only log if capture takes longer than 50ms
            self.get_logger().info(f"Overall capture time: {overall_duration:.4f}s")

def main(args=None):
    rclpy.init(args=args)
    
    airsim_publisher = AirSimImagePublisher()
    
    try:
        rclpy.spin(airsim_publisher)
    except KeyboardInterrupt:
        pass
    finally:
        airsim_publisher.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
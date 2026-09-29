#!/usr/bin/env python3
"""
A ROS 2 node that subscribes to marker detection poses and republishes them
to the MAVROS landing target topic for precision landing.

Features:
- Maintains a moving average of the last N marker positions
- Only publishes updates when position changes exceed a threshold
- Falls back to a default position when no marker is detected
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Point
from rclpy.parameter import Parameter
from rcl_interfaces.msg import SetParametersResult
import numpy as np
from collections import deque
import math

class PrecisionLandingNode(Node):

    def __init__(self):
        super().__init__('precision_landing_node')

        # Declare parameters with default values
        self.declare_parameter('marker_topic', '/skyy_autoland/marker_detection/pose')
        self.declare_parameter('landing_target_topic', '/mavros/landing_target/pose')
        self.declare_parameter('publish_rate_hz', 10.0)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('fallback_x', 0.0)  # Fallback fixed X position if no marker detected
        self.declare_parameter('fallback_y', 0.0)  # Fallback fixed Y position if no marker detected
        self.declare_parameter('fallback_z', 0.0)  # Fallback fixed Z position if no marker detected
        self.declare_parameter('timeout_sec', 1.0)  # Timeout for marker detection
        self.declare_parameter('buffer_size', 10)   # Number of marker positions to average
        self.declare_parameter('position_threshold', 0.2)  # Minimum position change to trigger update (meters)
        self.declare_parameter('orientation_threshold', 0.1)  # Minimum orientation change to trigger update (radians)

        # Get initial parameter values
        self.marker_topic_ = self.get_parameter('marker_topic').value
        self.landing_topic_ = self.get_parameter('landing_target_topic').value
        self.rate_hz_ = self.get_parameter('publish_rate_hz').value
        self.frame_id_ = self.get_parameter('frame_id').value
        self.fallback_x_ = self.get_parameter('fallback_x').value
        self.fallback_y_ = self.get_parameter('fallback_y').value
        self.fallback_z_ = self.get_parameter('fallback_z').value
        self.timeout_sec_ = self.get_parameter('timeout_sec').value
        self.buffer_size_ = self.get_parameter('buffer_size').value
        self.position_threshold_ = self.get_parameter('position_threshold').value
        self.orientation_threshold_ = self.get_parameter('orientation_threshold').value

        # Create the publisher for landing target
        self.landing_pub_ = self.create_publisher(PoseStamped, self.landing_topic_, 10)

        # Create the subscriber for marker detection
        self.marker_sub_ = self.create_subscription(
            PoseStamped,
            self.marker_topic_,
            self.marker_callback,
            10)

        # Create a timer to publish periodically (as a fallback)
        self.timer_period_ = 1.0 / self.rate_hz_
        # self.timer_ = self.create_timer(self.timer_period_, self.timer_callback)

        # Add callback for parameter changes
        self.add_on_set_parameters_callback(self.parameters_callback)

        # Store the latest marker pose and timestamp
        self.latest_marker_pose_ = None
        self.latest_marker_time_ = self.get_clock().now()
        
        # Buffer for storing recent marker positions and orientations
        self.position_buffer_ = deque(maxlen=self.buffer_size_)
        self.orientation_buffer_ = deque(maxlen=self.buffer_size_)
        
        # Last published pose for threshold comparison
        self.last_published_pose_ = None

        self.get_logger().info(
            f"Initialized PrecisionLandingNode. Subscribing to '{self.marker_topic_}', "
            f"publishing to '{self.landing_topic_}' at {self.rate_hz_} Hz. "
            f"Frame: '{self.frame_id_}'. Timeout: {self.timeout_sec_} sec. "
            f"Buffer size: {self.buffer_size_}. Position threshold: {self.position_threshold_} m."
        )

    def parameters_callback(self, params):
        """Handle dynamic parameter changes."""
        success = True
        for param in params:
            if param.name == 'publish_rate_hz':
                new_rate = param.value
                if new_rate > 0:
                    self.rate_hz_ = new_rate
                    self.timer_period_ = 1.0 / self.rate_hz_
                    # Cancel old timer and create new one
                    self.timer_.cancel()
                    # self.timer_ = self.create_timer(self.timer_period_, self.timer_callback)
                    self.get_logger().info(f"Updated publish rate to {self.rate_hz_} Hz")
                else:
                    self.get_logger().warn("Publish rate must be positive.")
                    success = False
            elif param.name == 'fallback_x':
                self.fallback_x_ = param.value
                self.get_logger().info(f"Updated fallback_x to {self.fallback_x_}")
            elif param.name == 'fallback_y':
                self.fallback_y_ = param.value
                self.get_logger().info(f"Updated fallback_y to {self.fallback_y_}")
            elif param.name == 'fallback_z':
                self.fallback_z_ = param.value
                self.get_logger().info(f"Updated fallback_z to {self.fallback_z_}")
            elif param.name == 'frame_id':
                self.frame_id_ = param.value
                self.get_logger().info(f"Updated frame_id to '{self.frame_id_}'")
            elif param.name == 'timeout_sec':
                self.timeout_sec_ = param.value
                self.get_logger().info(f"Updated timeout to {self.timeout_sec_} sec")
            elif param.name == 'buffer_size':
                new_size = param.value
                if new_size > 0:
                    self.buffer_size_ = new_size
                    # Create new buffers with new size
                    new_pos_buffer = deque(maxlen=self.buffer_size_)
                    new_orient_buffer = deque(maxlen=self.buffer_size_)
                    
                    # Copy over existing data (up to new size)
                    new_pos_buffer.extend(list(self.position_buffer_)[-self.buffer_size_:])
                    new_orient_buffer.extend(list(self.orientation_buffer_)[-self.buffer_size_:])
                    
                    self.position_buffer_ = new_pos_buffer
                    self.orientation_buffer_ = new_orient_buffer
                    self.get_logger().info(f"Updated buffer size to {self.buffer_size_}")
                else:
                    self.get_logger().warn("Buffer size must be positive.")
                    success = False
            elif param.name == 'position_threshold':
                if param.value >= 0:
                    self.position_threshold_ = param.value
                    self.get_logger().info(f"Updated position threshold to {self.position_threshold_} m")
                else:
                    self.get_logger().warn("Position threshold must be non-negative.")
                    success = False
            elif param.name == 'orientation_threshold':
                if param.value >= 0:
                    self.orientation_threshold_ = param.value
                    self.get_logger().info(f"Updated orientation threshold to {self.orientation_threshold_} rad")
                else:
                    self.get_logger().warn("Orientation threshold must be non-negative.")
                    success = False

        return SetParametersResult(successful=success)

    def marker_callback(self, msg):
        """
        Called when a new marker pose is received.
        """
        self.latest_marker_pose_ = msg
        self.latest_marker_time_ = self.get_clock().now()
        
        # Add the new position and orientation to the buffers
        position = [msg.pose.position.x, msg.pose.position.y, 0]
        orientation = [msg.pose.orientation.x, msg.pose.orientation.y, 
                       msg.pose.orientation.z, msg.pose.orientation.w]
        
        self.position_buffer_.append(position)
        self.orientation_buffer_.append(orientation)
        
        if len(self.position_buffer_) < self.buffer_size_:
            return
        # Calculate the average position and orientation
        avg_position = self.calculate_average_position()
        avg_orientation = self.calculate_average_orientation()
        
        # Check if the change exceeds the threshold
        # if self.should_update_target(avg_position, avg_orientation):
            # Create and publish the landing target message
        self.publish_landing_target(avg_position, avg_orientation)
        # else:
        #     self.publish_landing_target([self.last_published_pose_.pose.position.x, self.last_published_pose_.pose.position.y, 0], [self.last_published_pose_.pose.orientation.x, self.last_published_pose_.pose.orientation.y, self.last_published_pose_.pose.orientation.z, self.last_published_pose_.pose.orientation.w])

    def calculate_average_position(self):
        """
        Calculate the average position from the buffer.
        """
        if not self.position_buffer_:
            return [self.fallback_x_, self.fallback_y_, self.fallback_z_]
        
        # Convert to numpy array for easier calculation
        positions = np.array(self.position_buffer_)
        avg_position = np.mean(positions, axis=0)
        
        return avg_position.tolist()

    def calculate_average_orientation(self):
        """
        Calculate the average quaternion orientation from the buffer.
        This uses a simple averaging method which works for small variations.
        For large variations, more sophisticated methods would be needed.
        """
        if not self.orientation_buffer_:
            return [0.0, 0.0, 0.0, 1.0]  # Identity quaternion
        
        # Convert to numpy array for easier calculation
        orientations = np.array(self.orientation_buffer_)
        
        # Simple averaging (works for small variations)
        avg_orientation = np.mean(orientations, axis=0)
        
        # Normalize the quaternion
        norm = np.linalg.norm(avg_orientation)
        if norm > 0:
            avg_orientation = avg_orientation / norm
        
        return avg_orientation.tolist()

    def should_update_target(self, position, orientation):
        """
        Determine if the landing target should be updated based on thresholds.
        """
        if self.last_published_pose_ is None:
            return True
        
        # Calculate position change
        last_pos = self.last_published_pose_.pose.position
        pos_diff = math.sqrt(
            (position[0] - last_pos.x)**2 +
            (position[1] - last_pos.y)**2 +
            (position[2] - last_pos.z)**2
        )
        
        # Calculate orientation change (simplified)
        last_orient = self.last_published_pose_.pose.orientation
        last_quat = np.array([last_orient.x, last_orient.y, last_orient.z, last_orient.w])
        new_quat = np.array(orientation)
        
        # Dot product between quaternions gives cosine of half the rotation angle
        dot_product = np.abs(np.dot(last_quat, new_quat))
        dot_product = min(dot_product, 1.0)  # Clamp to valid range
        angle_diff = 2 * math.acos(dot_product)
        
        # Check if either threshold is exceeded
        if pos_diff > self.position_threshold_ or angle_diff > self.orientation_threshold_:
            return True
        
        return False

    def publish_landing_target(self, position, orientation):
        """
        Publish the landing target pose with the given position and orientation.
        """
        landing_msg = PoseStamped()
        landing_msg.header.stamp = self.get_clock().now().to_msg()
        landing_msg.header.frame_id = self.frame_id_
        
        # Set position
        landing_msg.pose.position.x = float(position[0])
        landing_msg.pose.position.y = float(position[1])
        landing_msg.pose.position.z = float(position[2])
        
        # Set orientation
        landing_msg.pose.orientation.x = float(orientation[0])
        landing_msg.pose.orientation.y = float(orientation[1])
        landing_msg.pose.orientation.z = float(orientation[2])
        landing_msg.pose.orientation.w = float(orientation[3])
        
        # Publish the message
        self.landing_pub_.publish(landing_msg)
        self.last_published_pose_ = landing_msg
        
        self.get_logger().debug(
            f"Published landing target: [{position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f}]"
        )

    def timer_callback(self):
        """
        Called periodically by the timer to check if we need to publish a fallback pose.
        This ensures we keep publishing landing targets even if marker detection fails.
        """
        # Check if we have a recent marker detection
        current_time = self.get_clock().now()
        time_since_last_marker = (current_time - self.latest_marker_time_).nanoseconds / 1e9
        
        # If no recent marker detection or never received one, publish fallback pose
        # if self.latest_marker_pose_ is None or time_since_last_marker > self.timeout_sec_:
        #     self.publish_fallback_pose()

    def publish_fallback_pose(self):
        """
        Publishes a fallback pose when no marker is detected.
        """
        pose_msg = PoseStamped()
        
        # Set the header timestamp using the node's clock
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = self.frame_id_
        
        # Set the fallback position
        pose_msg.pose.position.x = float(self.fallback_x_)
        pose_msg.pose.position.y = float(self.fallback_y_)
        pose_msg.pose.position.z = float(self.fallback_z_)
        
        # Set orientation (identity quaternion for landing targets)
        pose_msg.pose.orientation.w = 1.0
        pose_msg.pose.orientation.x = 0.0
        pose_msg.pose.orientation.y = 0.0
        pose_msg.pose.orientation.z = 0.0
        
        # Publish the message
        self.landing_pub_.publish(pose_msg)
        self.last_published_pose_ = pose_msg
        
        self.get_logger().debug(f"Published fallback pose: [{self.fallback_x_}, {self.fallback_y_}, {self.fallback_z_}]")
        # self.get_logger().info("No recent marker detection, using fallback pose")


def main(args=None):
    rclpy.init(args=args)
    try:
        node = PrecisionLandingNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error in main loop: {e}")  # Basic error printing
    finally:
        # Ensure cleanup happens
        if 'node' in locals() and node.context.ok():
             node.destroy_node()
        if rclpy.ok():
             rclpy.shutdown()


if __name__ == '__main__':
    main()
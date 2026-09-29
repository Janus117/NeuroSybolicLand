#!/usr/bin/env python3
"""
ROS2 node that subscribes to PX4 vehicle odometry messages
and republishes them as standard ROS odometry messages in ENU frame.
also publishes the corresponding transforms.
"""
import rclpy
from rclpy.node import Node
from px4_msgs.msg import VehicleOdometry
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Quaternion, Point, Pose, Vector3, Twist
import numpy as np
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from numpy import sqrt

qos_profile = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1
    )
class OdomPublisher(Node):
    def __init__(self):
        super().__init__('odom_publisher')
        
        # Create subscriber for PX4 odometry
        self.subscription = self.create_subscription(
            VehicleOdometry,
            '/fmu/out/vehicle_odometry',
            self.odometry_callback,
            qos_profile)
        
        # Create publisher for ROS standard odometry
        self.publisher = self.create_publisher(
            Odometry,
            '/airsim_node/Copter/odom',
            10)
        
        # Optional: Create a TF broadcaster if you want to publish transforms
        self.tf_broadcaster = TransformBroadcaster(self)
        
        self.get_logger().info('Odometry republisher node initialized')

    def odometry_callback(self, msg):
        # Create new Odometry message
        odom = Odometry()

        # Set header
        odom.header.stamp = self.get_clock().now().to_msg()
        # Assuming the 'odom' frame should represent the ENU world frame
        odom.header.frame_id = 'world'
        odom.child_frame_id = 'base_link' # Body frame

        # --- NED to ENU Conversion ---

        # Position: NED (x,y,z) -> ENU (y, x, -z)
        odom.pose.pose.position = Point(x=float(msg.position[1]),
                                        y=float(msg.position[0]),
                                        z=float(-msg.position[2]))

        # Extract the quaternion from PX4 (NED to body)
        w_ned, x_ned, y_ned, z_ned = msg.q[0], msg.q[1], msg.q[2], msg.q[3]
        
        # Convert NED to body quaternion to ENU to body quaternion
        # This transformation involves a 90-degree rotation around the z-axis
        # followed by a 180-degree rotation around the x-axis
        
        # Convert NED to body quaternion to ENU to body quaternion
        # The transformation from NED to ENU frame can be represented by
        # a rotation of -90 deg around Z_ned, then 180 deg around the new X_ned (East).
        # The quaternion for this transformation q_enu_from_ned is (0, sqrt(2)/2, sqrt(2)/2, 0).
        # Let s = sqrt(2)/2. q_enu_from_ned = (w_r, x_r, y_r, z_r) = (0, s, s, 0).
        # The new orientation q_body_in_enu = q_enu_from_ned * q_body_in_ned.
        
        s = sqrt(2.0) / 2.0 # Or 0.7071067811865476

        # Quaternion multiplication: (w_r, x_r, y_r, z_r) * (w_ned, x_ned, y_ned, z_ned)
        # w_r = 0, x_r = s, y_r = s, z_r = 0
        
        w_enu = float(-s * x_ned - s * y_ned)   # w_r*w_ned - x_r*x_ned - y_r*y_ned - z_r*z_ned
        x_enu = float(s * w_ned + s * z_ned)   # w_r*x_ned + x_r*w_ned + y_r*z_ned - z_r*y_ned
        y_enu = float(s * w_ned - s * z_ned)   # w_r*y_ned - x_r*z_ned + y_r*w_ned + z_r*x_ned
        z_enu = float(s * y_ned - s * x_ned)   # w_r*z_ned + x_r*y_ned - y_r*x_ned + z_r*w_ned
        
        
        # Assign to ROS message (x, y, z, w order)
        odom.pose.pose.orientation = Quaternion(
            x=x_enu,
            y=y_enu,
            z=z_enu,
            w=w_enu
        )

        # Linear Velocity: NED (vx,vy,vz) -> ENU (vy, vx, -vz)
        odom.twist.twist.linear = Vector3(x=float(msg.velocity[1]),
                                          y=float(msg.velocity[0]),
                                          z=float(-msg.velocity[2]))

        # Angular Velocity: Already in body frame, no conversion needed
        odom.twist.twist.angular = Vector3(x=float(msg.angular_velocity[0]),
                                           y=float(msg.angular_velocity[1]),
                                           z=float(msg.angular_velocity[2]))

        # --- End Conversion ---

        # Publish the ENU odometry message
        self.publisher.publish(odom)

        # Optional: Publish ENU transform
        self.publish_transform(odom)
    
    def publish_transform(self, odom_msg):
        # Create transform message
        transform = TransformStamped()

        # Set header (already ENU frame from odom_msg)
        transform.header = odom_msg.header

        # Set frames
        transform.child_frame_id = odom_msg.child_frame_id # base_link

        # Set transform translation and rotation (already ENU)
        transform.transform.translation.x = odom_msg.pose.pose.position.x
        transform.transform.translation.y = odom_msg.pose.pose.position.y
        transform.transform.translation.z = odom_msg.pose.pose.position.z
        transform.transform.rotation = odom_msg.pose.pose.orientation
        
        # Publish the transform
        self.tf_broadcaster.sendTransform(transform)


def main(args=None):
    rclpy.init(args=args)
    
    odom_publisher = OdomPublisher()
    
    try:
        rclpy.spin(odom_publisher)
    except KeyboardInterrupt:
        pass
    finally:
        odom_publisher.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
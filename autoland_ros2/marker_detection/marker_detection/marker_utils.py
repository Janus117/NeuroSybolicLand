

import cv2
from geometry_msgs.msg import PoseStamped
from tf2_geometry_msgs import do_transform_pose
import tf2_ros
import tf_transformations
import numpy as np
from rclpy.duration import Duration


def calculate_marker_pose(corners ,camera_matrix=None, dist_coeffs=None,marker_size:float=None,target_frame_id:str=None, timestamp=0) -> PoseStamped:
        """Calculate the 3D pose of the marker using solvePnP."""
        if camera_matrix is None or dist_coeffs is None:
            return None
        
        # Define 3D coordinates of marker corners in marker coordinate frame
        # Assuming marker is on XY plane with Z=0, and marker size is known
        half_size = marker_size / 2
        object_points = np.array([
            [-half_size, -half_size, 0],  # Bottom-left
            [half_size, -half_size, 0],   # Bottom-right
            [half_size, half_size, 0],    # Top-right
            [-half_size, half_size, 0]    # Top-left
        ], dtype=np.float32)
        
        # Convert detected corners to the format expected by solvePnP
        # Assuming corners are in [top-left, top-right, bottom-right, bottom-left] order
        # You may need to adjust this based on your detector's output format
        image_points = np.array([
            [corners[0][0], corners[0][1]],  # Top-left
            [corners[1][0], corners[1][1]],  # Top-right
            [corners[2][0], corners[2][1]],  # Bottom-right
            [corners[3][0], corners[3][1]]   # Bottom-left
        ], dtype=np.float32)
        
        # Solve for pose
        success, rotation_vector, translation_vector = cv2.solvePnP(
            object_points, image_points, camera_matrix, dist_coeffs)
        
        if success:
            # Convert rotation vector to rotation matrix
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            
            # Create PoseStamped message
            pose_msg = PoseStamped()
            pose_msg.header.stamp = timestamp
            pose_msg.header.frame_id = target_frame_id  # Use the target frame ID
            
            # Set position
            pose_msg.pose.position.x = float(translation_vector[0])
            pose_msg.pose.position.y = float(translation_vector[1])
            pose_msg.pose.position.z = float(translation_vector[2])
            
            # Convert rotation matrix to quaternion
            # This is a simplified conversion - you might want to use a more robust method
            quaternion = tf_transformations.quaternion_from_matrix(
                np.vstack((np.hstack((rotation_matrix, translation_vector)), 
                          [0, 0, 0, 1])))
            
            pose_msg.pose.orientation.x = quaternion[0]
            pose_msg.pose.orientation.y = quaternion[1]
            pose_msg.pose.orientation.z = quaternion[2]
            pose_msg.pose.orientation.w = quaternion[3]
            
            return pose_msg
        else:
            return None

def transform_to_world_frame(pose_msg: PoseStamped, tf_buffer: tf2_ros.Buffer, world_frame_id: str) -> PoseStamped:
    """Transform pose from camera frame to world frame."""
    try:
        # Look up the transform from camera frame to world frame
        transform = tf_buffer.lookup_transform(
            world_frame_id, pose_msg.header.frame_id, pose_msg.header.stamp, Duration(seconds=0.2)
        )
        # Apply transform to the pose
        world_pose = do_transform_pose(pose_msg.pose, transform)
        
        # Update the frame ID
        world_pose_msg = PoseStamped()
        world_pose_msg.header = pose_msg.header
        world_pose_msg.pose = world_pose
        world_pose_msg.header.frame_id = world_frame_id
        return world_pose_msg
        
    except tf2_ros.TransformException as ex:
        return None
    

def refine_marker_corners(image, bbox_corners):
    """Refine marker corners using edge detection within the bounding box."""
    min_x, min_y = int(bbox_corners[0][0]), int(bbox_corners[0][1])
    max_x, max_y = int(bbox_corners[2][0]), int(bbox_corners[2][1])
    
    # Extract the region of interest
    roi = image[min_y:max_y, min_x:max_x]
    
    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Apply adaptive thresholding
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                cv2.THRESH_BINARY, 11, 2)
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find the largest contour (assuming it's the marker)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Approximate the contour to get corners
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        if len(approx) == 4:  # Quadrilateral found
            # Convert back to original image coordinates
            refined_corners = []
            for point in approx:
                x, y = point[0]
                refined_corners.append((x + min_x, y + min_y))
            return refined_corners
    
    # Fallback to bounding box corners if refinement fails
    return bbox_corners
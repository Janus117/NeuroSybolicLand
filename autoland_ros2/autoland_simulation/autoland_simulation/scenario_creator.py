#!/usr/bin/env python3
import airsim
from airsim.scenario_generation.scenario_manager import ScenarioManager
import pygame
import numpy as np
import cv2
import math
import rclpy
from rclpy.node import Node

class AirSimSceneViewerNode(Node):
    def __init__(self):
        super().__init__('scenario_creator')
        
        # Initialize AirSim client
        self.client = airsim.MultirotorClient()
        self.scenario_manager = ScenarioManager(self.client)
        
        # Initialize Pygame
        pygame.init()
        
        # Set up display
        self.WINDOW_WIDTH = 640  # Match AirSim default image size
        self.WINDOW_HEIGHT = 480
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        pygame.display.set_caption("Scenario Creator")
        
        # Camera movement settings
        self.MOVE_SPEED = 1.0  # Units per frame
        self.ROTATION_SPEED = 5.0  # Degrees per frame
        
        # Get initial camera pose
        self.camera_pose = self.client.simGetCameraInfo("ext_cam", external=True).pose
        self.position = self.camera_pose.position
        self.initial_orientation = airsim.to_eularian_angles(self.camera_pose.orientation)
        self.yaw = self.initial_orientation[2]  # Only track yaw for movement direction
        
        self.FOV = 90  # Field of view in degrees
        self.fx = self.WINDOW_WIDTH / (2 * math.tan(math.radians(self.FOV/2)))  # Focal length x
        self.fy = self.fx  # Assuming square pixels
        
        # Create a timer for the main loop
        self.timer = self.create_timer(1/30.0, self.timer_callback)  # 30 FPS
        
        self.get_logger().info('AirSim Scene Viewer node initialized')
        
    def euler_from_quaternion(self, x, y, z, w):
        """
        Convert a quaternion into euler angles (roll, pitch, yaw)
        roll is rotation around x in radians (counterclockwise)
        pitch is rotation around y in radians (counterclockwise)
        yaw is rotation around z in radians (counterclockwise)
        """
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = math.atan2(t0, t1)
        
        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = math.asin(t2)
        
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = math.atan2(t3, t4)
         
        return roll_x, pitch_y, yaw_z # in radians
    
    def coord_convert(self, obj_position_c, drone_position, drone_orientation):
        # ... existing code ...
        _, _, yaw = self.euler_from_quaternion(drone_orientation.x_val, drone_orientation.y_val,
                                            drone_orientation.z_val, drone_orientation.w_val)
        rotation_mat = np.array([[-math.sin(yaw), math.cos(yaw)], [-math.cos(yaw), -math.sin(yaw)]])
        print('obj_position_c: ', obj_position_c)
        obj_position_delta = np.matmul(obj_position_c, rotation_mat)
        print('obj_position_delta: ', obj_position_delta, 'yaw: ', yaw, math.sin(yaw), math.cos(yaw))
        obj_position_g = [obj_position_delta[0] + drone_position.x_val, obj_position_delta[1] + drone_position.y_val]
        return obj_position_g
    
    def pixel_to_pos(self, depth, center_x, center_y):
        # ... existing code ...
        f_x = 320
        c_x = 320
        f_y = 320
        c_y = 240

        x_world = (center_x - c_x) * depth / f_x
        y_world = (center_y - c_y) * depth / f_y
        return [x_world, y_world]
    
    def screen_to_world(self, click_x, click_y, camera_pose, depth_image):
        # ... existing code ...
        depth = depth_image[click_y, click_x]        
        obj_position_c = self.pixel_to_pos(depth, click_x, click_y)
        obj_position_g = self.coord_convert(obj_position_c, camera_pose.position, camera_pose.orientation)
        return obj_position_g
    
    def timer_callback(self):
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                self.destroy_node()
                rclpy.shutdown()
                return
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    self.destroy_node()
                    rclpy.shutdown()
                    return
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left click
                    # ... existing code ...
                    depth_image, camera_pose = self.scenario_manager.get_current_scene(camera_name="ext_cam", image_type=1, external=True)
                    click_x, click_y = event.pos
                    
                    world_xy = self.screen_to_world(click_x, click_y, camera_pose, depth_image)
                    world_z = self.client.simGetGroundHeight(world_xy[0], world_xy[1])
                    world_point = [world_xy[0], world_xy[1], world_z]
                    
                    self.get_logger().info(f"Clicked at screen position: ({click_x}, {click_y})")
                    self.get_logger().info(f"World coordinates: ({world_point[0]:.2f}, {world_point[1]:.2f}, {world_point[2]:.2f})")
                    
                    self.client.simSpawnObject('marker', 'bp_marker0', airsim.Pose(airsim.Vector3r(world_point[0], world_point[1], world_point[2])), airsim.Vector3r(1, 1, 1), False, True)
        
        # Get pressed keys for continuous movement
        keys = pygame.key.get_pressed()
        
        # Update position based on current yaw orientation
        # ... existing code ...
        if keys[pygame.K_UP]:
            self.position.x_val += self.MOVE_SPEED * np.cos(self.yaw)
            self.position.y_val += self.MOVE_SPEED * np.sin(self.yaw)
        if keys[pygame.K_DOWN]:
            self.position.x_val -= self.MOVE_SPEED * np.cos(self.yaw)
            self.position.y_val -= self.MOVE_SPEED * np.sin(self.yaw)
        if keys[pygame.K_LEFT]:
            self.position.x_val += self.MOVE_SPEED * np.sin(self.yaw)
            self.position.y_val -= self.MOVE_SPEED * np.cos(self.yaw)
        if keys[pygame.K_RIGHT]:
            self.position.x_val -= self.MOVE_SPEED * np.sin(self.yaw)
            self.position.y_val += self.MOVE_SPEED * np.cos(self.yaw)
        if keys[pygame.K_w]:
            self.position.z_val -= self.MOVE_SPEED  # Move up
        if keys[pygame.K_s]:
            self.position.z_val += self.MOVE_SPEED  # Move down
        
        # Rotation control (Q and E for yaw)
        if keys[pygame.K_q]:
            self.yaw -= np.radians(self.ROTATION_SPEED)
        if keys[pygame.K_e]:
            self.yaw += np.radians(self.ROTATION_SPEED)
        
        # Update camera pose in AirSim, maintaining initial roll and pitch
        self.camera_pose.position = self.position
        self.camera_pose.orientation = airsim.to_quaternion(self.initial_orientation[0], self.initial_orientation[1], self.yaw)
        self.client.simSetCameraPose("ext_cam", self.camera_pose, external=True)
        
        # Get current scene from AirSim
        scene_img, _ = self.scenario_manager.get_current_scene(camera_name="ext_cam", image_type=0, external=True)
        scene_img = cv2.cvtColor(scene_img, cv2.COLOR_BGR2RGB)
        
        # Convert numpy array to pygame surface
        scene_surface = pygame.surfarray.make_surface(scene_img.swapaxes(0, 1))
        
        # Draw the scene
        self.screen.blit(scene_surface, (0, 0))
        pygame.display.flip()

def main(args=None):
    rclpy.init(args=args)
    node = AirSimSceneViewerNode()
    rclpy.spin(node)
    
    # Cleanup
    pygame.quit()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
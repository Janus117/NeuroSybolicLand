import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLocalPosition, VehicleStatus
import threading
import time
import cmd
import math
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import State, PositionTarget
from mavros_msgs.srv import CommandBool, SetMode
from autoland_interfaces.srv import MarkerlessLanding


class OffboardControl(Node):
    """Node for controlling a vehicle in offboard mode."""

    def __init__(self, middleware: str = 'mavros') -> None:
        super().__init__('offboard_control_takeoff_and_land')

        self.middleware = middleware

        # Configure QoS profile for publishing and subscribing
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Configure QoS profile for MAVROS subscribers (BEST_EFFORT)
        mavros_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        # Create publishers for MAVROS
        self.offboard_control_mode_publisher = self.create_publisher(PoseStamped, '/mavros/setpoint_position/local', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(TwistStamped, '/mavros/setpoint_velocity/cmd_vel', qos_profile)
        # Create subscribers for MAVROS with BEST_EFFORT QoS
        self.vehicle_local_position_subscriber = self.create_subscription(PoseStamped, '/mavros/local_position/pose', self.vehicle_local_position_callback, mavros_qos)
        self.vehicle_status_subscriber = self.create_subscription(State, '/mavros/state', self.vehicle_status_callback, mavros_qos)
        # Create service clients for MAVROS
        self.arming_client = self.create_client(CommandBool, '/mavros/cmd/arming')
        self.set_mode_client = self.create_client(SetMode, '/mavros/set_mode')
        
        
        
        # marker publishers and subscribers
        self.path_planner_request_publisher = self.create_publisher(PoseStamped, '/planning/goal', 10)
        self.marker_subscriber = self.create_subscription(PoseStamped, '/skyy_autoland/marker_detection/pose', self.marker_detection_callback, 10)
        self.path_planner_subscriber = self.create_subscription(PoseStamped, '/drone_0_planning/cmd_pose', self.path_planner_callback, 10)
        # Create markerless landing service client
        self.markerless_landing_client = self.create_client(MarkerlessLanding, '/markerless_landing_node/detect_landing_site')

        # Initialize variables
        self.offboard_setpoint_counter = 0
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehicle_status = VehicleStatus()
        self.takeoff_height = -5.0

        # State variables for interactive control
        self.target_position = [0.0, 0.0, 0.0]
        self.target_yaw = 0.0
        self.is_moving = False
        self.movement_complete = False
        self.position_reached_threshold = 0.4  # meters
        self.max_speed = 1.0  # meters per second
        self.velocity_proportional_gain = 1.0
        self.waypoint_step_distance = 3.0
        # Create a timer to publish control commands
        self.timer = self.create_timer(0.1, self.timer_callback)
        self.marker_results = []
        self.current_landing_target = None


        self.landing_done_evt = threading.Event()
        self.landing_thread = None
        self.test_only = True

    def call_landing_detection(self, logic_type:str, log_only:bool=False):
        """Call markerless landing detection service. returns a future which can be used in spin_until_future_complete"""
        self.get_logger().info("Calling markerless landing detection service")
        if not self.markerless_landing_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("Landing detection service not available")
        request = MarkerlessLanding.Request()
        request.process_current_image = True
        request.log_only = log_only  # set to log only if log_only is True
        request.logic_type = logic_type
        future = self.markerless_landing_client.call_async(request)
        future.add_done_callback(self._landing_detection_callback)
        return(future)

    def _landing_detection_callback(self, future:MarkerlessLanding.Response):
        """Callback for landing detection service response."""
        try:
            response = future.result()
            if response.success and response.landing_site_found:
                # Extract coordinates from the response
                landing_x = response.landing_pose.position.x
                landing_y = response.landing_pose.position.y
                landing_z = response.landing_pose.position.z

                self.get_logger().info(f"Landing site found at: {response.landing_pose.position}")
                self.get_logger().info(f"Confidence: {response.confidence_score}")

                if self.test_only:
                    return
                # Automatically call path planner to move to the detected landing site
                self.get_logger().info(
                    f"Calling path planner to move to \nlanding site: ({landing_x:.3f}, {landing_y:.3f}, {landing_z:.3f})")
                self.current_landing_target = [landing_y, landing_x, -3.0]
                self.request_path_planner(self.current_landing_target[1], self.current_landing_target[0],
                                          -self.current_landing_target[2])

                if self.current_landing_target is not None:
                    self.landing_done_evt.clear()
                    self.landing_thread = threading.Thread(target=self._landing_loop, name="landing_detection")
                    self.landing_thread.daemon = False
                    self.landing_thread.start()
            else:
                self.get_logger().warn(f"No landing site: {response.message}")

            self.landing_done_evt.set()
        except Exception as e:
            self.get_logger().error(f"Service call failed: {e}")
            self.landing_done_evt.set()

    def marker_detection_callback(self, msg:PoseStamped):
        """Callback function for marker detection subscriber."""
        # self.get_logger().info(f"Marker detection command received: {msg}")
        if len(self.marker_results) < 10:
            self.marker_results.append(msg.pose.position)
        else:
            self.marker_results.pop(0)
            self.marker_results.append(msg.pose.position)
        # self.get_logger().info(f"Marker results: {self.marker_results}")

    def precise_marker_landing(self):
        """Precise landing with iterative target refinement."""
        self.get_logger().info(f"Precise marker landing command received")

        # Check if we have marker detection data
        if len(self.marker_results) == 0:
            self.get_logger().warn("No marker detection data available for precise landing")
            return

        if self.vehicle_status.nav_state != 6:
            self.engage_offboard_mode()
            time.sleep(1)

        # Calculate initial landing target
        initial_target = self.get_average_marker_position()
        self.current_landing_target = [initial_target[0], initial_target[1], self.vehicle_local_position.z]

        self.get_logger().info(f"Initial landing target: {self.current_landing_target}")

        # Request path planner to move to initial target
        self.request_path_planner(self.current_landing_target[0], self.current_landing_target[1],self.current_landing_target[2])

        # Start monitoring thread for iterative refinement
        refinement_thread = threading.Thread(target=self._landing_refinement_loop)
        # refinement_thread.daemon = True
        refinement_thread.start()

        # Wait for the refinement thread to complete
        refinement_thread.join()

    def _landing_loop(self):
        """Loop to land the drone."""
        max_iterations = 100
        iteration_count = 0
        while iteration_count < max_iterations:
            if not self.is_at_position(self.current_landing_target[1], #ty: ignore
                                        self.current_landing_target[0],  ## negative coordinates
                                        self.current_landing_target[2]):
                time.sleep(1)
                self.get_logger().info(f"Waiting for drone to reach landing site: {self.current_landing_target}")
                iteration_count += 1
            else:
                break
        self.land()
        self.landing_done_evt.set() # add signal

    def _landing_refinement_loop(self):
        """Continuous loop to refine landing target position."""
        target_change_threshold = 0.3  # meters - threshold for significant target change
        max_iterations = 10  # Maximum number of refinement iterations (changes in absolute marker position creater than the above threshhold)
        iteration_count = 0

        while iteration_count < max_iterations:
            # Wait for drone to reach current target
            while not self.is_at_position(self.current_landing_target[0], #ty: ignore
                                          self.current_landing_target[1],
                                          self.current_landing_target[2]):
                # self.get_logger().info(f"Waiting for drone to reach current target: {self.current_landing_target[0], self.current_landing_target[1], self.current_landing_target[2]}; current position: {self.vehicle_local_position.x, self.vehicle_local_position.y, self.vehicle_local_position.z}")
                time.sleep(0.1)  # Check every 100ms

                # Safety check - if no marker data, abort
                if len(self.marker_results) == 0:
                    self.get_logger().warn("Lost marker detection during precise landing")
                    return

            self.get_logger().info(f"Reached landing target iteration {iteration_count + 1}")
            time.sleep(1)
            # Calculate new landing target based on current marker detection
            new_marker_position = self.get_average_marker_position()
            new_target = [new_marker_position[0], new_marker_position[1], self.vehicle_local_position.z]

            # Calculate distance between old and new target
            distance_change = math.sqrt(
                (new_target[0] - self.current_landing_target[0]) ** 2 +
                (new_target[1] - self.current_landing_target[1]) ** 2
            )

            self.get_logger().info(f"Target change distance: {distance_change:.3f}m")

            # If target has changed significantly, move to new target
            if distance_change > target_change_threshold:
                self.get_logger().info(f"Significant target change detected, moving to new target: {new_target}")
                self.current_landing_target = new_target
                self.request_path_planner(self.current_landing_target[0],self.current_landing_target[1],self.current_landing_target[2])
                iteration_count += 1
            else:
                self.get_logger().info(
                    f"Target stable (change: {distance_change:.3f}m < {target_change_threshold}m), precise landing complete")
                self.request_path_planner(self.current_landing_target[0],self.current_landing_target[1],1.0) #ty: ignore
                break

            # Small delay before next iteration
            time.sleep(0.5)

        if iteration_count >= max_iterations:
            self.get_logger().warning(f"Reached maximum iterations ({max_iterations}) for precise landing")

        self.get_logger().error("Precise landing refinement complete")
        self.land()
        
    def marker_search(self, relative_search_positions=None, search_altitude=None):
        """
        Search for landing marker by visiting waypoints relative to current position.
        
        Args:
            relative_search_positions: List of [x, y] relative positions to search.
                                      If None, uses a default search pattern.
            search_altitude: Altitude to maintain during search. If None, uses current altitude.
        
        Returns:
            bool: True if marker was found and landing initiated, False otherwise
        """
        # Use current altitude or specified altitude
        if search_altitude is None:
            search_altitude = self.vehicle_local_position.z
        # Default search pattern: square spiral
        if relative_search_positions is None:
            relative_search_positions = [
                [5.0, 0.0],    # Forward
                [5.0, 5.0],    # Forward-right
                [0.0, 5.0],    # Right
                [-5.0, 5.0],   # Back-right
                [-5.0, 0.0],   # Back
                [-5.0, -5.0],  # Back-left
                [0.0, -5.0],   # Left
                [5.0, -5.0],   # Forward-left
            ]
        
        # Engage offboard mode if not already
        if self.vehicle_status.nav_state != 6:
            self.engage_offboard_mode()
            time.sleep(1)
        
        # Store starting position
        start_x = self.vehicle_local_position.x
        start_y = self.vehicle_local_position.y
        
        self.get_logger().info(f"Starting search from position: [{start_x:.2f}, {start_y:.2f}, {search_altitude:.2f}]")
        self.get_logger().info(f"Search pattern has {len(relative_search_positions)} waypoints")
        
        # Iterate through each search waypoint
        for i, relative_pos in enumerate(relative_search_positions):
            # Calculate absolute position from relative offset
            target_x = start_x + relative_pos[0]
            target_y = start_y + relative_pos[1]
            target_z = search_altitude
            
            self.get_logger().info(f"Search waypoint {i+1}/{len(relative_search_positions)}: "
                                 f"Moving to [{target_x:.2f}, {target_y:.2f}, {target_z:.2f}]")
            
            # Send path planner request to move to waypoint
            self.request_path_planner(target_x, target_y, target_z)
            
            # Wait for drone to reach the waypoint
            timeout_iterations = 300  # 30 seconds at 0.1s per iteration
            wait_iteration = 0
            
            while not self.is_at_position(target_x, target_y, target_z):
                time.sleep(0.1)
                wait_iteration += 1
                
                # Check if marker was detected while moving
                if len(self.marker_results) > 0:
                    self.get_logger().info(f"Marker detected while moving to waypoint {i+1}! Stopping search.")
                    # Begin landing sequence
                    self.precise_marker_landing()
                    return True
                
                # Timeout check
                if wait_iteration >= timeout_iterations:
                    self.get_logger().warn(f"Timeout waiting to reach waypoint {i+1}. Moving to next waypoint.")
                    break
            
            # Reached waypoint, wait a moment and check for marker
            if wait_iteration < timeout_iterations:
                self.get_logger().info(f"Reached waypoint {i+1}, hovering and checking for marker...")
                time.sleep(1.0)  # Hover for a moment to allow marker detection
                
                # Check if marker is detected
                if len(self.marker_results) > 0:
                    self.get_logger().info(f"Marker detected at waypoint {i+1}! Beginning landing sequence.")
                    # Begin landing sequence
                    self.precise_marker_landing()
                    return True
                else:
                    self.get_logger().info(f"No marker detected at waypoint {i+1}, continuing search...")
        
        # Completed all waypoints without finding marker
        self.get_logger().warn("Search completed. No marker detected at any waypoint.")
        return False
    
    def get_average_marker_position(self):
        """Get the average position of the marker results."""
        if len(self.marker_results) == 0:
            self.get_logger().warning("No marker detection data available for precise landing")
            return [0.0, 0.0, 0.0]

        self.get_logger().info(f"Marker results: {self.marker_results}")
        x = 0.0
        y = 0.0
        z = 0.0
        for result in self.marker_results:
            x += result.x
            y += result.y
            z += result.z
        x /= len(self.marker_results)
        y /= len(self.marker_results)
        z /= len(self.marker_results)

        self.get_logger().info(f"Average marker position: {x}, {y}, {z}")
        return [x, y, z]

    def path_planner_callback(self, msg):
        """Callback function for path planner subscriber."""
        # Extract position from pose message (in ENU frame)
        enu_position = msg.pose.position

        # Store in ENU coordinates
        self.target_position = [enu_position.x, enu_position.y, enu_position.z]

        enu_orientation = msg.pose.orientation
        # ENU quaternion components (note ROS Quaternion order is x,y,z,w)
        x_enu = enu_orientation.x
        y_enu = enu_orientation.y
        z_enu = enu_orientation.z
        w_enu = enu_orientation.w

        # Calculate yaw from quaternion
        self.target_yaw = math.atan2(2.0 * (w_enu * z_enu + x_enu * y_enu),
                                     1.0 - 2.0 * (y_enu * y_enu + z_enu * z_enu))

    def set_hold_mode(self):
        """Switch to hold mode."""
        request = SetMode.Request()
        request.custom_mode = 'HOLD'
        future = self.set_mode_client.call_async(request)
        future.add_done_callback(self._set_mode_callback)
        self.get_logger().info("Switching to hold mode")

    def set_position_mode(self):
        """Switch to position mode."""

        request = SetMode.Request()
        request.custom_mode = 'POSITION'
        future = self.set_mode_client.call_async(request)
        future.add_done_callback(self._set_mode_callback)
        self.get_logger().info("Switching to position mode")

    def request_path_planner(self, target_x, target_y, target_z):
        """Request path planner to move to a specified target position."""
        # if not in offboard mode, engage offboard mode
        if self.vehicle_status.nav_state != 6:
            self.engage_offboard_mode()
            time.sleep(1)

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = target_x
        msg.pose.position.y = target_y
        msg.pose.position.z = target_z
        self.path_planner_request_publisher.publish(msg)
        self.get_logger().info(f"Path planner request sent to {target_x}, {target_y}, {target_z}")

    def is_at_position(self, target_x, target_y, target_z):
        """Check if vehicle is at the target position within threshold."""
        dx = abs(abs(self.vehicle_local_position.x) - abs(target_x))
        dy = abs(abs(self.vehicle_local_position.y) - abs(target_y))
        dz = abs(abs(self.vehicle_local_position.z) - abs(target_z))
        # self.get_logger().info(f"Checking if at position: {dx}, {dy}, {dz}, {self.position_reached_threshold}")
        return (dx < self.position_reached_threshold and
                dy < self.position_reached_threshold and
                dz < self.position_reached_threshold)

    # def move_to_position(self, final_x, final_y, final_z, final_yaw):
    #     """Move to a specified final position by navigating through intermediate waypoints."""

    #     self.engage_offboard_mode()  # Ensure offboard mode is active

    #     self.get_logger().info(
    #         f"Initiating move to \nfinal position: [{final_x:.2f}, {final_y:.2f}, {final_z:.2f}] \nwith yaw: {final_yaw:.2f}.")

    #     # Starting position for waypoint generation
    #     start_x = self.vehicle_local_position.x
    #     start_y = self.vehicle_local_position.y
    #     start_z = self.vehicle_local_position.z
    #     start_yaw = self.target_yaw

    def calculate_velocity_setpoint(self, target_x, target_y, target_z):
        """Calculate velocity setpoint based on current position and target."""
        current_x = self.vehicle_local_position.x
        current_y = self.vehicle_local_position.y
        current_z = self.vehicle_local_position.z

        # Calculate direction vector components
        dx_comp = target_x - current_x
        dy_comp = target_y - current_y
        dz_comp = target_z - current_z

        # Calculate distance
        distance = math.sqrt(dx_comp ** 2 + dy_comp ** 2 + dz_comp ** 2)

        if distance < self.position_reached_threshold:
            # self.get_logger().info("Within threshold, commanding zero velocity.") # Optional debug
            return [0.0, 0.0, 0.0]  # Zero velocity when very close to target

        # Normalize direction vector
        # Avoid division by zero if distance is extremely small (already handled by threshold check, but good practice)
        if distance < 1e-6:
            return [0.0, 0.0, 0.0]

        norm_dx = dx_comp / distance
        norm_dy = dy_comp / distance
        norm_dz = dz_comp / distance

        # Calculate desired speed: proportional to distance, capped by self.max_speed.
        # This makes the drone slow down as it approaches the target.
        desired_speed_magnitude = distance * self.velocity_proportional_gain

        # Cap the speed at self.max_speed
        if desired_speed_magnitude > self.max_speed:
            desired_speed_magnitude = self.max_speed

        # Minimum speed could be added here if needed, but let's start with this.
        # e.g., if desired_speed_magnitude < MIN_APPROACH_SPEED and distance > some_larger_threshold:
        # desired_speed_magnitude = MIN_APPROACH_SPEED

        vx = norm_dx * desired_speed_magnitude
        vy = norm_dy * desired_speed_magnitude
        vz = norm_dz * desired_speed_magnitude

        # Optional debug:
        # self.get_logger().info(
        # f"Dist: {distance:.2f}, TargetSpeed: {desired_speed_magnitude:.2f}, VelCmd: [{vx:.2f}, {vy:.2f}, {vz:.2f}]"
        # )
        return [vx, vy, vz]

    def vehicle_local_position_callback(self, msg):
        """Callback function for vehicle_local_position topic subscriber."""
        self.vehicle_local_position.x = msg.pose.position.x
        self.vehicle_local_position.y = msg.pose.position.y
        self.vehicle_local_position.z = msg.pose.position.z

    def vehicle_status_callback(self, msg):
        """Callback function for vehicle_status topic subscriber."""
        self.vehicle_status.arming_state = 2 if msg.armed else 0
        self.vehicle_status.nav_state = 6 if msg.mode == "OFFBOARD" else 0


    def arm(self):
        """Send an arm command to the vehicle."""
        self.get_logger().info('Arm command sent')
        request = CommandBool.Request()
        request.value = True
        future = self.arming_client.call_async(request)
        future.add_done_callback(self._arming_callback)
        

    def disarm(self):
        """Send a disarm command to the vehicle."""
        self.get_logger().info('Disarm command sent')
        request = CommandBool.Request()
        request.value = False
        future = self.arming_client.call_async(request)
        future.add_done_callback(self._arming_callback)
        

    def engage_offboard_mode(self):
        """Switch to offboard mode."""
        self.get_logger().info("attempting Switch to offboard mode")
        request = SetMode.Request()
        request.custom_mode = 'OFFBOARD'
        future = self.set_mode_client.call_async(request)
        future.add_done_callback(self._set_mode_callback)

        

    def _arming_callback(self, future):
        """Callback for arming service response."""
        try:
            response = future.result()
            if response.success:
                self.get_logger().info('Arming command succeeded')
            else:
                self.get_logger().error('Arming command failed')
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')

    def _set_mode_callback(self, future):
        """Callback for set mode service response."""
        try:
            response = future.result()
            if response.mode_sent:
                self.get_logger().info('Mode change command succeeded')
            else:
                self.get_logger().error('Mode change command failed')
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')

    def land(self):
        """Switch to land mode."""
        request = SetMode.Request()
        request.custom_mode = 'AUTO.LAND'
        future = self.set_mode_client.call_async(request)
        future.add_done_callback(self._set_mode_callback)
        self.get_logger().info("Switching to land mode")

    def publish_offboard_control_heartbeat_signal(self):
        """Publish the offboard control mode."""

        # MAVROS uses ENU, publish directly
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.pose.position.x = self.target_position[0]
        msg.pose.position.y = self.target_position[1]
        msg.pose.position.z = self.target_position[2]

        # Convert yaw to quaternion
        q = self._yaw_to_quaternion(self.target_yaw)
        msg.pose.orientation = q
        self.offboard_control_mode_publisher.publish(msg)
        
        
    def publish_position_setpoint(self, x: float, y: float, z: float, yaw: float):
        """Publish the trajectory setpoint."""
        # MAVROS uses ENU, publish directly
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z

        # Convert yaw to quaternion
        q = self._yaw_to_quaternion(yaw)
        msg.pose.orientation = q

        self.offboard_control_mode_publisher.publish(msg)

    def _yaw_to_quaternion(self, yaw):
        """Convert yaw angle to quaternion."""
        from geometry_msgs.msg import Quaternion
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = math.sin(yaw / 2.0)
        q.w = math.cos(yaw / 2.0)
        return q

    def publish_vehicle_command(self, command, **params) -> None:
        """Publish a vehicle command."""
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_publisher.publish(msg)

    def timer_callback(self) -> None:
        """Callback function for the timer."""
        self.publish_offboard_control_heartbeat_signal()

        current_x = self.vehicle_local_position.x
        current_y = self.vehicle_local_position.y
        current_z = self.vehicle_local_position.z
        current_target_yaw = self.target_yaw

        if self.offboard_setpoint_counter < 10:
            # Initial phase: send current position to establish offboard mode smoothly.
            self.publish_position_setpoint(current_x, current_y, current_z, current_target_yaw)
            self.offboard_setpoint_counter += 1
            if self.offboard_setpoint_counter == 10:
                if not self.is_moving:  # If not already tasked by move_to_position
                    self.target_position = [current_x, current_y, current_z]
                self.get_logger().info(
                    f"Offboard mode ready. \nInitial hold target: {self.target_position}, \nCurrent LPOS: [{current_x:.2f}, {current_y:.2f}, {current_z:.2f}]"
                )
        else:
            # Offboard mode established.
            # self.target_position is the desired position (current intermediate waypoint or final hold).
            self.publish_position_setpoint(self.target_position[0], self.target_position[1], self.target_position[2],self.target_yaw)

    def wait_for_landing_completion(self, timeout=None) -> bool:
        """Block until landing detection/landing thread finishes."""
        if self.landing_thread is not None:
            self.landing_thread.join(timeout=timeout)
            if self.landing_thread.is_alive():
                return False
            return True
        # Fall back to the event if thread was never started (e.g., no site found)
        return self.landing_done_evt.wait(timeout=timeout)

def main():
    rclpy.init()
    node = OffboardControl()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()

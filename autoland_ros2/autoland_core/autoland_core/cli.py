#!/usr/bin/env python3
"""
Command line interface for controlling a drone using ROS2.

"""
import rclpy
import threading
import time
import cmd
import logging
from autoland_core.offboard_control_node import OffboardControl
import rclpy.logging


# ?---------------------- Interactive command interface for drone control -----------------------


class DroneCommandInterface(cmd.Cmd):
    """Interactive command interface for drone control."""

    prompt = 'drone> '
    intro = 'Welcome to the drone control interface. Type help or ? to list commands.'

    def __init__(self, drone_controller:OffboardControl):
        super().__init__()
        self.drone:OffboardControl = drone_controller
        if hasattr(self.drone, "get_logger"):
            self.logger = self.drone.get_logger()
        else:
            logging.basicConfig(level=logging.INFO)
            self.logger = logging.getLogger("drone_cli")

    def do_arm(self, arg):
        """Arm the drone."""
        self.drone.arm()

    def do_disarm(self, arg):
        """Disarm the drone."""
        self.drone.disarm()

    def do_takeoff(self, arg):
        """Takeoff to specified height (default 5 meters)."""
        try:
            height = float(arg) if arg else 5.0

            # For MAVROS, first switch to position mode
            self.drone.set_position_mode()
            time.sleep(1)  # Give time for mode change

            # Arm the drone
            self.drone.arm()
            time.sleep(1)  # Give time for arm command to process

            # Get current position
            current_x = self.drone.vehicle_local_position.x
            current_y = self.drone.vehicle_local_position.y

            # Set target position with specified height
            self.drone.target_position = [current_x, current_y, height]
            self.drone.target_yaw = self.drone.vehicle_local_position.heading

            # Switch to offboard mode for position control
            self.drone.engage_offboard_mode()
            time.sleep(1)

            self.logger.info(f"Takeoff initiated to {height} meters")

        except ValueError:
            self.logger.warning("Please provide a valid height (number)")

    def _call_landing_system(self, logic_type:str, system_name:str, arg):
        """
        Common helper function for calling landing detection systems.
        
        Args:
            logic_type: The logic type to pass to call_landing_detection
            system_name: Display name for logging messages
            arg: Command arguments containing optional -l flag and iteration count
        """
        start_time = time.time()
        total_process_time = 0.0
        log_only = "-l" in arg
        args = arg.split()
        num = None
        
        # Extract numeric argument
        for a in args:
            try:
                num = int(a)
                break
            except ValueError:
                continue
        
        # Execute landing detection (single or multiple times)
        if num is not None:
            for x in range(num):
                self.logger.info(f"calling {system_name} landing system({x}/{num})")
                future = self.drone.call_landing_detection(logic_type, log_only)
                rclpy.spin_until_future_complete(self.drone, future=future, timeout_sec=30)
                if future.done() and future.result():
                    result = future.result()
                    if hasattr(result, 'time_used'):
                        total_process_time += result.time_used
        else:
            num=1
            self.logger.info(f"calling {system_name} landing system")
            future = self.drone.call_landing_detection(logic_type, log_only)
            rclpy.spin_until_future_complete(self.drone, future=future, timeout_sec=30)
            if future.done() and future.result():
                result = future.result()
                if hasattr(result, 'time_used'):
                    total_process_time += result.time_used
        
        # Log completion time
        elapsed_time = time.time() - start_time
        self.logger.warning(f"{system_name} landing completed {num} times in {elapsed_time:.3f} seconds (processing time: {total_process_time:.3f}s)")

    def do_plan_path(self, arg):
        """Plan a path to a position (x y z)."""
        try:
            args = arg.split()
            if len(args) != 3:
                self.logger.warning("Please provide x, y, z coordinates")
                return

            x, y, z = map(float, args)
            self.drone.request_path_planner(x, y, z)
        except ValueError:
            self.logger.warning("Please provide valid coordinates (numbers)")

    def do_land(self, arg):
        """Land the drone."""
        self.drone.land()
        self.logger.info("Landing command sent")

    def do_move(self, arg):
        """Move to a position (x y z)."""
        try:
            args = arg.split()
            if len(args) != 3:
                self.logger.warning("Please provide x, y, z coordinates")
                return

            x, y, z = map(float, args)
            # Note: z is negative in NED coordinate system

            # self.drone.move_to_position(x, y, z)
            self.drone.request_path_planner(x, y, z)
        except ValueError:
            self.logger.warn("Please provide valid coordinates (numbers)")

    def do_curr(self, arg):
        """Show current position."""
        pos = self.drone.vehicle_local_position
        self.logger.info(f"Current position: x={pos.x:.2f}, y={pos.y:.2f}, z={pos.z:.2f}")
        self.logger.info(f"Current status: {'armed' if self.drone.vehicle_status.arming_state == 2 else 'disarmed'}")
        self.logger.info(f"Navigation state: {self.drone.vehicle_status.nav_state}")

    def do_hold(self, arg):
        """Switch to hold mode."""
        self.drone.set_hold_mode()

    def do_offboard(self, arg):
        """Switch to offboard mode."""
        self.drone.engage_offboard_mode()

    def do_quit(self, arg):
        """Exit the program."""
        self.logger.info("Exiting...")
        return True

    def do_exit(self, arg):
        """Exit the program."""
        return self.do_quit(arg)

    def do_marker_land(self, arg):
        """Call Marker-based precise landing system."""
        self.drone.precise_marker_landing()
    def do_marker_search(self,arg):
        """Call the Marker-based search system."""
        self.drone.marker_search()

    def do_take_shot(self, arg):
        self.logger.info(f"calling take shot landing system")
        self.drone.call_landing_detection("take_shot")

    def do_ns_land(self, arg):
        """Im not actually sure what calling neurosym does anymore -Seb"""
        self._call_landing_system(logic_type="neurosym",system_name="NeuroSym",arg=arg)
        
    def do_so_land(self, arg):
        """Call Scallop NeuroSymbolic markerless landing system. add -l arg to enable logging_only mode"""
        self._call_landing_system(logic_type="scallop", system_name="Scallop", arg=arg)

    def do_rf_land(self, arg):
        """Call rule free landing system."""
        self._call_landing_system(logic_type="rulefree", system_name="Rule-free", arg=arg)

    def do_of_land(self, arg):
        """Call Optical Flow Neurosymbolic markerless landing system. add -l arg to enable logging_only mode"""
        self._call_landing_system(logic_type="optical_flow", system_name="Optical flow", arg=arg)
        
    def do_llm_land(self, arg):
        """Call NeuroSymbolic markerless landing system. add -l arg to enable logging_only mode"""
        self._call_landing_system(logic_type="llm", system_name="LLM", arg=arg)
        
        
def main(args=None) -> None:
    print('Starting interactive offboard control node...')
    rclpy.init(args=args)
    middleware = 'mavros'
    offboard_control = OffboardControl(middleware)

    # Create and start the ROS2 spin thread
    spin_thread = threading.Thread(target=lambda: rclpy.spin(offboard_control))
    spin_thread.daemon = True
    spin_thread.start()

    # Start the command interface
    cmd_interface = DroneCommandInterface(offboard_control)

    try:
        cmd_interface.cmdloop()
    except KeyboardInterrupt:
        print("Keyboard interrupt received, shutting down...")
    finally:
        offboard_control.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(e)

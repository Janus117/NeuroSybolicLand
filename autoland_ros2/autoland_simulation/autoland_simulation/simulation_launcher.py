#!/usr/bin/env python3

import os
import subprocess
import yaml
import signal
import threading
import time
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
import atexit


class SimulationLauncher(Node):
    def __init__(self):
        super().__init__('simulation_launcher')
        
        # Declare parameters
        self.declare_parameter('config_file', 'config/simulation_config.yaml')
        self.declare_parameter('launch_airsim', True)
        self.declare_parameter('launch_px4', True)
        self.declare_parameter('launch_qgc', False)
        self.declare_parameter('env', '')
        # Get configuration file path
        config_file = self.get_parameter('config_file').value
        
        # Try to find the config file in the package share directory
        package_share_dir = get_package_share_directory('autoland_simulation')
        config_path = os.path.join(package_share_dir, config_file)
        
        if not os.path.exists(config_path):
            self.get_logger().error(f"Config file not found at {config_path}")
            raise FileNotFoundError(f"Config file not found at {config_path}")
        
        # Load configuration
        self.config = self.load_config(config_path)
        self.get_logger().info(f"Loaded simulation configuration from {config_path}")
        
        # Override AirSim executable path if 'env' parameter is provided
        env_override = self.get_parameter('env').value
        if env_override and len(env_override) > 0 and 'airsim' in self.config:
            self.config['airsim']['executable_path'] = env_override
            self.get_logger().info(f"Overriding AirSim executable path with: {env_override}")

        # Initialize process dictionaries
        self.processes = {}
        self.output_threads = {}
        
        # Store process IDs
        self.px4_process = None
        
        # Register shutdown hooks
        atexit.register(self.cleanup_processes)
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        # Launch components based on parameters
        if self.get_parameter('launch_airsim').value:
            self.launch_component('airsim')
            
        if self.get_parameter('launch_px4').value:
            # Wait a bit for AirSim to initialize if it was launched
            if self.get_parameter('launch_airsim').value:
                time.sleep(5)
            self.launch_component('px4')
            
        if self.get_parameter('launch_qgc').value:
            # Wait a bit for PX4 to initialize if it was launched
            if self.get_parameter('launch_px4').value:
                time.sleep(2)
            self.launch_component('qgc')
        
        

        self.get_logger().info("Simulation environment launched successfully")
    
    def load_config(self, config_path):
        """Load configuration from YAML file."""
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)
    
    def launch_component(self, component_name):
        """Launch a simulation component."""
        self.get_logger().warn(f"LAUNCHING_COMPONENT {component_name}")
        if component_name not in self.config:
            self.get_logger().error(f"Component '{component_name}' not found in configuration")
            return False
        
        # If launching AirSim, kill any existing instances first
        if component_name == 'airsim':
            self.get_logger().info("Killing any existing AirSim processes...")
            try:
                subprocess.run(['pkill', '-9', '-f', 'AirSimEnv'], check=False)
                time.sleep(2)  # Wait for processes to fully terminate
            except Exception as e:
                self.get_logger().warn(f"Error killing existing AirSim processes: {e}")
        
        component_config = self.config[component_name]
        executable_path = component_config.get('executable_path')
        
        # if not executable_path or not os.path.exists(executable_path):
        #     self.get_logger().error(f"{component_name} executable not found at {executable_path}")
        #     return False
        
        # Prepare command
        cmd = []
        # Check if we need to use bash to execute
        if executable_path.endswith('.sh'):
            cmd = ["bash", executable_path]
        else:
            cmd = [executable_path]
        
        # Add additional arguments if specified
        if 'additional_args' in component_config:
            package_share_dir = get_package_share_directory('autoland_simulation')
            if "PACKAGE_PATH" in component_config['additional_args']:
                component_config['additional_args'] = component_config['additional_args'].replace("PACKAGE_PATH", package_share_dir)
            self.get_logger().info(f"Additional args for {component_name}: {component_config['additional_args']}")
            cmd.extend(component_config['additional_args'].split())
        
        # Set environment variables
        env = os.environ.copy()
        
        # Ensure DISPLAY is set
        if 'DISPLAY' not in env:
            env['DISPLAY'] = ':0'
        # Add component-specific environment variables
        if 'environment' in component_config:
            package_share_dir = get_package_share_directory('autoland_simulation')
            
            for key, value in component_config['environment'].items():
                # Replace placeholder with actual package path
                if isinstance(value, str) and "PACKAGE_PATH" in value:
                    value = value.replace("PACKAGE_PATH", package_share_dir)
                env[key] = value
        try:
            self.get_logger().warn(f"Launching {component_name}: {' '.join(cmd)}")
            
            # Get working directory
            cwd = os.path.dirname(executable_path)
            if 'working_directory' in component_config:
                cwd = component_config['working_directory']
                self.get_logger().info(f"Working directory: {cwd}")
            
            # Start process
            if component_name == 'px4':
                process = subprocess.Popen(
                    cmd,
                    env=env,
                    cwd=cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    shell=True,
                    preexec_fn=os.setsid  # Create a new process group
                )
                # Store the PX4 process specifically
                self.px4_process = process
            else:
                # For other components (like AirSim), use shell for .sh files
                use_shell = executable_path.endswith('.sh')
                # When using shell=True, command should be a string
                cmd_to_run = ' '.join(cmd) if use_shell else cmd
                self.get_logger().info(f"Final command for {component_name}: {cmd_to_run}")
                self.get_logger().info(f"Working directory: {cwd}")
                self.get_logger().info(f"Using shell: {use_shell}")
                process = subprocess.Popen(
                    cmd_to_run,
                    env=env,
                    cwd=cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    shell=use_shell,
                    preexec_fn=os.setsid if not use_shell else None  # Create a new process group
                )
            self.get_logger().info(f"{component_name} launched with PID: {process.pid}")
            
            # Store process
            self.processes[component_name] = process
            
            # Start monitoring the output
            output_thread = threading.Thread(
                target=self._monitor_output,
                args=(component_name, process),
                daemon=True
            )
            output_thread.start()
            self.output_threads[component_name] = output_thread
            
            return True
            
        except Exception as e:
            self.get_logger().error(f"Failed to launch {component_name}: {str(e)}")
            return False
    
    def _monitor_output(self, component_name, process):
        """Monitor and log process output."""
        # Monitor stdout
        for line in process.stdout:
            self.get_logger().info(f"{component_name} stdout: {line.strip()}")
        
        # Monitor stderr
        for line in process.stderr:
            self.get_logger().error(f"{component_name} stderr: {line.strip()}")
    
    def cleanup_processes(self):
        """Kill all child processes when the node is shutting down"""
        self.get_logger().info('Cleaning up processes...')
        
        # Kill PX4 process if it exists
        if self.px4_process and self.px4_process.poll() is None:
            self.get_logger().info('Terminating PX4 process...')
            self.px4_process.terminate()
            try:
                self.px4_process.wait(timeout=5)  # Wait up to 5 seconds
            except subprocess.TimeoutExpired:
                self.get_logger().warning('PX4 process did not terminate, forcing kill...')
                self.px4_process.kill()
        
        # Additional cleanup: kill any lingering PX4 processes by name
        try:
            subprocess.run(['pkill', '-f', 'px4'], check=False)
        except Exception as e:
            self.get_logger().error(f'Error killing PX4 processes: {e}')
    
    def signal_handler(self, sig, frame):
        """Handle termination signals"""
        self.get_logger().info(f'Received signal {sig}, shutting down...')
        self.cleanup_processes()
        # Allow normal ROS 2 shutdown to continue
        if sig == signal.SIGINT:
            raise KeyboardInterrupt
    
    def shutdown_simulation(self):
        """Terminate all simulation components."""
        self.get_logger().info("Shutting down simulation components...")
        
        # First, clean up PX4 processes
        self.cleanup_processes()
        
        # Shutdown in reverse order of startup
        components = list(self.processes.keys())
        for component_name in reversed(components):
            self.shutdown_component(component_name)
    
    def shutdown_component(self, component_name):
        """Terminate a specific simulation component."""
        if component_name not in self.processes:
            return
        
        process = self.processes[component_name]
        self.get_logger().info(f"Terminating {component_name} (PID: {process.pid})")
        
        try:
            # Kill the entire process group
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            
            # Wait for process to terminate
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.get_logger().warning(f"{component_name} did not terminate gracefully, forcing kill")
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception as e:
            self.get_logger().error(f"Error terminating {component_name}: {str(e)}")
        
        # Remove from processes dictionary
        del self.processes[component_name]


def main(args=None):
    rclpy.init(args=args)
    launcher = SimulationLauncher()
    
    try:
        rclpy.spin(launcher)
    except KeyboardInterrupt:
        pass
    finally:
        # Ensure all components are shut down
        launcher.shutdown_simulation()
        launcher.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
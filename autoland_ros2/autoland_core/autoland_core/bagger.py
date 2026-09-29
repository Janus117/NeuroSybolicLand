#!/usr/bin/env python3
# NOTE: this will store the files in the following folder format ./bags/Date_Time/bag/bag_0.db3.zstd
# when you want to play it back please run ros2 bag play ./bags/Date_time/bag rather than the individual db3 file,
# this will get rosbag to decode any that are encoded with zstd and then play them all.
import os
import sys
import rclpy
from rclpy.node import Node
import subprocess
from std_srvs.srv import Trigger
import datetime
from ament_index_python.packages import get_package_share_directory

class BaggerNode(Node):
    def __init__(self):
        super().__init__('bagger_node')
        self.declare_parameter('bag_folder', 'bags')
        self.declare_parameter('bag_prefix', 'bag')
        self.declare_parameter('topics', None)
        self.declare_parameter('split_size', 1000000000)  # Bytes 1GB
        self.declare_parameter('split_time',10) # seconds
        
        package_share = get_package_share_directory('autoland_core')
        storage_config_path = os.path.join(package_share, 'config', 'mcap-config.yaml')
        self.declare_parameter('storage_config_file', storage_config_path)  # Path to storage config file
        
        
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H-%M-%S')
        self.bag_folder = os.path.join(
            self.get_parameter('bag_folder').get_parameter_value().string_value,
            timestamp
        )
        self.bag_prefix = self.get_parameter('bag_prefix').get_parameter_value().string_value
        self.topics = self.get_parameter('topics').get_parameter_value().string_array_value
        self.split_size = self.get_parameter('split_size').get_parameter_value().integer_value
        self.split_time = self.get_parameter('split_time').get_parameter_value().integer_value
        self.storage_config_file = self.get_parameter('storage_config_file').get_parameter_value().string_value

        self.recording_process = None
        
        
        
    def start_recording(self):
        os.makedirs(self.bag_folder, exist_ok=True) # make the folder
        
        cmd = [
            'ros2', 'bag', 'record',
            '-o', os.path.join(self.bag_folder,self.bag_prefix),
            # '-b', str(self.split_size),
            '-d', str(self.split_time),
            '-s', 'mcap',
            '--storage-config-file', self.storage_config_file,
            # '--compression-mode', 'file',
            # '--compression-format','zstd',
        ]
        if self.topics:
            cmd += list(self.topics)
        else:
            cmd.append('-a')  # record all topics

        self.get_logger().info(f"Starting recording: {' '.join(cmd)}")
        
        self.recording_process = subprocess.Popen(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = BaggerNode()
    try:
        node.start_recording()
        # Keep the main thread alive while the recording process is running
        while node.recording_process.poll() is None:
            rclpy.spin_once(node, timeout_sec=1.0)
    except KeyboardInterrupt:
        pass
    finally:
        if node.recording_process is not None:
            node.recording_process.terminate()
            node.recording_process.wait()
        node.destroy_node()
        # rclpy.shutdown()
            
if __name__ == '__main__':
    main()

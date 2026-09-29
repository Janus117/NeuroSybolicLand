#!/usr/bin/env python3
"""
Mavros launch file for connecting to simulation 
"""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
import os
from ament_index_python.packages import get_package_share_directory
import yaml
def generate_launch_description():
    # Get the package directory
    pkg_dir = get_package_share_directory('autoland_description')
    
    # Get the configuration files
    pluginlists_yaml = os.path.join(pkg_dir, 'config', 'px4_pluginlists.yaml')
    config_yaml = os.path.join(pkg_dir, 'config', 'px4_config.yaml')
    
    autoland_description_pkg = get_package_share_directory('autoland_description')
    autoland_config_yaml = os.path.join(autoland_description_pkg, 'config', 'autoland_hitl_config.yaml')
    with open(autoland_config_yaml, 'r') as f:
        autoland_config = yaml.safe_load(f)
    # Declare arguments

    pluginlist_arg = DeclareLaunchArgument(
        'pluginlists_yaml',
        default_value=pluginlists_yaml,
        description='Whitelist of plugins to load'
    )
    config_yaml_arg = DeclareLaunchArgument(
        'config_yaml',
        default_value=config_yaml,
        description='Path to the configuration YAML file'
    )
    fcu_url_arg = DeclareLaunchArgument(
        'fcu_url',
        default_value='udp://:14540@'+ autoland_config['fcu_ip']+':'+str(autoland_config['fcu_port']),
        description='URL for connecting to the FCU'
    )
    
    gcs_url_arg = DeclareLaunchArgument(
        'gcs_url',
        default_value='udp://@' + autoland_config['gcs_ip']+':'+str(autoland_config['gcs_port']),
        description='URL for connecting to the GCS'
    )
    
    tgt_system_arg = DeclareLaunchArgument(
        'tgt_system',
        default_value='1',
        description='Target system ID'
    )
    
    tgt_component_arg = DeclareLaunchArgument(
        'tgt_component',
        default_value='1',
        description='Target component ID'
    )
    
    # MAVROS node
    mavros_node = Node(
        package='mavros',
        executable='mavros_node',
        output='screen',
        parameters=[
            LaunchConfiguration('pluginlists_yaml'),
            LaunchConfiguration('config_yaml'),
            {'fcu_url': LaunchConfiguration('fcu_url')},
            {'gcs_url': LaunchConfiguration('gcs_url')},
            {'tgt_system': LaunchConfiguration('tgt_system')},
            {'tgt_component': LaunchConfiguration('tgt_component')},
            {'use_sim_time': True},
        ],
        arguments=['--ros-args', '--log-level', 'info']
        
    )
    
    return LaunchDescription([
        pluginlist_arg,
        config_yaml_arg,
        fcu_url_arg,
        gcs_url_arg,
        tgt_system_arg,
        tgt_component_arg,
        mavros_node
    ])
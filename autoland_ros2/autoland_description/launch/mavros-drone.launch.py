#!/usr/bin/env python3
"""
Launch file for connecting MAVROS to a drone via the serial connection.
"""

import yaml #ty: ignore
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, EnvironmentVariable
import os
from ament_index_python.packages import get_package_share_directory
def generate_launch_description():
    pkg_dir = get_package_share_directory('autoland_description')
    pluginlists_yaml = os.path.join(pkg_dir, 'config', 'px4_pluginlists.yaml')
    config_yaml = os.path.join(pkg_dir, 'config', 'px4_config.yaml')


    autoland_description_pkg = get_package_share_directory('autoland_description')
    autoland_config_yaml = os.path.join(autoland_description_pkg, 'config', 'autoland_config.yaml')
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
        default_value= autoland_config['fcu_port']+':'+str(autoland_config['fcu_baud']),
        description='URL for connecting to the FCU'
    )
    
    gcs_url_arg = DeclareLaunchArgument(
        'gcs_url',
        default_value='udp://@localhost:14550',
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
        

        ],
        remappings=[
            ('/mavros/local_position/pose', '/mavros/local_position/pose'),
            # Add other remappings as needed
        ]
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

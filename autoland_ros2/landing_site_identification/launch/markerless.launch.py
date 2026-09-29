import os
from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler

import yaml

def load_yaml_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def generate_launch_description():
    launch_description = []   
    # use_sim_time = LaunchConfiguration('use_sim_time', default='false')
    
    # launch_description.append([
    #     DeclareLaunchArgument(
    #         'use_sim_time',
    #         default_value='false',
    #         description='Use simulation time if true'
    #     ),
    # ])
    
    landing_site_identification_node = Node(
       package='landing_site_identification',
       executable='markerless_landing_node',
       name='markerless_landing_node',
       output='screen',
       parameters=[
        #    {'use_sim_time': use_sim_time},
        #    {'model_type': 'oneformer'},
       ],
   )

    launch_description.append(landing_site_identification_node)
    return(LaunchDescription(launch_description))

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
from launch.actions import OpaqueFunction
import yaml


def load_yaml(context, yaml_file_path):
    config = {}
    if os.path.exists(yaml_file_path):
        with open(yaml_file_path, 'r') as f:
            config = yaml.safe_load(f)
    return config


def launch_setup(context, *args, **kwargs):
    # Get the package share directory
    package_share_dir = get_package_share_directory('autoland_simulation')
    
    # Get config file name from launch configuration
    config_file_name = LaunchConfiguration('config_file').perform(context)
    
    # Load config from YAML file
    config_file = os.path.join(package_share_dir, 'config', config_file_name)
    config = load_yaml(context, config_file)
    
    # Extract parameters from config with defaults if not present
    camera_name = config.get('camera_name', LaunchConfiguration('camera_name').perform(context))
    depth_image_topic = config.get('depth_image_topic', LaunchConfiguration('depth_image_topic').perform(context))
    camera_info_topic = config.get('camera_info_topic', LaunchConfiguration('camera_info_topic').perform(context))
    point_cloud_topic = config.get('point_cloud_topic', LaunchConfiguration('point_cloud_topic').perform(context))
    queue_size = config.get('queue_size', 10)
    use_exact_sync = config.get('use_exact_sync', True)
    frame_id = config.get('frame_id', LaunchConfiguration('frame_id').perform(context))

    # Depth image to point cloud converter node
    return [Node(
        package='depth_image_proc',
        executable='point_cloud_xyz_node',
        name='depth_to_pointcloud_converter',
        namespace=camera_name,
        output='screen',
        remappings=[
            ('image_rect', depth_image_topic),
            ('camera_info', camera_info_topic),
            ('points', point_cloud_topic),
        ],
        parameters=[{
            'queue_size': queue_size,
            'use_exact_sync': use_exact_sync,
            'frame_id': frame_id,
        }],
    )]


def generate_launch_description():
    return LaunchDescription([
        # Launch arguments (used as fallbacks if not in config file)
        DeclareLaunchArgument(
            'config_file',
            default_value='sitl.yaml',
            description='Configuration file name in the config directory'
        ),
        
        DeclareLaunchArgument(
            'camera_name',
            default_value='camera',
            description='Camera namespace'
        ),
        
        DeclareLaunchArgument(
            'depth_image_topic',
            default_value='depth/image_rect_raw',
            description='Topic for the input depth image'
        ),
        
        DeclareLaunchArgument(
            'camera_info_topic',
            default_value='depth/camera_info',
            description='Topic for the camera info'
        ),
        
        DeclareLaunchArgument(
            'point_cloud_topic',
            default_value='depth/points',
            description='Output topic for the point cloud'
        ),

        DeclareLaunchArgument(
            'frame_id',
            default_value='forward_custom_optical',
            description='Frame ID for the output point cloud'
        ),
        # Use OpaqueFunction to load config and create nodes
        OpaqueFunction(function=launch_setup),
    ])
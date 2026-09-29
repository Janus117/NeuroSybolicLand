"""Launch file for the Octomap server in ROS2."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # Launch arguments
        DeclareLaunchArgument(
            'frame_id',
            default_value='map',
            description='Frame ID for the octomap'
        ),
        
        DeclareLaunchArgument(
            'resolution',
            default_value='0.3',
            description='Resolution of the octomap in meters'
        ),
        
        DeclareLaunchArgument(
            'sensor_model_max_range',
            default_value='15.0',
            description='Maximum range of the sensor in meters'
        ),
        
        DeclareLaunchArgument(
            'pointcloud_topic',
            default_value='/autoland/perception/point_cloud',
            description='Topic for the input point cloud'
        ),
        
        # Octomap server node
        Node(
            package='octomap_server',
            executable='octomap_server_node',
            name='octomap_server',
            output='screen',
            parameters=[{
                'frame_id': LaunchConfiguration('frame_id'),
                'resolution': LaunchConfiguration('resolution'),
                'sensor_model.max_range': LaunchConfiguration('sensor_model_max_range'),
                'latch': True,
                'filter_ground': True,
                'ground_filter.distance': 0.04,
                'ground_filter.angle': 0.15,
                'ground_filter.plane_distance': 0.07,
                'compress_map': True,
                'incremental_2D_projection': False,
            }],
            remappings=[
                ('cloud_in', LaunchConfiguration('pointcloud_topic')),
            ],
        ),
    ])
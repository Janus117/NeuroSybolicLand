from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    return LaunchDescription([
        # Map to world_ned transform
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='map_to_world_ned',
            arguments=['0', '0', '0', '0.7071', '0.7071', '0', '0', 'map', 'world_ned'],
            parameters=[{
                'use_sim_time': use_sim_time
            }]
        ),
        
        # Camera transforms
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='cam1_broadcaster',
            arguments=['0.35', '0', '0', '0', '0', '0', '1', 'base_link', 'forward_camera'],
            parameters=[{
                'use_sim_time': use_sim_time
            }]
        ),
        
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='cam2_broadcaster',
            arguments=['0', '0', '0.35', '0', '0', '0', '1', 'base_link', 'downward_camera'],
            parameters=[{
                'use_sim_time': use_sim_time
            }]
        ),

        # NED to ENU conversion transform (map to odom)
        # 90 degree rotation around Z axis followed by 180 degree rotation around X axis
        # This quaternion represents the combined rotation
        # Node(
        #     package='tf2_ros',
        #     executable='static_transform_publisher',
        #     name='map_to_odom_broadcaster',
        #     # Arguments: x y z qx qy qz qw parent_frame child_frame
        #     arguments=['0', '0', '0', '0', '0', '0', '1', 'map', 'odom'],
        #     parameters=[{
        #         'use_sim_time': use_sim_time
        #     }]
        # ),


        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='map_to_world_broadcaster',
            # Arguments: x y z qx qy qz qw parent_frame child_frame
            arguments=['0', '0', '0', '0', '0', '0', '1', 'map', 'world'],
            parameters=[{
                'use_sim_time': use_sim_time
            }]
        ),

        # Base link transform
        # Node(
        #     package='tf2_ros',
        #     executable='static_transform_publisher',
        #     name='base_link_broadcaster',
        #     arguments=['0', '0', '0', '0', '0', '0', '1', 'odom', 'base_link'],
        #     parameters=[{
        #         'use_sim_time': use_sim_time
        #     }]
        # ),


    ])
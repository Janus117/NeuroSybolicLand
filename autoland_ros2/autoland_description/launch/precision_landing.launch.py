from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    # Get the package share directory
    pkg_share = get_package_share_directory('marker_detection')
    
    # Declare launch arguments
    use_fixed_position = LaunchConfiguration('use_fixed_position')
    fixed_x = LaunchConfiguration('fixed_x')
    fixed_y = LaunchConfiguration('fixed_y')
    fixed_z = LaunchConfiguration('fixed_z')
    
    # Declare the launch arguments
    declare_use_fixed_position = DeclareLaunchArgument(
        'use_fixed_position',
        default_value='true',
        description='Whether to use a fixed landing position'
    )
    
    declare_fixed_x = DeclareLaunchArgument(
        'fixed_x',
        default_value='2.0',
        description='Fixed X position for landing'
    )
    
    declare_fixed_y = DeclareLaunchArgument(
        'fixed_y',
        default_value='2.0',
        description='Fixed Y position for landing'
    )
    
    declare_fixed_z = DeclareLaunchArgument(
        'fixed_z',
        default_value='0.0',
        description='Fixed Z position for landing'
    )
    
    
    # Define the precision landing node with conditional arguments
    precision_landing_node = Node(
        package='autoland_core',
        executable='precision_landing_node',
        name='precision_landing_node',
        condition='if use_fixed_position',
        arguments=['--position', fixed_x, fixed_y, fixed_z],
        # parameters=[
        #     os.path.join(pkg_share, 'config/params_sitl.yaml')
        # ],
        output='screen'
    )
    
    # Define the precision landing node without fixed position
    # precision_landing_node_no_fixed = Node(
    #     package='autoland_core',
    #     executable='precision_landing_node',
    #     name='precision_landing_node',
    #     condition='unless use_fixed_position',
    #     parameters=[
    #         os.path.join(pkg_share, 'config/params_sitl.yaml')
    #     ],
    #     output='screen'
    # )
    
    return LaunchDescription([
        declare_use_fixed_position,
        declare_fixed_x,
        declare_fixed_y,
        declare_fixed_z,
        precision_landing_node,
        # precision_landing_node_no_fixed
    ])
from launch import LaunchDescription
from launch_ros.actions import Node, SetParameter
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler, IncludeLaunchDescription
from launch.event_handlers import OnProcessExit
from ament_index_python.packages import get_package_share_directory
import os
import subprocess
import atexit
import importlib
import sys
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import TimerAction
import shutil


# Detect ROS 2 version and import appropriate modules

def get_ros_version():
    """Get the ROS 2 version (foxy, galactic, humble, etc.)"""
    try:
        # Try to get version from environment variable
        ros_distro = os.environ.get('ROS_DISTRO', '').lower()
        if ros_distro:
            return ros_distro

        # Alternative method: check installed packages
        import rclpy
        version = rclpy.__version__
        if version.startswith('1.0.') or version.startswith('1.1.'):
            return 'foxy'
        elif version.startswith('1.2.'):
            return 'galactic'
        elif version.startswith('1.3.'):
            return 'humble'
        else:
            return 'unknown'
    except Exception:
        return 'unknown'


# Import appropriate modules based on ROS version
ros_version = get_ros_version()
print(f"Detected ROS 2 version: {ros_version}")

# Try to import OnShutdown (available in newer ROS 2 versions)
try:
    from launch.actions import OnShutdown

    has_on_shutdown = True
    print("OnShutdown is available - using newer ROS 2 event handlers")
except ImportError:
    has_on_shutdown = False
    print("OnShutdown is not available - using Foxy-compatible event handlers")


def generate_launch_description():
    # Register cleanup function to run at exit
    atexit.register(cleanup_px4_and_airsim)

    # Get the package share directory
    pkg_share = get_package_share_directory('autoland_simulation')

    # Default config file
    default_config_file = os.path.join('config', 'simulation_config.yaml')
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    # Declare launch arguments
    config_file_arg = DeclareLaunchArgument(
        'config_file',
        default_value=default_config_file,
        description='Path to the simulation configuration file'
    )

    # Declare launch arguments
    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='true',
        description='Whether to start RViz'
    )

    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config',
        default_value=os.path.join(pkg_share, 'config', 'sitl.rviz'),
        description='Path to RViz config file'
    )

    launch_airsim_arg = DeclareLaunchArgument(
        'launch_airsim',
        default_value='true',
        description='Whether to launch AirSim'
    )

    launch_px4_arg = DeclareLaunchArgument(
        'launch_px4',
        default_value='true',
        description='Whether to launch PX4'
    )

    launch_qgc_arg = DeclareLaunchArgument(
        'launch_qgc',
        default_value='true',
        description='Whether to launch QGroundControl'
    )

    env_arg = DeclareLaunchArgument(
        'env',
        default_value='',
        description='Override AirSim executable path'
    )

    # Launch RViz2 conditionally
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time
        }],
        condition=IfCondition(LaunchConfiguration('use_rviz'))
    )

    cleanup_process_for_event_handler = ExecuteProcess(
        cmd=['echo', 'Triggering cleanup via event handler if needed...'],  # Dummy command
        output='screen',
        name='cleanup_trigger'  # Renamed to avoid confusion
    )

    static_transform_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(pkg_share, 'launch', 'static_transform.launch.py')
        ]),
        # Correct the format of launch_arguments
        launch_arguments={
            'use_sim_time': use_sim_time,
            'config_file': 'sitl.yaml'
        }.items()
    )

    depth_image_convert_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(pkg_share, 'launch', 'depth_image_converter.launch.py')
        ]),
        launch_arguments={
            'use_sim_time': use_sim_time
        }.items()
    )
    # Get the airsim_ros_pkg share directory
    airsim_pkg_share = get_package_share_directory('airsim_ros_pkgs')

    # Include the airsim bridge launch file from the airsim_ros_pkg package
    # Include the airsim bridge launch file with a delay
    airsim_bridge_launch_with_delay = TimerAction(
        period=5.0,  # Delay in seconds before launching
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([
                    os.path.join(airsim_pkg_share, 'launch', 'airsim_node.launch.py')
                ]),
                # Correct the format of launch_arguments
                launch_arguments={
                    'use_sim_time': use_sim_time,
                    'publish_clock': 'true'
                }.items()
            )
        ]
    )

    image_publisher_node_with_delay = TimerAction(
        period=5.0,  # Delay in seconds before launching
        actions=[
            Node(
                package='airsim_ros_pkgs',
                executable='image_publisher_node',
                name='image_publisher_node',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time
                }]
            )
        ]
    )

    # Create the node
    simulation_launcher_node = Node(
        package='autoland_simulation',
        executable='simulation_launcher',
        name='simulation_launcher',
        output='screen',
        parameters=[{
            'config_file': LaunchConfiguration('config_file'),
            'launch_airsim': LaunchConfiguration('launch_airsim'),
            'launch_px4': LaunchConfiguration('launch_px4'),
            'launch_qgc': LaunchConfiguration('launch_qgc'),
            'env': LaunchConfiguration('env'),
            'use_sim_time': use_sim_time
        }],
        arguments=["--ros-args","--log-level","warn"],
        emulate_tty=True,
    )

    # Create a cleanup process
    # cleanup_process = ExecuteProcess(
    #     cmd=['ros2', 'run', 'autoland_simulation', 'cleanup_px4'],
    #     output='screen',
    #     name='cleanup_px4'
    # )

    # Create event handler based on what's available
    if has_on_shutdown:
        cleanup_event = RegisterEventHandler(
            event_handler=OnShutdown(
                on_shutdown=[cleanup_process_for_event_handler]  # atexit handles the actual cleanup
                # on_shutdown=[] # Let atexit handle cleanup
            )
        )
    else:
        cleanup_event = RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=simulation_launcher_node,
                on_exit=[cleanup_process_for_event_handler]  # atexit handles the actual cleanup
                # on_exit=[] # Let atexit handle cleanup
            )
        )

    # Build the list of launch actions
    launch_actions = [
        SetParameter(name='use_sim_time', value=use_sim_time),  # <- global
        config_file_arg,
        use_rviz_arg,
        rviz_config_arg,
        launch_airsim_arg,
        launch_px4_arg,
        launch_qgc_arg,
        env_arg,
        simulation_launcher_node,
        rviz_node,
        static_transform_launch,
        airsim_bridge_launch_with_delay,
        image_publisher_node_with_delay,
        cleanup_event,  # Keep event handler structure if needed for other ROS events
        depth_image_convert_launch
    ]

    # Add MicroXRCEAgent node if it was found
    # if microros_agent_node:
    #     launch_actions.insert(6, microros_agent_node) # Insert before simulation_launcher_node or adjust order as needed

    return LaunchDescription(launch_actions)


def cleanup_px4_and_airsim():
    """Cleanup function to kill any lingering PX4 processes"""
    try:
        subprocess.run(['pkill', '-f', 'px4'], check=False)
        subprocess.run(['pkill','-f','AirSimEnv'], check=False)
    except Exception as e:
        print(f"Error during cleanup: {e}")

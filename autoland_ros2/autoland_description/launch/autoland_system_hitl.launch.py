import os
from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from launch.event_handlers import OnShutdown
from launch.actions import ExecuteProcess
from launch.actions import TimerAction
from launch.conditions import IfCondition
import shutil
import yaml




def generate_launch_description():
    # Get package directories
    autoland_description_pkg = get_package_share_directory('autoland_description')
    marker_detection_pkg = get_package_share_directory('marker_detection')
    autoland_perception_pkg = get_package_share_directory('autoland_perception')
    ego_planner_pkg = get_package_share_directory('ego_planner')
    # 

    # Launch arguments
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    # Read config file
    autoland_config_yaml = os.path.join(autoland_description_pkg, 'config', 'autoland_hitl_config.yaml')
    with open(autoland_config_yaml, 'r') as f:
        autoland_config = yaml.safe_load(f)


    # Initialize launch components
    launch_components = []

    # Add common components
    launch_components.extend([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use simulation time if true'
        ),
    ])

    # MAVROS configuration
    # pluginlists_yaml = os.path.join(autoland_description_pkg, 'config', 'px4_pluginlists.yaml')
    # config_yaml = os.path.join(autoland_description_pkg, 'config', 'px4_config.yaml')
    mavros_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                autoland_description_pkg,
                'launch',
                'mavros-hitl.launch.py'
            ])
        ])
    )
    launch_components.append(mavros_launch)
    
    

    # Add other nodes
    marker_detector_node = Node(
        package='marker_detection',
        executable='marker_detector',
        name='marker_detector',
        output='screen',
        parameters=[
            {'use_sim_time': use_sim_time},
            {'config_file': os.path.join(marker_detection_pkg, 'config', 'params_hil.yaml')}
        ],
    )
    #launch_components.append(marker_detector_node)

    landing_site_identification_node = Node(
       package='landing_site_identification',
       executable='markerless_landing_node',
       name='markerless_landing_node',
       output='screen',
       parameters=[
           {'use_sim_time': use_sim_time},
       ],
   )

    launch_components.append(landing_site_identification_node)

    octomap_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                autoland_perception_pkg,
                'launch',
                'octomap.launch.py'
            ])
        ]),
        launch_arguments={
            'frame_id': 'map',
            'resolution': '0.3',
            'sensor_model_max_range': '15.0',
            'pointcloud_topic': autoland_config['pointcloud_topic'],
        }.items()
    )
    launch_components.append(octomap_launch)

    ego_planner_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                ego_planner_pkg,
                'launch',
                'single_run_in_airsim.launch.py'
            ])
        ]),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'odom_topic': autoland_config['odom_topic'],
        }.items()
    )
    launch_components.append(ego_planner_launch)
    
    # ---------------------------- Realsense camera configuration ----------------------------
    # #NOTE that getting the realsense cameras to work correctly with this may require installing the realsense libUVC installation https://github.com/IntelRealSense/librealsense/blob/master/doc/libuvc_installation.md
    # realsense_pkg = get_package_share_directory('realsense2_camera')
    # realsense_config = os.path.join(autoland_description_pkg, "config", "downward_cam.yaml")
    # realsense_launch = IncludeLaunchDescription(
    #   PythonLaunchDescriptionSource([
    #         PathJoinSubstitution([
    #             realsense_pkg,
    #             'examples',
    #             'launch_params_from_file',
    #             'rs_launch_get_params_from_yaml.py'
    #         ])
    #     ]),
    #     launch_arguments={
    #         'config_file':realsense_config
    #         ,'camera_name': 'downward'
    #         ,"camera_namespace": 'camera'
    #     }.items()
    # )
    # launch_components.append(realsense_launch)
    

    # forward_realsense_config = os.path.join(autoland_description_pkg, "config", "forward_cam.yaml")
    # forward_realsense_launch = IncludeLaunchDescription(
    #   PythonLaunchDescriptionSource([
    #         PathJoinSubstitution([
    #             realsense_pkg,
    #             'examples',
    #             'launch_params_from_file',
    #             'rs_launch_get_params_from_yaml.py'
    #         ])
    #     ]),
    #     launch_arguments={
    #         'config_file':forward_realsense_config
    #         ,'camera_name': 'forward'
    #         ,"camera_namespace": 'camera'
    #     }.items()
    # )
    # launch_components.append(forward_realsense_launch)
    # ------------------------------ Static Transform Publisher ------------------------------

    # static_transform_node = Node(
    #     package='tf2_ros',
    #     executable='static_transform_publisher',
    #     name='static_transform_publisher',
    #     output='screen',
    #     arguments=[
    #         '-0.15', '0', '-0.15',  # x, y, z
    #         '3.1415', '1.5707', '0',  # roll, pitch, yaw
    #         #ROS1  -0.15 0 -0.15 0.7071 0 -0.7071 0
    #         'odom',  # parent frame
    #         'downward_link'  # child frame
    #     ],
    #     parameters=[
    #         {'use_sim_time': use_sim_time},
    #     ]
    # )
    # launch_components.append(static_transform_node)

    # static_forward_transform_node = Node(
    #     package='tf2_ros',
    #     executable='static_transform_publisher',
    #     name='static_transform_publisher',
    #     output='screen',
    #     arguments=[
    #         '0.1', '0', '-0.15',  # x, y, z
    #         '0', '0', '0',  # roll, pitch, yaw
    #         #ROS1  0.1 0 -0.15 0 0 0 1
    #         'odom',  # parent frame
    #         'forward_link'  # child frame
    #     ],
    #     parameters=[
    #         {'use_sim_time': use_sim_time},
    #     ]
    # )
    # launch_components.append(static_forward_transform_node)

    # static_odom_transform_node = Node( 
    #     #! this publisher is used to publish the static transform between map and odom frames ONCE, 
    #     #! it should be overridden once mavros starts publishing its own transform.
    #     package='tf2_ros',
    #     executable='static_transform_publisher',
    #     name='static_transform_publisher',
    #     output='screen',
    #     arguments=[
    #         '0', '0', '0',  # x, y, z
    #         '0', '0', '0',  # roll, pitch, yaw
    #         # -0.15 0 -0.15 0.7071 0 -0.7071 0
    #         'map',  # parent frame
    #         'odom'  # child frame
    #     ],
    #     parameters=[
    #         {'use_sim_time': use_sim_time},
    #     ]
    # )
    # launch_components.append(static_odom_transform_node)

    # ompl_planner_node = Node(
    #     package='ompl_planner',
    #     executable='ompl_planner_node',
    #     name='ompl_planner_node',
    #     output='screen',
    #     parameters=[
    #         {'use_sim_time': use_sim_time},
    #     ],
    # )
    # launch_components.append(ompl_planner_node)

    
    # JTOP statistics node
    jtop_node = Node(
        package='ros2_jetson_stats',
        executable='ros2_jtop',
        name='jetson_stats',
        namespace='jtop',
        output='screen',
        parameters=[
            {'use_sim_time': use_sim_time},
        ]
    )
    launch_components.append(jtop_node)



    rosbag_node = Node(
        package='autoland_core',
        executable='bagger_node',
        name='ros_bagger',
        output='screen',
        arguments=[],
        parameters=[{"topics": ["markerless_landing_node/logging","/jtop/diagnostics",]}],
        condition=IfCondition(LaunchConfiguration('bag', default='true'))
    )

    launch_components.append(
        DeclareLaunchArgument(
            'bag',
            default_value='true',
            description='Whether to run the bagger node'
        )
    )
    launch_components.append(rosbag_node)

    


    # Create and return the launch description
    return LaunchDescription(launch_components)

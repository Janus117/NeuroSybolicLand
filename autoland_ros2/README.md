

# ROS2 Autoland System

## Source snapshot

This directory contains the supplied `hitl` working-tree snapshot from
[`MQ-Drone-Landing/autoland_ros2`](https://github.com/MQ-Drone-Landing/autoland_ros2),
based on commit `68119ab`. The original source and
bundled third-party license files are retained. Git history, local editor files,
runtime logs, and archived TPH-YOLO training outputs are not included; the model
files supplied under the package configuration directories are included.

The original `vision_opencv` submodule was absent from the supplied directory and
is not included in this snapshot. `autoland_simulation/Facades.zip` was only a Git
LFS pointer; its 397 MB archive was not available locally and is also omitted.
An AirSim environment must be obtained separately before running the simulator.
The ROS 2 build, simulator, and hardware
workflows have not been validated as part of this import.

this system is an adaption of the original autoland system for ROS2
it attemps to simplify the system by merging the many repositories into a smaller number to improve 






# Installation

Source paths below are relative to `NeuroSymbolicLand/autoland_ros2/` unless
otherwise specified.

## Install ROS2
https://docs.ros.org/en/humble/Installation.html

## Build AirSim (on GCS if running HITL or SITL)
1. Clone the modified airsim: `git clone https://github.com/MQ-Drone-Landing/MQ-AirSim.git`
2. Copy the modified airsim package into it: `cp modified_airsim_ros2/airsim_ros_pkgs <airsim_path>/ros2` (*make sure you delete the old one*)
2. `cd <airsim path>`
3. `./setup.sh`
4. `./build.sh`
5. build the ros package `cd ros2 ; colcon build && . install/setup.bash`
6. `"source <airsim_path>/ros2/install/setup.bash >> ~/.bashrc"`


## Build PX4 ( on GCS if running HITL or SITL)
https://microsoft.github.io/AirSim/px4_sitl/ 

## Download QGroundControl ( on GCSif running HITL or SITL)
https://docs.qgroundcontrol.com/master/en/qgc-user-guide/getting_started/download_and_install.html

## Dependencies
### ROS
```bash
sudo apt-get install libarmadillo-dev ros-humble-geographic-msgs ros-humble-octomap ros-humble-octomap-msgs ros-humble-pcl-ros ros-humble-mavros ros-humble-mavros-msgs ros-humble-mavros-extras ros-humble-depth-image-proc ros-humble-octomap-server ros-humble-tf-transformations ros-humble-laser-geometry ros-humble-vision-msgs
sudo /opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh
```

### Python
```bash
pip install onnxruntime-gpu scikit-image shapely pandas msgpack-rpc-python pyquaternion pygame tensorflow "numpy==1.26.1" scikit-image shapely sortedcontainers
```
#### Jetson Wheel Files for specific packages

- install onnxruntime `1.19.0` for your specific python version from here [ONNX Runtime](https://elinux.org/Jetson_Zoo#ONNX_Runtime)
- install cuSPARSELt [download instructions](https://developer.nvidia.com/cusparselt-downloads?target_os=Linux&target_arch=aarch64-jetson&Compilation=Native&Distribution=Ubuntu&target_version=22.04&target_type=deb_local)
- install cudnn for your specific cuda and jetpack version [download instructions](https://developer.nvidia.com/rdp/cudnn-archive)
-  install pytorch `2.5.0` from here [nvidia pytorch download](https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/)
- install torchvision `0.20.0` from here [torchvision repository](https://github.com/pytorch/vision/releases/tag/v0.20.0)
```
wget https://nvidia.box.com/shared/static/6l0u97rj80ifwkk8rqbzj1try89fk26z.whl
```


Install AirSim Python library
1. `cd <airsim_path>/PythonClient`
2. `pip install -e .`

## Build Autoland ROS2
1. Clone the project
```bash
    mkdir ~/ros2/ws/src -p && cd ~/ros2/ws/src
    git clone git@github.com:Janus117/NeuroSymbolicLand.git
    git clone git@github.com:PX4/px4_msgs.git
```

2. Copy `airsim_ros_pkgs` and `airsim_interfaces` from `<airsim_path>/ros2/src` to `src`
3. Modify `airsim_ros_pkgs/CMakeLists.txt` Line 26 to `<airsim_path>`
4. Modify `autoland_simulation/config/simulation_config.yaml` to set correct px4 and qgc path
6. Deactivate anaconda env if it is used
7. Open a terminal
```
cd ~/ros2/ws
source /opt/ros/humble/setup.bash
colcon build
```

*Notice*
1. Everytime you make any change of the code in the project, rebuild to update:
`colcon build`

# Running
Deactivate anaconda env in all terminals if it is used
> [!NOTE]
> when running this multiple times, if it fails to start, make sure you kill all `px4` and `AirSimEnv` processes `pkill px4 && pkill AirSimEnv`
1. In terminal 1:
```bash
source install/setup.bash  
ros2 launch autoland_simulation simulation_launcher.launch.py env:=<airsim_env_path>
```

2. In terminal 2:
```bash
source install/setup.bash 
ros2 launch autoland_description autoland_system.launch.py
```

3. In terminal 3:
```bash
source install/setup.bash 
ros2 run autoland_simulation scenario_creator
```
The script is used to manually add a marker into the airsim environment. Once the marker is added, the script can be closed.

4. In terminal 3:
```bash
ros2 run autoland_core cli
```

The script will open a command line tool to control the drone. The commands include:
1. takeoff
2. move <x> <y> <z>
3. land
4. prec_land

*Notice*:

1. prec_land works when a marker is detected. 
2. (x, y, z) in move command is in ENU coordinate system

## Load customized scenario in AirSim environment
1. `cd ~/ros2/ws/src/NeuroSymbolicLand/autoland_ros2/scripts`
2. `python load_scenario.py`

*Notice*

1. If the script doesn't work, make sure you installed the airsim python library following Installation instruction.
2. The position (x, y, z) in the scenario file is in NED coordinate system. For example *(0, 10, -10)* in the scenario file is corresponding to *(10, 0, 10)* in `move` command in the `cli` script.  

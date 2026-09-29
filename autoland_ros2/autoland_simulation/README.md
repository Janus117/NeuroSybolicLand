# Autoland Simulation


contains code relating to running the system connected to the Airsim simulation.
> [!NOTE]  
>  None of this code should be asked to run during real life flight tests.


## Running 

to run source the files after installation and run the simulation via

> [!NOTE]
> ensure the paths to airsim, the environment variable and q ground control (if using) are correct in the  [simulation config file](/config/simulation_config.yaml)
```bash
ros2 launch autoland_simulation simulation_launcher.launch.py 
```


## Installation

1. install environment

Obtain a compatible AirSim environment separately and set its executable path in
[`config/simulation_config.yaml`](config/simulation_config.yaml).

`Facades.zip` is not bundled in this repository: the supplied source contained
only its Git LFS pointer, without the 397 MB archive. Running `git lfs pull` in
this repository will not download it. Consult the
[original project](https://github.com/MQ-Drone-Landing/autoland_ros2) for the asset
and any access requirements.

2. install Airsim
> [!WARNING]
> Airsim is no longer being updated by microsoft as of 2022, thus its not designed to work with either ubuntu `22.04` or `24.04`, to fix it you need to modify the clang version, update the cpp version and remove references to some old packages. I've updated the required files and put them inside the `airsim_22_04_files` folder, you should be able to copy all files into the airsim folder overriding existing files. `cp -rf airsim_22_04_files/* {AirSim folder}`

```
wget -qO- https://packages.lunarg.com/lunarg-signing-key-pub.asc | sudo tee /etc/apt/trusted.gpg.d/lunarg.asc
sudo wget -qO /etc/apt/sources.list.d/lunarg-vulkan-jammy.list http://packages.lunarg.com/vulkan/lunarg-vulkan-jammy.list
sudo apt update
sudo apt install vulkan-utility-libraries libunwind-dev libstdc++-12-dev -y
cd AirSim
bash setup.sh
bash build.sh
```
>[!NOTE]
>  you may not need to install the UnrealEngine as its very large.
- [installation instructions](https://microsoft.github.io/AirSim/build_linux/)

3. install PX4 Autopilot
```
cd ~/Documents && git clone https://github.com/PX4/PX4-Autopilot.git -b release/1.15
```
4. update the `simulation_config.yaml` file with the paths to the `px4` `airsim` and `qgc` executables

   [simulation_config](config/simulation_config.yaml)

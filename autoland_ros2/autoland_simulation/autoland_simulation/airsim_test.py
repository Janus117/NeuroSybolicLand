import airsim
import rclpy
import pprint




# connect to the AirSim simulator
client = airsim.MultirotorClient()
client.confirmConnection()


vehicle_names = client.listVehicles()

veh = vehicle_names[0]
client.enableApiControl(True)
print(veh)
# client.armDisarm(True)
client.takeoffAsync()
pos = airsim.KinematicsState()
pos.position = airsim.Vector3r(10,3,-20)
pos.linear_velocity = airsim.Vector3r(0,0,0)
pos.linear_acceleration = airsim.Vector3r(0,0,0)
client.simPause(True)
client.simSetKinematics(pos,ignore_collision=True)

client.simPause(False)
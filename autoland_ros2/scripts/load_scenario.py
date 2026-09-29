import airsim
import json
from airsim.scenario_generation.scenario_manager import ScenarioManager
from airsim.scenario_generation.scenario import Scenario
import os
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_file", type=str, default="scenario_files/example.json")
    args = parser.parse_args()

    json_file = args.json_file
    print('scenario json_file: ', json_file)
    client = airsim.MultirotorClient()
    scenario = Scenario()
    scenario.load_from_json(json_file)
    scenario.tp_marker.pose.position.z_val = -scenario.tp_marker.pose.position.z_val
    drone_start_pose = scenario.drone_start_pose
    actual_height = client.simGetGroundHeight(drone_start_pose.position.x_val, drone_start_pose.position.y_val)
    drone_start_pose.position.z_val = actual_height - 1
    scenario.drone_start_pose = drone_start_pose
    print('drone_start_pose: ', scenario.drone_start_pose)
    print('tp_marker position: ({}, {}, {})'.format(scenario.tp_marker.pose.position.x_val, scenario.tp_marker.pose.position.y_val, scenario.tp_marker.pose.position.z_val))
    scenario_manager = ScenarioManager(client)
    scenario_manager.set_scenario(scenario)
    scenario_manager.load_scenario()
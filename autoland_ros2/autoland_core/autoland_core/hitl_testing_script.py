# airsim_weather_randomizer.py
import random
from typing import Dict, Tuple

import airsim
from airsim import Vector3r, Pose  # Pose imported for parity with your snippet (not used)
from autoland_core.offboard_control_node import OffboardControl
from autoland_core.cli import DroneCommandInterface
import threading
import rclpy
import time

NUM_REPETITIONS = 5
NUM_WEATHER_CONDITIONS = 3
NUM_POSITIONS = 8

RANGE = 20
ALTITUDE = 15
ALTITUDE_RANGE = 5

# LOGIC TYPES
SCALLOP = "scallop"
RULES = "neurosym"
LLM = "llm"
OPTICAL_FLOW = "optical_flow"
# -------------------------
# Connection (caller can also pass their own client)
# -------------------------
client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(True,"Copter")
client.armDisarm(True)


# -------------------------
# Exposed keys (术语 English name)
# -------------------------
WEATHER_KEYS = [
    "rain",  # 雨量 (rain)
    "road_wetness",  # 路面湿度 (road wetness)
    "snow",  # 降雪 (snow)
    "road_snow",  # 路面积雪 (road snow)
    "maple_leaf",  # 枫叶飘落 (maple leaf)
    "road_leaf",  # 路面落叶 (road leaf)
    "dust",  # 扬尘 (dust)
    "fog",  # 雾 (fog)
    "wind",  # 风 (wind; physical wind vector via simSetWind)
]


# -------------------------
# Core apply function (from your snippet, with safe clamps)
# -------------------------
def apply_weather(client: airsim.MultirotorClient, params: Dict[str, float], wind_max_ms: float = 10.0):
    """Enable AirSim weather and apply scalar params in [0,1]. Also sets a wind vector (+X)."""
    client.simEnableWeather(True)
    
    wp = airsim.WeatherParameter
    mapping = {
        "rain": wp.Rain,
        "road_wetness": wp.Roadwetness,
        "snow": wp.Snow,
        "road_snow": wp.RoadSnow,
        "maple_leaf": wp.MapleLeaf,
        "road_leaf": wp.RoadLeaf,
        "dust": wp.Dust,
        "fog": wp.Fog,
        # "wind": wp.Wind,  # Not a WeatherParameter toggle; we use simSetWind instead.
    }
    # Apply scalar weather parameters
    for k, v in params.items():
        v = float(min(max(v, 0.0), 1.0))
        if k in mapping:
            try:
                client.simSetWeatherParameter(mapping[k], v)
            except Exception:
                pass


# -------------------------
# Randomization utilities
# -------------------------
def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def random_weather_params(
        severity_range: Tuple[float, float] = (0.0, 1.0),
        seed: int | None = None,
        windy_bias: float = 0.5,
) -> Dict[str, float]:
    """
    Create a self-consistent random weather parameter dict for AirSim.

    Args:
        severity_range: 全局强度范围 (global intensity range) in [0,1], e.g. (0.1, 0.6).
        seed: 随机种子 (random seed) for reproducibility.
        windy_bias: 更大概率产生有风场景的概率 (probability of windier scenario) in [0,1].

    Returns:
        Dict[str, float] with keys matching WEATHER_KEYS.
    """
    if seed is not None:
        random.seed(seed)

    lo, hi = severity_range
    lo, hi = _clamp01(lo), _clamp01(hi)
    if lo > hi:
        lo, hi = hi, lo

    # Base independent draws (skew some toward lighter intensities)
    rain = random.uniform(lo, hi) * random.random()
    snow = random.uniform(lo, hi) * random.random()
    dust = random.uniform(lo, hi) * (0.5 + 0.5 * random.random())  # dust tends to be moderate+
    fog = random.uniform(lo, hi)

    # Leaves correlate with wind/rain/dust a bit
    maple_leaf = _clamp01(0.4 * rain + 0.2 * dust + random.uniform(0, 0.6))

    # Roads derive from precipitation/leaves
    road_wetness = _clamp01(0.7 * rain + 0.2 * fog + random.uniform(0, 0.2))
    road_snow = _clamp01(0.8 * snow + random.uniform(0, 0.2))
    road_leaf = _clamp01(0.7 * maple_leaf + random.uniform(0, 0.3))

    # Fog correlates with rain/snow a bit
    fog = _clamp01(0.5 * fog + 0.25 * rain + 0.25 * snow)

    # Wind: either calm or gusty depending on scenario
    if random.random() < windy_bias:
        wind = _clamp01(random.uniform(max(0.4, lo), hi))
    else:
        wind = _clamp01(random.uniform(lo, 0.5 * hi))

    return {
        "rain": rain,
        "road_wetness": road_wetness,
        "snow": snow,
        "road_snow": road_snow,
        "maple_leaf": maple_leaf,
        "road_leaf": road_leaf,
        "dust": dust,
        "fog": fog,
        "wind": wind,
    }


def add_random_weather(
        client: airsim.MultirotorClient,
        severity_range: Tuple[float, float] = (0.0, 1.0),
        wind_max_ms: float = 10.0,
        seed: int | None = None,
        windy_bias: float = 0.5,
) -> Dict[str, float]:
    """
    Sample a random weather profile and apply it immediately via `apply_weather`.

    Returns:
        The params dict that was applied (便于日志/重放; useful for logging/replay).
    """
    params = random_weather_params(severity_range=severity_range, seed=seed, windy_bias=windy_bias)
    apply_weather(client, params, wind_max_ms=wind_max_ms)
    return params


def set_normal_weather(
        client: airsim.MultirotorClient,
) -> Dict[str, float]:
    """
    Reset to a clear, normal state:
    - All scalar weather params -> 0.0
    - Wind -> 0 m/s
    - Optionally disable the built-in weather system.

    Args:
        disable_weather_system: if True, call simEnableWeather(False).
                                If False, keep it enabled but zero-out all effects.

    Returns:
        The params dict that was applied (all zeros).
    """
    # Zeroed profile
    params = {
        "rain": 0.0,
        "road_wetness": 0.0,
        "snow": 0.0,
        "road_snow": 0.0,
        "maple_leaf": 0.0,
        "road_leaf": 0.0,
        "dust": 0.0,
        "fog": 0.0,
        "wind": 0.0,  # physical wind speed fraction -> 0 m/s
    }

    # Ensure weather system is on while we zero parameters,
    # then optionally turn it off for a fully default environment.
    try:
        client.simEnableWeather(True)
        apply_weather(client, params, wind_max_ms=10.0)
    except Exception:
        pass

    return params

def teleport_drone_in_simple_control(client, x,y,height):
    """ teleports the drone to a new location while the drone is in simple control (NOT PX4 CONTROL)"""
    client.takeoffAsync()
    pos = airsim.KinematicsState()
    pos.position = airsim.Vector3r(x,y,-height)
    pos.linear_acceleration = airsim.Vector3r(0,0,0)
    pos.linear_velocity = airsim.Vector3r(0,0,0)
    client.simPause(True)
    client.simSetKinematics(pos,ignore_collision=True)
    client.simPause(False)
# -------------------------
# Demo / example usage
# -------------------------
def main():
    logic_type = SCALLOP
    rclpy.init()
    ctrl = OffboardControl('mavros')
    # spin_thread = threading.Thread(target=lambda: rclpy.spin(ctrl))
    # spin_thread.daemon = True
    # spin_thread.start()

    dci = DroneCommandInterface(ctrl)

    
    i = 0
    for x in range(NUM_POSITIONS):
        x = random.uniform(-RANGE,RANGE)
        y = random.uniform(-RANGE,RANGE)
        z = ALTITUDE + random.uniform(-ALTITUDE_RANGE,ALTITUDE_RANGE)

        teleport_drone_in_simple_control(client,x,y,z)
        set_normal_weather(client)
        
        
        for _ in range(NUM_WEATHER_CONDITIONS):
            for _ in range(NUM_REPETITIONS):
                i = i +1
                print(f"{i}/{NUM_POSITIONS*NUM_WEATHER_CONDITIONS*NUM_REPETITIONS}")
                time.sleep(0.5)
                future = ctrl.call_landing_detection(logic_type=logic_type,log_only=True)
                rclpy.spin_until_future_complete(ctrl,future=future,timeout_sec=30)
            add_random_weather(
                client=client, 
                severity_range=(0.1,0.6),
                wind_max_ms=8.0,
                seed=None,
                windy_bias=0.3)
            print("applied random weather")


    
    time.sleep(5)


if __name__ == "__main__":
    main()
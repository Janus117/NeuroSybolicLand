import airsim
from typing import Dict, List, Tuple
from airsim import Vector3r, Pose

client = airsim.MultirotorClient()
client.confirmConnection()


WEATHER_KEYS = [
    'rain', 'road_wetness', 'snow', 'road_snow',
    'maple_leaf', 'road_leaf', 'dust', 'fog', 'wind'
]


def apply_weather(client: airsim.MultirotorClient, params: Dict[str, float], wind_max_ms: float = 10.0):
    """Enable AirSim weather and apply scalar params in [0,1]. Also sets a wind vector."""
    client.simEnableWeather(True)
    wp = airsim.WeatherParameter
    mapping = {
        'rain': wp.Rain,
        'road_wetness': wp.Roadwetness,
        'snow': wp.Snow,
        'road_snow': wp.RoadSnow,
        'maple_leaf': wp.MapleLeaf,
        'road_leaf': wp.RoadLeaf,
        'dust': wp.Dust,
        'fog': wp.Fog,
        # 'wind': wp.Wind,
    }
    for k, v in params.items():
        v = float(min(max(v, 0.0), 1.0))
        if k in mapping:
            try:
                client.simSetWeatherParameter(mapping[k], v)
            except Exception:
                pass

    # Optional: also set a physical wind vector aligned with +X
    wind_v = float(min(max(params.get('wind', 0.0), 0.0), 1.0)) * wind_max_ms
    try:
        client.simSetWind(Vector3r(wind_v, 0.0, 0.0))
    except Exception:
        pass

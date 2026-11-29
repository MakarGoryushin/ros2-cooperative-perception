from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from pathlib import Path


def generate_launch_description():
    defaults = {
        "cars": "12", "drones": "3", "pedestrians": "12", "cyclists": "2",
        "generation": "6g", "weather": "dry", "robots": "32", "seed": "1",
        "speed": "1.0", "rain_rate": "60.0", "map_rate": "5.0", "rviz": "true",
        "reflector": "true", "relay": "true", "positioning": "true", "output": "", "dashboard": "false", "dashboard_port": "8765",
    }
    def value(name, expected_type=str):
        return ParameterValue(LaunchConfiguration(name), value_type=expected_type)

    display = str(Path(get_package_share_directory("yard_sim")) / "config" / "yard.rviz")
    return LaunchDescription([
        *(DeclareLaunchArgument(key, default_value=default) for key, default in defaults.items()),
        Node(package="yard_sim", executable="dispatcher", output="screen"),
        Node(package="yard_sim", executable="radio", output="screen", parameters=[{
            "generation": value("generation"), "weather": value("weather"),
            "rain_rate": value("rain_rate", float), "seed": value("seed", int),
            **{name: value(name, bool) for name in ("relay", "reflector", "positioning")},
        }]),
        Node(package="yard_sim", executable="world", output="screen", parameters=[{
            **{name: value(name, int) for name in ("cars", "drones", "pedestrians", "cyclists")},
            "robots": value("robots", int), "seed": value("seed", int),
            "speed": value("speed", float), "map_rate": value("map_rate", float),
            "output": value("output"),
        }]),
        Node(package="yard_sim", executable="dashboard", output="screen",
             arguments=["--port", LaunchConfiguration("dashboard_port")],
             condition=IfCondition(LaunchConfiguration("dashboard"))),
        Node(package="rviz2", executable="rviz2", arguments=["-d", display], output="screen",
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])

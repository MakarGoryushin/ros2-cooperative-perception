from glob import glob
from setuptools import setup

setup(
    name="yard_sim", version="0.1.0", packages=["yard_sim"],
    package_data={"yard_sim": ["dashboard.html"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/yard_sim"]),
        ("share/yard_sim", ["package.xml"]),
        ("share/yard_sim/launch", glob("launch/*.launch.py")),
        ("share/yard_sim/config", glob("config/*.rviz")),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "dashboard = yard_sim.dashboard:main",
        "world = yard_sim.nodes:world_main", "radio = yard_sim.nodes:radio_main",
        "dispatcher = yard_sim.nodes:dispatcher_main", "compare = yard_sim.compare:main",
    ]},
)

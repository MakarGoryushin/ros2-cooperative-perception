"""Run the same deterministic model without RViz and produce comparison JSON."""
import argparse
import json
from pathlib import Path

from .dispatcher import Dispatcher
from .radio import Network
from .scene import DURATION
from .world import World


def simulate(generation, weather, robots, seed, rain_rate=60.0, map_rate=5.0, record=None, cars=7, drones=2, pedestrians=12, cyclists=2, **radio_options):
    world = World(robots, seed, map_rate, cars, drones, pedestrians, cyclists)
    network = Network(generation, weather, rain_rate, seed=seed, **radio_options)
    dispatcher = Dispatcher()
    while world.now < DURATION:
        request = world.request()
        network.enqueue(request["messages"])
        local, edge, fixes = network.step(request["t"], request["endpoints"])
        network.enqueue(dispatcher.receive(request["t"], edge))
        world.receive(dict(local=local, fixes=fixes, network=network.state(request["t"]),
                           dispatcher=dispatcher.state()))
        if record is not None:
            record(world, world.state())
    return world.state()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", type=int, nargs="+", default=[4, 32])
    parser.add_argument("--rain-rate", type=float, default=60.0)
    parser.add_argument("--map-rate", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = [(generation, weather) for generation in ("4g", "5g", "6g") for weather in ("dry", "rain", "outage")]
    results = [simulate(g, w, n, args.seed, args.rain_rate, args.map_rate)
               for n in args.robots for g, w in cases]
    output = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

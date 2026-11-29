"""ROS 2 adapters. A step advances after both radio and edge have responded."""
import json
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

from .dispatcher import Dispatcher
from .dashboard import frame
from .markers import draw
from .radio import Network
from .scene import DT, DURATION
from .world import World


STEP_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def publish(pub, data):
    pub.publish(String(data=json.dumps(data, separators=(",", ":"), ensure_ascii=False)))


class WorldNode(Node):
    def __init__(self):
        super().__init__("yard_world")
        robots = self.declare_parameter("robots", 32).value
        seed = self.declare_parameter("seed", 1).value
        rate = self.declare_parameter("map_rate", 5.0).value
        speed = self.declare_parameter("speed", 1.0).value
        self.output = self.declare_parameter("output", "").value
        if speed <= 0:
            raise ValueError("speed must be positive")
        counts = {name: self.declare_parameter(name, default).value
                  for name, default in (("cars",7),("drones",2),("pedestrians",12),("cyclists",2))}
        self.world = World(robots, seed, rate, **counts)
        self.pending_config = None
        self.create_subscription(String, "/yard/control", self.configure, 10)
        self.out = self.create_publisher(String, "/yard/tx", STEP_QOS)
        self.state_out = self.create_publisher(String, "/yard/state", STEP_QOS)
        self.view = self.create_publisher(String, "/yard/view", STEP_QOS)
        self.visual = self.create_publisher(MarkerArray, "/yard/markers", STEP_QOS)
        self.clock = self.create_publisher(Clock, "/clock", 10)
        self.create_subscription(String, "/yard/rx", self.reply, STEP_QOS)
        self.timer = self.create_timer(DT / speed, self.request)
        self.awaiting = False
        self.trace = None
        if self.output:
            target = Path(self.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            self.trace = target.with_suffix(".jsonl").open("w", encoding="utf-8")

    def configure(self, raw):
        from .dashboard import validate_config
        try:
            self.pending_config = validate_config(json.loads(raw.data))
        except (ValueError, TypeError, KeyError):
            self.get_logger().error("Invalid simulation configuration")

    def request(self):
        if not self.awaiting and self.pending_config is not None:
            config = self.pending_config
            self.pending_config = None
            if self.trace:
                self.trace.close()
                self.trace = None
            self.world = World(config["robots"], config["seed"], cars=config["cars"],
                               drones=config["drones"], pedestrians=config["pedestrians"], cyclists=config["cyclists"])
            self.world.run_id = config["run_id"]
            request = self.world.request()
            request["reset"] = config
            self.awaiting = True
            publish(self.out, request)
            return
        if not self.awaiting and self.world.now < DURATION:
            self.awaiting = True
            publish(self.out, self.world.request())

    def reply(self, raw):
        data = json.loads(raw.data)
        if not self.awaiting or data["t"] != self.world.now:
            return
        self.world.receive(data)
        self.awaiting = False
        state = self.world.state()
        clock = Clock()
        ticks_ns = round(self.world.now * 1e9)
        clock.clock.sec, clock.clock.nanosec = divmod(ticks_ns, 1_000_000_000)
        self.clock.publish(clock)
        publish(self.state_out, state)
        if self.world.tick % 2 == 0 or state["done"]:
            publish(self.view, frame(self.world, state))
            self.visual.publish(draw(self.world, state))
        if self.trace:
            self.trace.write(json.dumps(state, ensure_ascii=False) + "\n")
        if state["done"]:
            if self.trace:
                self.trace.close()
                self.trace = None
            if self.output:
                Path(self.output).write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
            self.get_logger().info(
                f"Complete: {state['tasks_done']}/{state['robots']} deliveries, "
                f"{state['rerouted']} reroutes, contact={state['car_contact']}"
            )


class RadioNode(Node):
    def __init__(self):
        super().__init__("yard_radio")
        generation = self.declare_parameter("generation", "6g").value
        weather = self.declare_parameter("weather", "dry").value
        rain = self.declare_parameter("rain_rate", 60.0).value
        reflector = self.declare_parameter("reflector", True).value
        relay = self.declare_parameter("relay", True).value
        seed = self.declare_parameter("seed", 1).value
        positioning = self.declare_parameter("positioning", True).value
        if generation not in ("4g", "5g", "6g") or weather not in ("dry", "rain", "outage"):
            raise ValueError("generation must be 4g, 5g or 6g; weather must be dry, rain or outage")
        if rain < 0:
            raise ValueError("rain_rate must be nonnegative")
        self.model = Network(generation, weather, rain, reflector, relay, seed, positioning)
        self.edge_tx = self.create_publisher(String, "/yard/edge_in", STEP_QOS)
        self.world_tx = self.create_publisher(String, "/yard/rx", STEP_QOS)
        self.create_subscription(String, "/yard/tx", self.step, STEP_QOS)
        self.create_subscription(String, "/yard/edge_out", self.completed_step, STEP_QOS)
        self.pending = None

    def step(self, raw):
        request = json.loads(raw.data)
        now = request["t"]
        config = request.get("reset")
        if config:
            self.model = Network(config["generation"], config["weather"], seed=config["seed"])
        self.model.enqueue(request["messages"])
        local, edge, fixes = self.model.step(now, request["endpoints"])
        self.pending = dict(t=now, local=local, fixes=fixes)
        publish(self.edge_tx, dict(t=now, messages=edge, reset=bool(config)))

    def completed_step(self, raw):
        edge = json.loads(raw.data)
        if self.pending is None or self.pending["t"] != edge["t"]:
            return
        self.model.enqueue(edge["messages"])
        publish(self.world_tx, {**self.pending, "network": self.model.state(edge["t"]),
                               "dispatcher": edge["dispatcher"]})
        self.pending = None


class DispatcherNode(Node):
    def __init__(self):
        super().__init__("yard_dispatcher")
        self.model = Dispatcher()
        self.out = self.create_publisher(String, "/yard/edge_out", STEP_QOS)
        self.create_subscription(String, "/yard/edge_in", self.step, STEP_QOS)

    def step(self, raw):
        data = json.loads(raw.data)
        if data.get("reset"):
            self.model = Dispatcher()
        outgoing = self.model.receive(data["t"], data["messages"])
        publish(self.out, dict(t=data["t"], messages=outgoing, dispatcher=self.model.state()))


def run(factory):
    rclpy.init()
    node = None
    try:
        node = factory()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def world_main():
    run(WorldNode)


def radio_main():
    run(RadioNode)


def dispatcher_main():
    run(DispatcherNode)

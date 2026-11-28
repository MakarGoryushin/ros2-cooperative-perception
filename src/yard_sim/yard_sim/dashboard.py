"""Self-contained courtyard replay and a localhost viewer for ROS 2."""
import argparse
import json
from pathlib import Path

from .scene import RELAYS, REFLECTORS, EDGES, truck_bounds, BUILDINGS, city_traffic, BASE, BLOCKER, CAMERA, CLOSURE_TIME, REFLECTOR, RELAY, TRUCK, WAYPOINTS


def frame(world, state):
    link = state.get("link")
    recent = link and world.now - link["at"] < .45
    baseline_fleet = [[round(r.xy[0],2), round(r.xy[1],2), int(r.waiting)]
                      for r in world.independent if r.started and not r.done]
    from collections import Counter
    occupied = Counter((r.anchor,r.next_point) for r in world.independent
                       if r.started and not r.done and r.next_point)
    return dict(baseline_fleet=baseline_fleet, baseline_occupancy=[[a,b,n] for (a,b),n in occupied.items()],
                truck=truck_bounds(world.now), occupancy=state["occupancy"],
                alone=state["baseline_done"], waited=state["fleet_wait_s"], alone_wait=state["baseline_wait_s"], local=state["local_only"], brake=world.first_brake, margin=world.stop_margin, traffic=city_traffic(world.now), paths=state["paths"], mbps=state["map_mbps"], t=world.now, y=round(world.car_y, 2), x=round(world.cyclist[0], 2),
                fleet=[[round(r.xy[0], 2), round(r.xy[1], 2), int(r.waiting)]
                       for r in world.robots if r.started and not r.done],
                car=world.car_reason, visible=world.local_sees(), camera=world.camera_sees(),
                net=state["up"], rain=round(state["rain"]), done=state["tasks_done"],
                reroute=state["rerouted"], switched=state["switched_devices"],
                link=link if recent else None, closed=bool(state["blocked"]),
                alert=[state["delivered"].get("warning", 0), state["sent"].get("warning", 0)],
                maps=[state["delivered"].get("map", 0), state["sent"].get("map", 0)],
                error=state["mean_fix_error_m"], mode=state["generation"], weather=state["weather"], count=state["robots"])


def page(live=False):
    from .compare import simulate
    cases = {}
    for count in (4, 32):
        for generation in ("4g", "5g", "6g"):
            for weather in ("dry", "rain", "outage"):
                frames = []
                def capture(world, state):
                    if world.tick % 2 == 0 or world.tick == 1:
                        frames.append(frame(world, state))
                summary = simulate(generation, weather, count, 1, record=capture)
                cases[f"{generation}-{weather}-{count}"] = dict(frames=frames, summary=summary)
    geometry = dict(relays=RELAYS, reflectors=REFLECTORS, edges=EDGES, buildings=BUILDINGS, base=BASE, camera=CAMERA, reflector=REFLECTOR, relay=RELAY, truck=TRUCK,
                    blocker=BLOCKER, closure=CLOSURE_TIME, points=WAYPOINTS)
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    return template.replace("__DATA__", json.dumps(dict(cases=cases, geo=geometry, live=live),
                                                   separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    import sys
    argv = sys.argv[1:]
    args = parser.parse_args(argv[:argv.index("--ros-args")] if "--ros-args" in argv else argv)
    if args.export:
        args.export.write_text(page(), encoding="utf-8")
        return
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    import rclpy
    from std_msgs.msg import String
    from .nodes import STEP_QOS
    html = page(True).encode()
    latest = b"null"
    def receive(message):
        nonlocal latest
        latest = message.data.encode()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/live"):
                self.send_error(404)
                return
            body = latest if self.path == "/live" else html
            self.send_response(200)
            self.send_header("Content-Type", ("application/json" if self.path == "/live" else "text/html") + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        rclpy.init()
        node = rclpy.create_node("yard_dashboard")
        node.create_subscription(String, "/yard/view", receive, STEP_QOS)
        Thread(target=server.serve_forever, daemon=True).start()
        node.get_logger().info(f"Viewer: http://127.0.0.1:{args.port}")
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            node.destroy_node()
            rclpy.try_shutdown()

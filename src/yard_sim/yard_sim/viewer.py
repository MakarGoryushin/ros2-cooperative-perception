"""Single-window ROS 2 viewer with reproducible scenario resets."""
import argparse
from collections import Counter
import json
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import urlparse, parse_qs

from .scene import (BASE, BIKE_LANE_WIDTH, BLOCKER, BUILDINGS, CAMERA, CLOSURE_TIME,
                    COURTYARD_ROAD_HALF_WIDTH, COURTYARD_ROAD_X, EDGES, REFLECTORS,
                    RELAYS, ROVER_SIZE, STREET_INCIDENT_TIME, WAYPOINTS, city_traffic, cyclist_positions,
                    pedestrian_positions, truck_bounds)

DEFAULT = dict(robots=32, cars=12, drones=3, pedestrians=12, cyclists=2,
               generation="6g", weather="dry", seed=1)
LIMITS = dict(robots=(0,80), cars=(2,30), drones=(0,8), pedestrians=(0,40), cyclists=(0,16), seed=(0,9999))


def validate_config(data):
    if not isinstance(data, dict):
        raise ValueError("Ожидается объект настроек")
    config = {}
    for key, (low, high) in LIMITS.items():
        value = data.get(key, DEFAULT[key])
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key}: допустимо от {low} до {high}")
        config[key] = value
    for key, choices in (("generation", ("4g","5g","6g")), ("weather", ("dry","rain","outage"))):
        value = data.get(key, DEFAULT[key])
        if value not in choices:
            raise ValueError(f"Неизвестное значение {key}")
        config[key] = value
    run_id = data.get("run_id", "initial")
    if not isinstance(run_id, str) or not 1 <= len(run_id) <= 64:
        raise ValueError("Некорректный идентификатор прогона")
    config["run_id"] = run_id
    return config


def fleet_view(fleet):
    active = [r for r in fleet if r.started and not r.done]
    occupancy = Counter((r.anchor,r.next_point) for r in active if r.next_point)
    return dict(fleet=[[*r.xy, int(r.waiting)] for r in active],
                routes={r.name: [r.xy, *[WAYPOINTS[k] for k in r.plan[1:]]] for r in active},
                occupancy=[[a,b,n] for (a,b),n in occupancy.items()],
                started=sum(r.started for r in fleet), done=sum(r.done for r in fleet), waiting=sum(r.waiting for r in active),
                wait=round(sum(r.waited for r in fleet),2), active=len(active))


def frame(world, state):
    managed, solo = fleet_view(world.robots), fleet_view(world.independent)
    managed.update(y=world.car_y, car=world.car_reason, visible=world.local_sees(),
                   traffic=city_traffic(world.now,world.cars,world.drones,incident=True,
                                        detours=world.street_detours),
                   pending=state["dispatch_pending"], release_wait=state["dispatch_wait_s"])
    solo.update(y=world.local_only.car_y, car=world.local_only.car_reason,
                traffic=city_traffic(world.now,world.cars,world.drones,incident=True),
                visible=world.local_only.local_sees())
    cyclists = cyclist_positions(world.now, world.cyclist_count)
    return dict(run_id=world.run_id, t=world.now, truck=truck_bounds(world.now),
                traffic=city_traffic(world.now,world.cars,world.drones),
                people=pedestrian_positions(world.now,world.pedestrians),
                cyclists=cyclists, x=cyclists[0][0] if cyclists else None,
                camera=world.camera_track() is not None,
                managed=managed, solo=solo, paths=state["paths"], link=state.get("link"),
                rain=state["rain"], net=state["up"], closed=bool(state["blocked"]),
                maps=[state["delivered"].get("map",0),state["sent"].get("map",0)],
                alert=[state["delivered"].get("warning",0),state["sent"].get("warning",0)],
                mbps=state["map_mbps"], error=state["mean_fix_error_m"],
                events=state["events"], closure_received=state["first_closure_s"],
                slow_zone=state["slow_zone"], signal_robot_green=state["signal_robot_green"],
                street_incident=world.now >= STREET_INCIDENT_TIME, street_detours=state["street_detours"],
                mode=state["generation"], weather=state["weather"], count=state["robots"],
                config=dict(robots=state["robots"],cars=world.cars,drones=world.drones,
                            pedestrians=world.pedestrians,cyclists=world.cyclist_count,
                            generation=state["generation"],weather=state["weather"],seed=world.seed))


def page(live=False):
    frames = []
    if not live:
        from .compare import simulate
        def capture(world, state):
            if world.tick % 2 == 0:
                frames.append(frame(world,state))
        simulate(**DEFAULT, record=capture)
    geometry = dict(relays=RELAYS,reflectors=REFLECTORS,edges=EDGES,buildings=BUILDINGS,
                    base=BASE,camera=CAMERA,blocker=BLOCKER,closure=CLOSURE_TIME,points=WAYPOINTS,
                    courtyard_road=(COURTYARD_ROAD_X, 2 * COURTYARD_ROAD_HALF_WIDTH), bike_lane=BIKE_LANE_WIDTH,
                    rover_half_height=ROVER_SIZE[1] / 2)
    data = dict(geo=geometry,live=live,frames=frames,defaults=DEFAULT)
    return Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(data))


def main():
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    argv = sys.argv[1:]
    args = parser.parse_args(argv[:argv.index("--ros-args")] if "--ros-args" in argv else argv)
    if args.export:
        args.export.write_text(page(), encoding="utf-8")
        return
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import rclpy
    from std_msgs.msg import String
    from .nodes import STEP_QOS
    rclpy.init()
    node = rclpy.create_node("yard_dashboard")
    control = node.create_publisher(String,"/yard/control",10)
    lock = Lock()
    history = []
    active_id = None
    html = page(True).encode()

    def receive(message):
        nonlocal active_id
        incoming = json.loads(message.data)
        with lock:
            if active_id is not None and incoming["run_id"] != active_id:
                return
            active_id = incoming["run_id"]
            history.append(incoming)

    node.create_subscription(String,"/yard/view",receive,STEP_QOS)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, body, status=200, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type",content_type+"; charset=utf-8")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.respond(html,content_type="text/html")
            elif parsed.path in ("/live","/frames"):
                try:
                    start = max(0,int(parse_qs(parsed.query).get("after",[0])[0]))
                except ValueError:
                    self.send_error(400)
                    return
                with lock:
                    result = (history[-1] if history else None) if parsed.path == "/live" else dict(run_id=active_id,frames=history[start:],total=len(history))
                    body = json.dumps(result).encode()
                self.respond(body)
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal active_id
            if self.path != "/run":
                self.send_error(404)
                return
            origin = self.headers.get("Origin")
            if origin and origin not in (f"http://127.0.0.1:{args.port}",f"http://localhost:{args.port}"):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length","0"))
                if not 0 < length <= 4096:
                    raise ValueError("Некорректный размер запроса")
                config = validate_config(json.loads(self.rfile.read(length)))
            except (ValueError, TypeError):
                self.respond(json.dumps(dict(error="Некорректные настройки")).encode(),400)
                return
            if control.get_subscription_count() == 0:
                self.respond(json.dumps(dict(error="Запустите узлы симуляции через ros2 launch")).encode(),409)
                return
            with lock:
                active_id = config["run_id"]
                history.clear()
                control.publish(String(data=json.dumps(config)))
            self.respond(json.dumps(dict(run_id=active_id)).encode())

        def log_message(self,*args):
            pass

    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        Thread(target=server.serve_forever,daemon=True).start()
        node.get_logger().info(f"Viewer: http://127.0.0.1:{args.port}")
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
            pass
        finally:
            server.shutdown()
            node.destroy_node()
            rclpy.try_shutdown()

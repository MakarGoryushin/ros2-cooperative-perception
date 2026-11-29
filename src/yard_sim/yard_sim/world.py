"""World, sensor generation, and onboard controllers."""
from copy import deepcopy
from collections import Counter
import math
import random
from dataclasses import dataclass, field

from .scene import BLOCKER, CAMERA, CLOSURE_TIME, DT, DURATION, ORIGINS, route, WAYPOINTS, city_traffic, hits_obstacle, packet, pedestrian_positions, cyclist_positions

CAR_BRAKING = 5.0
CAR_CRUISE = 20.0 / 3.6
STOP_LINE_Y = -.60
MAP_GRID_CELLS = 200 * 200
CAUTION_LINE_Y = -3.15


@dataclass
class Robot:
    name: str
    starts: float
    xy: tuple = WAYPOINTS["start"]
    anchor: str = "start"
    plan: list = field(default_factory=lambda: ["start", "fork", "goal"])
    started: bool = False
    done: bool = False
    waiting: bool = False
    estimate: tuple = WAYPOINTS["start"]
    sigma: float = .30
    destination: str = "goal"
    knows_repair: bool = False
    waited: float = 0.
    fix_ghz: float | None = None

    @property
    def next_point(self):
        return self.plan[1] if len(self.plan) > 1 else None


class PassengerCar:
    def __init__(self, cyclists=1):
        self.cyclist_count = cyclists
        self.tick = 0
        self.car_y, self.v = -15.0, CAR_CRUISE
        self.car_warning = None
        self.car_reason = "Cruise"
        self.first_brake = self.stop_margin = self.first_local = None
        self.first_brake_reason = None
        self.contact = False

    @property
    def now(self):
        return round(self.tick * DT, 6)

    @property
    def cyclist(self):
        return (-12.0 + 2.8 * self.now, 0.0)

    def camera_sees(self):
        return self.cyclist_count > 0 and math.dist(CAMERA, self.cyclist) <= 18.0 and not hits_obstacle(CAMERA, self.cyclist, self.now)

    def local_sees(self):
        return any(abs(point[0]) <= 16.0 and not hits_obstacle((0.0,self.car_y),point,self.now)
                   for point in cyclist_positions(self.now,self.cyclist_count))

    def update_car(self):
        now, initial_y, initial_v = self.now, self.car_y, self.v
        local = self.local_sees()
        if local and self.first_local is None:
            self.first_local = now
        horizon = max(0.0, -initial_y / max(initial_v, 2.0))
        # Gap acceptance includes the rear of the accelerating car clearing the crossing.
        crossing_time = max(1.0, math.sqrt(2.0 * max(0.0, 4.7 - initial_y) / 1.5))
        warning = self.car_warning
        # Reserve space for a target that will overlap the lane while the car occupies it.
        local_risk = any(point[0] < 1.4 and point[0]+2.8*(horizon+crossing_time) > -1.4
                         and not hits_obstacle((0.,initial_y),point,now)
                         for point in cyclist_positions(now,self.cyclist_count))
        remote_risk = bool(warning and now - warning["observed"] <= .3
                           and warning["x"] + warning["vx"] * (now - warning["observed"]) < 1.4
                           and warning["x"] + warning["vx"] * (now - warning["observed"] + horizon + crossing_time) > -1.4)
        clear_view = not hits_obstacle((0.0, initial_y), (-5.6, 0.0), self.now)
        speed = CAR_CRUISE
        reason = "Cruise"
        if initial_y <= STOP_LINE_Y and (local_risk or remote_risk):
            speed = math.sqrt(2.0 * 2.2 * max(0.0, CAUTION_LINE_Y - initial_y))
            if initial_y > CAUTION_LINE_Y:
                speed = math.sqrt(2.0 * 2.2 * max(0.0, STOP_LINE_Y - initial_y))
            reason = "Onboard brake / camera warning" if remote_risk and not local_risk else "Onboard brake / own sensor"
        elif initial_y <= 0.0 and not clear_view:
            # Slow before the blind edge and wait there while the crossing is occupied.
            speed = min(1.5 + max(0.0, CAUTION_LINE_Y - initial_y), speed,
                        math.sqrt(2.0 * 2.2 * max(0.0, STOP_LINE_Y - initial_y)))
            reason = "Cautious approach / limited view"
        if initial_y < .4 and (local_risk or remote_risk) and initial_y > STOP_LINE_Y:
            speed = 0.0
            reason = "Onboard brake / crossing occupied"
        if (local_risk or remote_risk) and self.first_brake is None and speed < initial_v - 1e-6:
            self.first_brake = now
            self.first_brake_reason = reason
            self.stop_margin = max(0.0, -.35 - initial_y) - initial_v**2 / (2 * CAR_BRAKING)
        if speed < initial_v:
            self.v = max(speed, initial_v - CAR_BRAKING * DT)
        else:
            self.v = min(speed, initial_v + 1.5 * DT)
        self.car_y += (initial_v + self.v) * DT / 2
        if self.car_y >= 6.4:
            reason = "Exited courtyard"
        self.car_reason = reason
        self.contact |= any(abs(x)<=1.2 and -.35<=self.car_y<=4.7
                            for x, _ in cyclist_positions(now+DT,self.cyclist_count))


class World(PassengerCar):
    def __init__(self, robots=32, seed=1, map_rate=5.0, cars=7, drones=2, pedestrians=12, cyclists=2):
        if not 0 <= robots <= 80 or map_rate not in (1.0, 2.0, 5.0, 10.0):
            raise ValueError("robots must be between 0 and 80; map_rate must be 1, 2, 5 or 10")
        if not (2 <= cars <= 30 and 0 <= drones <= 8 and 0 <= pedestrians <= 40 and 0 <= cyclists <= 16):
            raise ValueError("Participant counts are outside the supported range")
        self.seed = seed
        self.cars, self.drones, self.pedestrians = cars, drones, pedestrians
        self.events = []
        self.run_id = "initial"
        self.baseline_repair_seen = None
        self.robots = []
        for i in range(robots):
            origin = ORIGINS[i % len(ORIGINS)]
            xy = WAYPOINTS[origin]
            destination = ("goal", "clinic", "house")[i % 3]
            departure_gap = min(.46, 12. / max(1, robots - 1))
            self.robots.append(Robot(f"rover_{i:02}", i * departure_gap, xy, origin,
                                     route(origin, set(), {}, destination), estimate=xy, destination=destination))
        self.independent = deepcopy(self.robots)
        self.by_name = {robot.name: robot for robot in self.robots}
        self.map_ticks = round(1.0 / (map_rate * DT))
        self.random = random.Random(seed)
        super().__init__(cyclists)
        self.local_only = PassengerCar(cyclists)
        self.first_camera = self.first_reroute = None
        self.rerouted = set()
        self.fixes_used = 0
        self.position_errors = []
        self.last_network = {}
        self.last_dispatcher = {}

    def outbound(self):
        now = self.now
        messages = []
        if now >= DURATION - 1.0:
            return messages
        if self.tick % 2 == 0 and self.camera_sees():
            if self.first_camera is None:
                self.first_camera = now
            # Only approaching or crossing traffic is relevant to this exit.
            if -13 <= self.cyclist[0] <= 2.0:
                observed_x = self.cyclist[0] + self.random.gauss(0.0, .04)
                data = dict(x=round(observed_x, 3), vx=2.8, observed=now)
                messages.append(packet("camera_track", "camera", "dispatcher", now, 0, .1, data))
        for i, (name, xy) in enumerate(city_traffic(now, self.cars, self.drones).items()):
            if self.tick % self.map_ticks == i % self.map_ticks:
                side = 600 if name.startswith("drone") else 200
                data = dict(grid=[side, side], xy=xy, observed=now)
                messages.append(packet("map", name, "dispatcher", now, side ** 2, .4, data))
        for i, robot in enumerate(self.robots):
            if not robot.started or robot.done:
                continue
            if self.tick % 4 == i % 4:
                data = dict(destination=robot.destination, anchor=robot.anchor, plan=robot.plan.copy(), done=robot.done,
                            edge=[robot.anchor, robot.next_point] if robot.started and robot.next_point else [],
                            xy=robot.estimate,
                            sigma=robot.sigma)
                messages.append(packet("status", robot.name, "dispatcher", now, 0, .6, data))
            if not robot.done and self.tick % self.map_ticks == i % self.map_ticks:
                obstacle = None
                if now >= CLOSURE_TIME and math.dist(robot.xy, BLOCKER) < 5.0:
                    obstacle = [round(robot.estimate[axis] + BLOCKER[axis] - robot.xy[axis]
                                      + self.random.gauss(0, .04), 3)
                                for axis in (0, 1)]
                data = dict(obstacle=obstacle, sigma=round(robot.sigma, 3), grid=[200, 200])
                messages.append(packet("map", robot.name, "dispatcher", now, MAP_GRID_CELLS, .4, data))
        return messages

    def request(self):
        return dict(t=self.now, messages=self.outbound(),
                    endpoints={**city_traffic(self.now, self.cars, self.drones), "car": (0.0, self.car_y),
                               **{robot.name: robot.xy for robot in self.robots if robot.started and not robot.done}})

    def receive(self, reply):
        now = self.now
        self.last_network, self.last_dispatcher = reply["network"], reply["dispatcher"]
        for message in reply["local"]:
            if message["kind"] == "warning":
                candidate = message["payload"]
                if self.car_warning is None or candidate["observed"] > self.car_warning["observed"]:
                    self.car_warning = candidate
            elif message["kind"] == "route":
                robot = self.by_name[message["recipient"]]
                replacement = message["payload"]
                if robot.done or len(replacement) < 2 or replacement == robot.plan or replacement[0] != robot.anchor:
                    continue
                if replacement[1] != robot.next_point and math.dist(robot.xy, WAYPOINTS[robot.anchor]) > .09:
                    continue
                robot.plan = replacement
                self.events.append(dict(t=now, robot=robot.name, path=replacement,
                                        reason="Обход наблюдаемого ремонта" if self.last_dispatcher.get("blocked") else "Распределение прогнозируемой нагрузки"))
                self.events = self.events[-12:]
                self.rerouted.add(robot.name)
                if self.first_reroute is None:
                    self.first_reroute = now
        for name, fix in reply["fixes"].items():
            robot = self.by_name[name]
            # Apply the noisy measurement, rather than resetting to simulator truth.
            robot.estimate = tuple(.20 * previous + .80 * measured
                                   for previous, measured in zip(robot.estimate, fix["xy"]))
            robot.sigma = math.hypot(.20 * robot.sigma, .80 * fix["sigma"])
            robot.fix_ghz = fix["ghz"]
            if robot.started:
                self.fixes_used += 1
                self.position_errors.append(math.dist(robot.estimate, robot.xy))

        self.local_only.update_car()
        self.local_only.tick += 1
        self.update_car()
        self.update_robots(self.robots)
        self.update_robots(self.independent)
        self.tick += 1

    def update_robots(self, fleet):
        now = self.now
        people = pedestrian_positions(now, self.pedestrians)
        if fleet is self.independent:
            if self.baseline_repair_seen is None and any(r.knows_repair for r in fleet):
                self.baseline_repair_seen = now
            if self.baseline_repair_seen is not None and now - self.baseline_repair_seen >= 5.:
                for r in fleet:
                    r.knows_repair = True
        priority = {}
        for r in fleet:
            target = r.next_point
            if not r.started or r.done or not target:
                continue
            order = (math.dist(r.xy, WAYPOINTS[target]), r.starts)
            if target not in priority or order < priority[target][0]:
                priority[target] = (order,r)
        for robot in fleet:
            if robot.done or now < robot.starts:
                continue
            if not robot.started:
                if any(other.started and not other.done and math.dist(robot.xy, other.xy) < .52
                       for other in fleet):
                    continue
                robot.started = True
            if (robot.anchor == "gate" and robot.next_point == "goal"
                    and now >= CLOSURE_TIME and math.dist(robot.xy, BLOCKER) < 1.8):
                robot.knows_repair = True
                robot.plan = route(robot.anchor, {("gate","goal")}, {}, robot.destination)

            target_name = robot.next_point
            if target_name is None:
                robot.done = True
                continue
            if target_name in priority and robot is not priority[target_name][1] and math.dist(robot.xy, WAYPOINTS[target_name]) < 1.55:
                robot.waited += DT
                robot.waiting = True
                continue
            goal = WAYPOINTS[target_name]
            distance = math.dist(robot.xy, goal)
            # A narrow pedestrian access beside the works is traversed at walking pace.
            speed_limit = .55 if (robot.anchor, target_name) == ("gate","arcade") else 1.6
            move = min(distance, speed_limit * DT)
            if distance > 0:
                next_xy = tuple(p + (q - p) * move / distance for p, q in zip(robot.xy, goal))
            else:
                next_xy = robot.xy
            # Forward progress requires clear space from the onboard range sensor.
            obstruction = (now >= CLOSURE_TIME and math.dist(next_xy, BLOCKER) < .65)
            nearby = any(other.started and not other.done and other is not robot
                         and math.dist(next_xy, other.xy) < .52
                         and math.dist(next_xy, other.xy) < math.dist(robot.xy, other.xy) - 1e-8
                         for other in fleet)
            pedestrian_block = any(math.dist(next_xy, p) < .55 for p in people)
            robot.waiting = obstruction or nearby or pedestrian_block
            if robot.waiting:
                robot.waited += DT
                continue
            dx, dy = (next_xy[i] - robot.xy[i] for i in (0, 1))
            robot.xy = next_xy
            robot.estimate = (robot.estimate[0] + dx + .025 * move,
                              robot.estimate[1] + dy - .013 * move)
            robot.sigma = math.hypot(robot.sigma, .08 * move**.5)
            if distance <= move + 1e-8:
                robot.anchor = target_name
                robot.plan = robot.plan[1:]
                robot.done = target_name == robot.destination
                if not robot.done and (fleet is self.independent or robot.name not in self.rerouted):
                    visible = Counter((r.anchor,r.next_point) for r in fleet
                                      if r is not robot and r.started and not r.done
                                      and math.dist(r.xy, robot.xy) < 1.8)
                    known = {("gate","goal")} if robot.knows_repair else set()
                    robot.plan = route(target_name, known, visible, robot.destination)

    def state(self):
        occupancy = Counter((r.anchor,r.next_point) for r in self.robots if r.started and not r.done and r.next_point)
        result = {
            "run_id": self.run_id,
            "events": self.events,
            "occupancy": [[a,b,n] for (a,b),n in occupancy.items() if a != b],
            "baseline_done": sum(r.done for r in self.independent),
            "baseline_wait_s": round(sum(r.waited for r in self.independent),2),
            "fleet_wait_s": round(sum(r.waited for r in self.robots),2),
            "local_only": dict(y=self.local_only.car_y, brake=self.local_only.first_brake,
                               sight=self.local_only.first_local, margin=self.local_only.stop_margin,
                               contact=self.local_only.contact),
            "t": self.now, "robots": len(self.robots),
            "tasks_done": sum(robot.done for robot in self.robots),
            "robots_waiting": sum(robot.waiting and not robot.done for robot in self.robots),
            "rerouted": len(self.rerouted), "first_reroute_s": self.first_reroute,
            "first_camera_s": self.first_camera, "first_car_sight_s": self.first_local,
            "brake_start_s": self.first_brake, "stop_margin_m": self.stop_margin,
            "car_contact": self.contact, "car_y": self.car_y, "car_speed_mps": self.v,
            "car_reason": self.car_reason, "first_brake_reason": self.first_brake_reason,
            "fixes_used": self.fixes_used,
            "mean_fix_error_m": (sum(self.position_errors) / len(self.position_errors)
                                 if self.position_errors else None),
            "done": self.now >= DURATION,
        }
        return {**self.last_network, **self.last_dispatcher, **result}

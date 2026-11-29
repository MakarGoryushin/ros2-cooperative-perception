"""World, sensor generation, and onboard controllers."""
from copy import deepcopy
from collections import Counter, defaultdict
import math
import random
from dataclasses import dataclass, field

from .collision import boxes_overlap, circles_overlap
from .scene import (BIKE_LANE_WIDTH, BLOCKER, CAMERA, CLOSURE_TIME, CYCLIST_LENGTH, CYCLIST_WIDTH, DT,
                    DURATION, EDGES, ORIGINS, PEDESTRIAN_LANES, PEDESTRIAN_RADIUS, REPAIR_SIZE,
                    ROVER_SIZE, WAYPOINTS, STREET_INCIDENT_TIME, STREET_INCIDENT_X,
                    city_traffic, cyclist_positions,
                    cyclist_traffic, hits_obstacle, packet, pedestrian_traffic, route)

CAR_BRAKING = 5.0
CAR_CRUISE = 20.0 / 3.6
STOP_LINE_Y = -.60
MAP_GRID_CELLS = 200 * 200
CAUTION_LINE_Y = -3.15
ROVER_GAP = .025
BIKE_GAP = .035
CYCLIST_SIZE = CYCLIST_LENGTH, CYCLIST_WIDTH
ROVER_RADIUS = math.hypot(*ROVER_SIZE) / 2
WALKER_CLEARANCE = ROVER_RADIUS + PEDESTRIAN_RADIUS + .02


def merge_approaches():
    directions = defaultdict(dict)
    for start, end in EDGES:
        a, b = WAYPOINTS[start], WAYPOINTS[end]
        length = math.dist(a, b)
        directions[end][start] = tuple(round((finish - origin) / length, 9)
                                       for origin, finish in zip(a, b))
    return {(start, end): tuple(other for other, heading in approaches.items() if heading != direction)
            for end, approaches in directions.items() for start, direction in approaches.items()}


MERGE_APPROACHES = merge_approaches()


def conflict_with_approach(position, start, end, extra=0.0):
    return boxes_overlap(position, position, ROVER_SIZE, WAYPOINTS[start], WAYPOINTS[end],
                         ROVER_SIZE, ROVER_GAP + extra)


@dataclass
class Robot:
    name: str
    starts: float
    xy: tuple = WAYPOINTS["start"]
    anchor: str = "start"
    plan: list = field(default_factory=lambda: ["start", "fork", "goal"])
    started: bool = False
    admission_due: float = -1.0
    release_wait: float = 0.0
    done: bool = False
    waiting: bool = False
    estimate: tuple = WAYPOINTS["start"]
    sigma: float = .30
    destination: str = "goal"
    knows_repair: bool = False
    waited: float = 0.
    fix_ghz: float | None = None
    crossing_exit: tuple | None = None
    merge_arrival: float | None = None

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
        self.crossing_window_until = -1.0

    @property
    def now(self):
        return round(self.tick * DT, 6)

    @property
    def cyclist(self):
        return next(iter(cyclist_positions(self.now, self.cyclist_count)), None)

    def camera_track(self):
        lead = next(iter(cyclist_traffic(self.now, self.cyclist_count)), None)
        if lead is not None:
            point, _ = lead
            if math.dist(CAMERA, point) <= 18.0 and not hits_obstacle(CAMERA, point, self.now):
                return lead
        return None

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
        local_risk = any(point[0] < 1.4 and point[0]+speed*(horizon+crossing_time) > -1.4
                         and not hits_obstacle((0.,initial_y),point,now)
                         for point, speed in cyclist_traffic(now, self.cyclist_count))
        remote_risk = bool(warning and now - warning["observed"] <= .3
                           and warning["x"] + warning["vx"] * (now - warning["observed"]) < 1.4
                           and warning["x"] + warning["vx"] * (now - warning["observed"] + horizon + crossing_time) > -1.4)
        clear_view = not hits_obstacle((0.0, initial_y), (-5.6, 0.0), self.now)
        speed = CAR_CRUISE
        reason = "Cruise"
        if getattr(self, "traffic_signal", False) and (now % 8.) >= 4. and initial_y <= STOP_LINE_Y:
            speed = math.sqrt(2.0 * 2.2 * max(0.0, STOP_LINE_Y - initial_y))
            reason = "Local traffic signal / stop"
        if initial_y <= STOP_LINE_Y and (local_risk or remote_risk):
            speed = math.sqrt(2.0 * 2.2 * max(0.0, CAUTION_LINE_Y - initial_y))
            if initial_y > CAUTION_LINE_Y:
                speed = math.sqrt(2.0 * 2.2 * max(0.0, STOP_LINE_Y - initial_y))
            reason = "Onboard brake / camera warning" if remote_risk and not local_risk else "Onboard brake / own sensor"
        elif initial_y <= 0.0 and not clear_view and now > self.crossing_window_until:
            # Slow before the blind edge and wait there while the crossing is occupied.
            speed = min(1.5 + max(0.0, CAUTION_LINE_Y - initial_y), speed,
                        math.sqrt(2.0 * 2.2 * max(0.0, STOP_LINE_Y - initial_y)))
            reason = "Cautious approach / limited view"
        if getattr(self, "traffic_signal", False) and (now % 8.) >= 4. and initial_y <= STOP_LINE_Y:
            speed = min(speed, math.sqrt(2.0 * 2.2 * max(0.0, STOP_LINE_Y - initial_y)))
            reason = "Local traffic signal / stop"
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
        spans = []
        if cyclists:
            clearance = (ROVER_SIZE[1] + BIKE_LANE_WIDTH) / 2 + BIKE_GAP
            spans.append((-clearance, clearance))
        if pedestrians:
            spans.append((PEDESTRIAN_LANES[0] - WALKER_CLEARANCE,
                          PEDESTRIAN_LANES[-1] + WALKER_CLEARANCE))
        self.crossing_band = (min(low for low, _ in spans), max(high for _, high in spans)) if spans else None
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
        self.local_only.traffic_signal = True
        self.first_camera = self.first_reroute = None
        self.rerouted = set()
        self.fixes_used = 0
        self.position_errors = []
        self.last_network = {}
        self.last_dispatcher = {}
        self.blind_exit_reported = False
        self.street_detours = set()

    def outbound(self):
        now = self.now
        messages = []
        if now >= DURATION - 1.0:
            return messages
        if not self.blind_exit_reported and self.car_reason == "Cautious approach / limited view":
            messages.append(packet("blind_exit", "car", "dispatcher", now, 0, .4,
                                   {"xy": [0., round(self.car_y, 2)], "observed": now}))
            self.blind_exit_reported = True
        if self.tick % 4 == 0 and now >= STREET_INCIDENT_TIME:
            messages.append(packet("street_incident", "camera", "dispatcher", now, 0, .5,
                                   {"incident": [STREET_INCIDENT_X, -14.4], "observed": now}))
        if self.tick % 2 == 0 and self.cyclist_count and all(
                point[0] > 2.0 for point in cyclist_positions(now, self.cyclist_count)):
            messages.append(packet("crossing_clear", "camera", "dispatcher", now, 0, .25,
                                   {"observed": now, "clear_until": round(now + .3, 3)}))
        for name, xy in city_traffic(now, self.cars, 0, incident=True, detours=self.street_detours).items():
            if name.startswith("sedan_") and int(name.split("_")[1]) >= 2 and self.tick % 4 == 0:
                messages.append(packet("street_status", name, "dispatcher", now, 0, .5,
                                       {"xy": xy, "incident": [STREET_INCIDENT_X, -14.4]}))
        camera_track = self.camera_track() if self.tick % 2 == 0 else None
        if camera_track is not None:
            if self.first_camera is None:
                self.first_camera = now
            (x, _), velocity = camera_track
            # Only approaching or crossing traffic is relevant to this exit.
            if -13 <= x <= 2.0:
                observed_x = x + self.random.gauss(0.0, .04)
                data = dict(x=round(observed_x, 3), vx=round(velocity, 3), observed=now)
                messages.append(packet("camera_track", "camera", "dispatcher", now, 0, .1, data))
        for i, (name, xy) in enumerate(city_traffic(now, self.cars, self.drones, incident=True,
                                                    detours=self.street_detours).items()):
            if self.tick % self.map_ticks == i % self.map_ticks:
                side = 600 if name.startswith("drone") else 200
                data = dict(grid=[side, side], xy=xy, observed=now)
                messages.append(packet("map", name, "dispatcher", now, side ** 2, .4, data))
        for i, robot in enumerate(self.robots):
            if now < robot.starts:
                continue
            interval = 16 if robot.done else 4
            if self.tick % interval == i % interval:
                data = dict(destination=robot.destination, anchor=robot.anchor, plan=robot.plan.copy(), done=robot.done,
                            started=robot.started,
                            edge=[robot.anchor, robot.next_point] if robot.started and robot.next_point else [],
                            xy=robot.estimate,
                            sigma=robot.sigma)
                messages.append(packet("status", robot.name, "dispatcher", now, 0, .6, data))
            if robot.started and not robot.done and self.tick % self.map_ticks == i % self.map_ticks:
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
                    endpoints={**city_traffic(self.now, self.cars, self.drones, incident=True,
                                              detours=self.street_detours), "car": (0.0, self.car_y),
                               **{robot.name: robot.xy for robot in self.robots if self.now >= robot.starts}})

    def receive(self, reply):
        now = self.now
        self.last_network, self.last_dispatcher = reply["network"], reply["dispatcher"]
        for message in reply["local"]:
            if message["kind"] == "warning":
                candidate = message["payload"]
                if self.car_warning is None or candidate["observed"] > self.car_warning["observed"]:
                    self.car_warning = candidate
            elif message["kind"] == "crossing_clear":
                if now - message["payload"]["observed"] <= .25:
                    self.crossing_window_until = max(self.crossing_window_until,
                                                     message["payload"]["clear_until"])
            elif message["kind"] == "street_route":
                self.street_detours.add(int(message["recipient"].split("_")[1]))
            elif message["kind"] == "admission":
                robot = self.by_name[message["recipient"]]
                if not robot.started:
                    robot.plan = message["payload"]
                    robot.admission_due = message["due"]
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
            if robot.started and not robot.done:
                self.fixes_used += 1
                self.position_errors.append(math.dist(robot.estimate, robot.xy))

        self.local_only.update_car()
        self.local_only.tick += 1
        self.update_car()
        self.update_robots(self.robots)
        self.update_robots(self.independent)
        self.tick += 1

    def clear_crossing_exit(self, start, goal, distance, step, neighbors):
        low, high = self.crossing_band
        exit_y = high if goal[1] > start[1] else low
        steps = math.ceil(distance * (exit_y - start[1]) / (goal[1] - start[1]) / step)
        dx, dy = ((target - origin) / distance for origin, target in zip(start, goal))
        travel = min(distance, steps * step)
        exit_xy = (start[0] + dx * travel, start[1] + dy * travel)
        if any(boxes_overlap(start, exit_xy, ROVER_SIZE, point, point, ROVER_SIZE, ROVER_GAP)
               for point in neighbors):
            return None

        previous = start
        for index in range(steps):
            time = self.now + index * DT
            travel = min(distance, (index + 1) * step)
            following = (start[0] + dx * travel, start[1] + dy * travel)
            if any(boxes_overlap(previous, following, ROVER_SIZE, (x, y), (x + speed * DT, y),
                                 CYCLIST_SIZE, BIKE_GAP)
                   for (x, y), speed in cyclist_traffic(time, self.cyclist_count)):
                return None
            if any(circles_overlap(previous, following, ROVER_RADIUS, (x, y), (x + speed * DT, y),
                                   WALKER_CLEARANCE - ROVER_RADIUS)
                   for (x, y), speed in pedestrian_traffic(time, self.pedestrians, lookahead=DT)):
                return None
            previous = following
        return exit_xy

    def update_robots(self, fleet):
        now = self.now
        if fleet is self.independent:
            if self.baseline_repair_seen is None and any(r.knows_repair for r in fleet):
                self.baseline_repair_seen = now
            if self.baseline_repair_seen is not None and now - self.baseline_repair_seen >= 5.:
                for r in fleet:
                    r.knows_repair = True
        active = {r.name: r for r in fleet if r.started and not r.done}
        starts = {name: rover.xy for name, rover in active.items()}
        crossings = [r for r in active.values() if r.crossing_exit is not None]
        merge_turns = {}
        for rover in active.values():
            target = rover.next_point
            approaches = MERGE_APPROACHES.get((rover.anchor, target), ())
            if not any(conflict_with_approach(rover.xy, other, target, .08) for other in approaches):
                rover.merge_arrival = None
                continue
            if rover.merge_arrival is None:
                rover.merge_arrival = now
            # A rover already in the shared swept area clears it first.
            entered = any(conflict_with_approach(rover.xy, other, target) for other in approaches)
            order = not entered, rover.merge_arrival, math.dist(rover.xy, WAYPOINTS[target]), rover.starts
            if target not in merge_turns or order < merge_turns[target][0]:
                merge_turns[target] = order, rover

        def occupied(robot, position):
            return any(boxes_overlap(robot.xy, position, ROVER_SIZE, starts[name], other.xy,
                                     ROVER_SIZE, ROVER_GAP)
                       for name, other in active.items() if other is not robot)

        def crossing_reserved(position):
            return any(boxes_overlap(position, position, ROVER_SIZE, rover.xy, rover.crossing_exit,
                                     ROVER_SIZE, ROVER_GAP) for rover in crossings)

        ready = [r for r in fleet if not r.done and now >= r.starts]
        ready.sort(key=lambda r: (r.crossing_exit is None, not r.started,
                                  math.dist(r.xy, WAYPOINTS[r.next_point]) if r.next_point else 0., r.starts))
        for robot in ready:
            if not robot.started:
                if (fleet is self.robots and robot.admission_due < now) or crossing_reserved(robot.xy) or occupied(robot, robot.xy):
                    continue
                robot.started = True
                robot.release_wait = now - robot.starts
                active[robot.name] = robot
                starts[robot.name] = robot.xy
            if (robot.anchor == "gate" and robot.next_point == "goal"
                    and now >= CLOSURE_TIME and math.dist(robot.xy, BLOCKER) < 1.8):
                robot.knows_repair = True
                robot.plan = route(robot.anchor, {("gate","goal")}, {}, robot.destination)

            target_name = robot.next_point
            if target_name is None:
                robot.done = True
                continue
            goal = WAYPOINTS[target_name]
            distance = math.dist(robot.xy, goal)
            # A narrow pedestrian access beside the works is traversed at walking pace.
            speed_limit = .55 if (robot.anchor, target_name) == ("gate","arcade") else 1.6
            if fleet is self.robots and self.last_dispatcher.get("slow_zone") and (robot.anchor, target_name) == ("fork", "gate"):
                speed_limit = min(speed_limit, 1.3)
            move = min(distance, speed_limit * DT)
            if distance > 0:
                next_xy = tuple(p + (q - p) * move / distance for p, q in zip(robot.xy, goal))
            else:
                next_xy = robot.xy
            robot.waiting = False
            if robot.crossing_exit is None:
                obstruction = now >= CLOSURE_TIME and boxes_overlap(
                    robot.xy, next_xy, ROVER_SIZE, BLOCKER, BLOCKER, REPAIR_SIZE, .04)
                turn = merge_turns.get(target_name)
                leader = turn[1] if turn else None
                merge_busy = (leader is not None and leader.next_point == target_name
                              and leader.anchor in MERGE_APPROACHES.get((robot.anchor, target_name), ())
                              and conflict_with_approach(next_xy, leader.anchor, target_name)
                              and not conflict_with_approach(robot.xy, leader.anchor, target_name))
                robot.waiting = merge_busy or obstruction or occupied(robot, next_xy) or crossing_reserved(next_xy)
                if not robot.waiting and self.crossing_band and self.crossing_band[0] < next_xy[1] < self.crossing_band[1]:
                    neighbors = (other.xy for other in active.values() if other is not robot)
                    robot.crossing_exit = self.clear_crossing_exit(robot.xy, goal, distance, speed_limit * DT, neighbors)
                    robot.waiting = robot.crossing_exit is None
                    if not robot.waiting:
                        crossings.append(robot)
                if robot.waiting:
                    robot.waited += DT
                    continue
            dx, dy = (next_xy[i] - robot.xy[i] for i in (0, 1))
            robot.xy = next_xy
            if robot.crossing_exit is not None and math.dist(next_xy, robot.crossing_exit) <= 1e-8:
                crossings.remove(robot)
                robot.crossing_exit = None
            robot.estimate = (robot.estimate[0] + dx + .025 * move,
                              robot.estimate[1] + dy - .013 * move)
            robot.sigma = math.hypot(robot.sigma, .08 * move**.5)
            if distance <= move + 1e-8:
                robot.merge_arrival = None
                robot.anchor = target_name
                robot.plan = robot.plan[1:]
                robot.done = target_name == robot.destination
                if not robot.done and fleet is self.independent:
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
            "dispatch_pending": sum(not robot.started and robot.starts <= self.now for robot in self.robots),
            "dispatch_wait_s": round(sum(robot.release_wait if robot.started else max(0., self.now - robot.starts)
                                         for robot in self.robots), 2),
            "rerouted": len(self.rerouted), "first_reroute_s": self.first_reroute,
            "first_camera_s": self.first_camera, "first_car_sight_s": self.first_local,
            "brake_start_s": self.first_brake, "stop_margin_m": self.stop_margin,
            "car_contact": self.contact, "car_y": self.car_y, "car_speed_mps": self.v,
            "street_detours": len(self.street_detours),
            "signal_robot_green": (self.now % 8.) < 4.,
            "car_reason": self.car_reason, "first_brake_reason": self.first_brake_reason,
            "fixes_used": self.fixes_used,
            "mean_fix_error_m": (sum(self.position_errors) / len(self.position_errors)
                                 if self.position_errors else None),
            "done": self.now >= DURATION,
        }
        return {**self.last_network, **self.last_dispatcher, **result}

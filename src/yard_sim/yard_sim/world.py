"""World, sensor generation, and onboard controllers."""
import math
import random
from dataclasses import dataclass, field

from .scene import BLOCKER, CAMERA, CLOSURE_TIME, DT, DURATION, WAYPOINTS, hits_van, packet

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
    return_to_anchor: list = field(default_factory=list)
    started: bool = False
    done: bool = False
    waiting: bool = False
    estimate: tuple = WAYPOINTS["start"]
    sigma: float = .30
    fix_ghz: float | None = None

    @property
    def next_point(self):
        return self.anchor if self.return_to_anchor else self.plan[1] if len(self.plan) > 1 else None


class World:
    def __init__(self, robots=32, seed=1, map_rate=5.0):
        if not 1 <= robots <= 80 or map_rate not in (1.0, 2.0, 5.0, 10.0):
            raise ValueError("robots must be between 1 and 80; map_rate must be 1, 2, 5 or 10")
        self.robots = [Robot(f"rover_{i:02}", i * .46) for i in range(robots)]
        self.by_name = {robot.name: robot for robot in self.robots}
        self.map_ticks = round(1.0 / (map_rate * DT))
        self.random = random.Random(seed)
        self.tick = 0
        self.car_y, self.v = -15.0, CAR_CRUISE
        self.car_warning = None
        self.car_reason = "Cruise"
        self.first_brake = self.stop_margin = self.first_camera = self.first_local = None
        self.first_reroute = None
        self.first_brake_reason = None
        self.rerouted = set()
        self.contact = False
        self.fixes_used = 0
        self.position_errors = []
        self.last_network = {}
        self.last_dispatcher = {}

    @property
    def now(self):
        return round(self.tick * DT, 6)

    @property
    def cyclist(self):
        return (-12.0 + 2.8 * self.now, 0.0)

    def camera_sees(self):
        return math.dist(CAMERA, self.cyclist) <= 18.0 and not hits_van(CAMERA, self.cyclist)

    def local_sees(self):
        return abs(self.cyclist[0]) <= 16.0 and not hits_van((0.0, self.car_y), self.cyclist)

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
        for i, robot in enumerate(self.robots):
            if self.tick % 4 == i % 4:
                data = dict(anchor=robot.anchor, plan=robot.plan.copy(), done=robot.done,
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
                    endpoints={"car": (0.0, self.car_y),
                               **{robot.name: robot.xy for robot in self.robots if not robot.done}})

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
                if (not robot.return_to_anchor and replacement[1] != robot.next_point
                        and math.dist(robot.xy, WAYPOINTS[robot.anchor]) > 1e-6):
                    # The blocked lane has room to turn back beside the forward queue.
                    x, _ = robot.xy
                    anchor_x, _ = WAYPOINTS[robot.anchor]
                    robot.return_to_anchor = [(x, -2.8), (anchor_x, -2.8)]
                robot.plan = replacement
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

        self.update_car()
        self.update_robots()
        self.tick += 1

    def update_car(self):
        now, initial_y, initial_v = self.now, self.car_y, self.v
        local = self.local_sees()
        if local and self.first_local is None:
            self.first_local = now
        horizon = max(0.0, -initial_y / max(initial_v, 2.0))
        warning = self.car_warning
        # Reserve space for a target that will overlap the lane while the car occupies it.
        local_risk = local and self.cyclist[0] < 1.4 and self.cyclist[0] + 2.8 * (horizon + 1.0) > -1.4
        remote_risk = bool(warning and now - warning["observed"] <= .3
                           and warning["x"] + warning["vx"] * (now - warning["observed"]) < 1.4
                           and warning["x"] + warning["vx"] * (now - warning["observed"] + horizon + 1.0) > -1.4)
        clear_view = not hits_van((0.0, initial_y), (-5.6, 0.0))
        speed = CAR_CRUISE
        reason = "Cruise"
        if initial_y <= STOP_LINE_Y and (local_risk or remote_risk):
            speed = math.sqrt(2.0 * 2.2 * max(0.0, CAUTION_LINE_Y - initial_y))
            if initial_y > CAUTION_LINE_Y:
                speed = math.sqrt(2.0 * 2.2 * max(0.0, STOP_LINE_Y - initial_y))
            reason = "Onboard brake / camera warning" if remote_risk and not local_risk else "Onboard brake / own sensor"
        elif initial_y <= STOP_LINE_Y and not clear_view:
            # Slow before the blind edge and wait there while the crossing is occupied.
            speed = min(1.5 + max(0.0, CAUTION_LINE_Y - initial_y), speed)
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
            self.car_y, self.v = 6.4, 0.0
            reason = "Exited courtyard"
        self.car_reason = reason
        self.contact |= abs(self.cyclist[0]) <= 1.2 and -.35 <= self.car_y <= 4.7

    def update_robots(self):
        now = self.now
        merge_owner = next((robot for robot in self.robots if robot.return_to_anchor), None)
        for robot in self.robots:
            if robot.done or now < robot.starts:
                continue
            if not robot.started:
                if any(other.started and not other.done and math.dist(robot.xy, other.xy) < .52
                       for other in self.robots):
                    continue
                robot.started = True
            target_name = robot.next_point
            if target_name is None:
                robot.done = True
                continue
            # Hold behind the merge until returning robots have cleared its crosswalk.
            if ((robot.return_to_anchor and robot is not merge_owner)
                    or (merge_owner and not robot.return_to_anchor and target_name == "east"
                        and robot.xy[1] < -3.5)):
                robot.waiting = True
                continue
            goal = robot.return_to_anchor[0] if robot.return_to_anchor else WAYPOINTS[target_name]
            distance = math.dist(robot.xy, goal)
            move = min(distance, 1.6 * DT)
            if distance > 0:
                next_xy = tuple(p + (q - p) * move / distance for p, q in zip(robot.xy, goal))
            else:
                next_xy = robot.xy
            # Forward progress requires clear space from the onboard range sensor.
            obstruction = (now >= CLOSURE_TIME and math.dist(next_xy, BLOCKER) < .65)
            nearby = any(other.started and not other.done and other is not robot
                         and math.dist(next_xy, other.xy) < .52
                         and math.dist(next_xy, other.xy) < math.dist(robot.xy, other.xy) - 1e-8
                         for other in self.robots)
            robot.waiting = obstruction or nearby
            if robot.waiting:
                continue
            dx, dy = (next_xy[i] - robot.xy[i] for i in (0, 1))
            robot.xy = next_xy
            robot.estimate = (robot.estimate[0] + dx + .025 * move,
                              robot.estimate[1] + dy - .013 * move)
            robot.sigma = math.hypot(robot.sigma, .08 * move**.5)
            if distance <= move + 1e-8:
                if robot.return_to_anchor:
                    robot.return_to_anchor.pop(0)
                else:
                    robot.anchor = target_name
                    robot.plan = robot.plan[1:]
                    robot.done = target_name == "goal"

    def state(self):
        result = {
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

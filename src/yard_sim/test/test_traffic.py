import unittest
from collections import defaultdict
from dataclasses import dataclass

from yard_sim.collision import box_circle_overlap, boxes_overlap, circles_overlap
from yard_sim.compare import simulate
from yard_sim.scene import (
    BLOCKER, BUILDINGS, CLOSURE_TIME, COURTYARD_ROAD_HALF_WIDTH, COURTYARD_ROAD_X,
    CYCLIST_LENGTH, CYCLIST_WIDTH, DRONE_SIZE,
    PASSENGER_CAR_SIZE, PEDESTRIAN_RADIUS, REPAIR_SIZE, ROVER_SIZE, STREET_CAR_SIZE, WAYPOINTS,
    city_traffic, cyclist_tracks, pedestrian_tracks, truck_bounds,
)
from yard_sim.viewer import DEFAULT
from yard_sim.world import Robot, World


@dataclass(frozen=True)
class Body:
    xy: tuple
    size: tuple
    air: bool = False
    round: bool = False


def rectangle(bounds):
    left, right, bottom, top = bounds
    return Body(((left + right) / 2, (bottom + top) / 2), (right - left, top - bottom))


def scene_bodies(world):
    bodies = {f"building_{i}": rectangle(bounds) for i, bounds in enumerate(BUILDINGS)}
    bodies["truck"] = rectangle(truck_bounds(world.now))
    if world.now >= CLOSURE_TIME:
        bodies["repair"] = Body(BLOCKER, REPAIR_SIZE)
    for name, xy in city_traffic(world.now, world.cars, world.drones).items():
        air = name.startswith("drone")
        bodies[name] = Body(xy, DRONE_SIZE if air else STREET_CAR_SIZE, air=air)
    for index, (xy, _) in cyclist_tracks(world.now, world.cyclist_count).items():
        bodies[f"bike_{index}"] = Body(xy, (CYCLIST_LENGTH, CYCLIST_WIDTH))
    for index, (xy, _) in pedestrian_tracks(world.now, world.pedestrians).items():
        bodies[f"person_{index}"] = Body(xy, (2 * PEDESTRIAN_RADIUS,) * 2, round=True)
    return bodies


def contact(a, b, start_a, start_b):
    if a.round and b.round:
        return circles_overlap(start_a, a.xy, a.size[0] / 2, start_b, b.xy, b.size[0] / 2)
    if a.round:
        return box_circle_overlap(start_b, b.xy, b.size, start_a, a.xy, a.size[0] / 2)
    if b.round:
        return box_circle_overlap(start_a, a.xy, a.size, start_b, b.xy, b.size[0] / 2)
    return boxes_overlap(start_a, a.xy, a.size, start_b, b.xy, b.size)


def contacts(previous, current):
    bounds = []
    for name, body in current.items():
        start = previous.get(name, body).xy
        half_x, half_y = (axis / 2 for axis in body.size)
        bounds.append((min(start[0], body.xy[0]) - half_x, max(start[0], body.xy[0]) + half_x,
                       min(start[1], body.xy[1]) - half_y, max(start[1], body.xy[1]) + half_y,
                       name, body, start))
    bounds.sort(key=lambda entry: entry[0])
    for i, (_, right, bottom, top, name, body, start) in enumerate(bounds):
        for left2, _, bottom2, top2, name2, body2, start2 in bounds[i+1:]:
            if left2 >= right:
                break
            if body.air == body2.air and bottom < top2 and bottom2 < top and contact(body, body2, start, start2):
                yield name, name2


class TrafficTest(unittest.TestCase):
    def test_observed_blind_exit_activates_zone(self):
        from yard_sim.dispatcher import Dispatcher
        from yard_sim.scene import packet
        dispatch = Dispatcher()
        message = packet("blind_exit", "car", "dispatcher", 2., 0, .4,
                         {"xy": [0., -3.], "observed": 2.})
        dispatch.receive(2., [message])
        self.assertTrue(dispatch.state()["slow_zone"])
        self.assertFalse(Dispatcher().state()["slow_zone"])

    def test_street_incident_causes_delivered_detours(self):
        from yard_sim.scene import STREET_INCIDENT_X
        snapshots = []
        def capture(world, state):
            if abs(world.now - 8.0) < .001:
                snapshots.append((world.car_y, world.local_only.car_y))
            for name, xy in city_traffic(world.now, world.cars, 0, incident=True,
                                         detours=world.street_detours).items():
                if name.startswith("sedan_") and int(name.split("_")[1]) in world.street_detours:
                    self.assertLessEqual(xy[1], -14.4 + 1e-9)
        result = simulate(**DEFAULT, record=capture)
        self.assertGreater(result["street_detours"], 0)
        self.assertGreater(snapshots[0][0], snapshots[0][1] + 1.)
        self.assertFalse(result["car_contact"] or result["local_only"]["contact"])
        queued = city_traffic(8.5, DEFAULT["cars"], 0, incident=True)
        diverted = city_traffic(8.5, DEFAULT["cars"], 0, incident=True, detours={2})
        self.assertLess(queued["sedan_2"][0], STREET_INCIDENT_X)
        self.assertLess(diverted["sedan_2"][1], queued["sedan_2"][1])

    def test_cyclists_wait_with_both_wheels_off_the_road(self):
        road_left = COURTYARD_ROAD_X - COURTYARD_ROAD_HALF_WIDTH
        for time in (7., 9., 12.):
            queue = [xy for xy, speed in cyclist_tracks(time, 16).values() if speed == 0.]
            self.assertTrue(queue)
            for x, _ in queue:
                self.assertLess(x + CYCLIST_LENGTH / 2, road_left)
        (x, _), speed = cyclist_tracks(13., 16)[2]
        self.assertGreater(x + CYCLIST_LENGTH / 2, road_left)
        self.assertGreater(speed, 0.)

    def test_colliders_detect_contacts_between_ticks(self):
        box = Body((1., 0.), (.4, .4))
        person = Body((0., 0.), (.3, .3), round=True)
        self.assertTrue(contact(box, person, (-1., 0.), person.xy))
        self.assertFalse(contact(box, person, (-1., .85), (0., -.65)))
        self.assertTrue(boxes_overlap((-1., 0.), (1., 0.), box.size, (1., 0.), (-1., 0.), box.size))

    def test_rover_approaches_a_clear_merge_without_waiting(self):
        world = World(robots=0, cyclists=0, pedestrians=0)
        approaching = Robot("approaching", 0., (5.55, -4.6), "start", ["start", "fork", "east"], started=True)
        closer = Robot("closer", 0., (6.7, -5.0), "shop", ["shop", "fork", "arcade"], started=True)
        world.update_robots([approaching, closer])
        self.assertAlmostEqual(approaching.xy[0], 5.63)
        self.assertFalse(approaching.waiting)

    def test_scene_safety_and_resumption(self):
        full = dict(robots=80, cars=30, drones=8, pedestrians=40, cyclists=16)
        cases = ({}, full, full | dict(generation="5g", weather="rain", seed=1234),
                 full | dict(generation="4g", weather="outage"), full | dict(pedestrians=0),
                 full | dict(cyclists=0), dict(robots=0, cars=2, drones=0, pedestrians=0, cyclists=0))
        for case_index, config in enumerate(cases):
            with self.subTest(config=config):
                previous = [{}, {}]
                passages = defaultdict(list)
                peak_waiting = [0, 0]
                started = [0, 0]

                def verify(world, _state):
                    common = scene_bodies(world)
                    for mode, (fleet, car) in enumerate(((world.robots, world), (world.independent, world.local_only))):
                        started[mode] = sum(rover.started for rover in fleet)
                        peak_waiting[mode] = max(peak_waiting[mode], sum(
                            rover.started and rover.waiting and not rover.done for rover in fleet))
                        current = common.copy()
                        before = previous[mode].copy()
                        current["car"] = Body((0., car.car_y - PASSENGER_CAR_SIZE[1] / 2), PASSENGER_CAR_SIZE)
                        for rover in fleet:
                            if rover.started and (not rover.done or rover.name in previous[mode]):
                                current[rover.name] = Body(rover.xy, ROVER_SIZE)
                                before.setdefault(rover.name, Body(WAYPOINTS[rover.anchor], ROVER_SIZE))
                            last = previous[mode].get(rover.name)
                            if last and rover.xy[0] == 7 and last.xy[1] < 0 <= rover.xy[1]:
                                passages[mode].append(world.now)
                        self.assertIsNone(next(contacts(before, current), None),
                                          f"Contact at {world.now:.2f}s in mode {mode}")
                        for rover in fleet:
                            if rover.done:
                                current.pop(rover.name, None)
                        previous[mode] = current

                result = simulate(**(DEFAULT | config), record=verify)
                if case_index == 1:
                    self.assertGreaterEqual(started[0], started[1])
                    self.assertLess(peak_waiting[0], peak_waiting[1] / 2)
                    self.assertGreater(result["tasks_done"], result["baseline_done"])
                    self.assertGreater(result["dispatch_pending"], 0)
                    for mode in (0, 1):
                        between_groups = [t for t in passages[mode] if 8.6 <= t < 14.5]
                        self.assertGreaterEqual(len(between_groups), 2, passages)
                        self.assertLess(between_groups[0], 9.2)
                        self.assertLess(between_groups[1], 13.4)


if __name__ == "__main__":
    unittest.main()

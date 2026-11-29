"""Map, geometry, and the common message envelope."""

import json
import math
from functools import lru_cache
from heapq import heappop, heappush

DT = 0.05
DURATION = 24.0
TRUCK = (-3.65, -1.10, -13.05, -.55)
TRUCK_APPROACH_SPEED = .8
TRUCK_APPROACH_TIME = 3.0
CYCLIST_SPEED = 2.8
CYCLIST_START_X = -12.0
CYCLIST_END_X = 22.0
CYCLIST_LENGTH = 1.5
CYCLIST_WIDTH = .45
BIKE_LANE_WIDTH = 1.25
CYCLIST_SPACING = 2.4
PEDESTRIAN_SPEED = 1.2
PEDESTRIAN_LANES = (.65, 1.15)
PEDESTRIAN_RADIUS = .15
ROVER_SIZE = (.43, .43)
STREET_CAR_SIZE = (3.7, 1.55)
PASSENGER_CAR_SIZE = (1.78, 3.9)
DRONE_SIZE = (.60, .60)
REPAIR_SIZE = (.75, .82)
STREET_LANES = (-14.4, -17.6)
COURTYARD_ROAD_X = -1.2
COURTYARD_ROAD_HALF_WIDTH = 3.125
CAMERA = (-8.0, 2.3)
BASE = (-8.5, 5.0)
REFLECTOR = (0.6, -4.2)
RELAY = (2.3, 5.6)
RELAYS = (RELAY, (-5., -13.), (3., -13.), (14., -13.), (21., -3.))
REFLECTORS = (REFLECTOR, (8., 1.3), (15., -6.2))
NORTH_PATH_Y = 2.30
WAYPOINTS = {
    "gate": (9.1,-4.6), "arcade": (10.5,-1.9), "clinic": (19., -6.), "house": (18., NORTH_PATH_Y),
    "shop": (6., -6.7), "lobby": (13., NORTH_PATH_Y), "depot": (2., NORTH_PATH_Y),
    "start": (4.0, -4.6), "fork": (7.0, -4.6), "goal": (15.0, -4.6),
    "east": (7.0, NORTH_PATH_Y), "north": (15.0, NORTH_PATH_Y),
}
ORIGINS = ("start", "shop", "lobby", "depot")
EDGES = (("fork","arcade"), ("arcade","goal"), ("goal","clinic"), ("north","house"), ("shop","fork"), ("lobby","north"), ("depot","east"), ("start", "fork"), ("fork","gate"), ("gate","goal"), ("gate","arcade"), ("fork", "east"),
         ("east", "north"), ("north", "goal"))
BLOCKER = (10.6, -4.6)
CLOSURE_TIME = 1.65


BUILDINGS = ((4, 12, -12, -7), (-11, -6, -11, -5), (10, 20, 2.65, 6), (16,20,-12,-7), (-11,-7,-3,-.8), (3.4,7.8,3,5.8))


STREET_INCIDENT_TIME = 6.0
STREET_INCIDENT_X = 14.0
STREET_BYPASS_Y = -21.4
STREET_BYPASS_ENTRY_X = 1.8
STREET_BYPASS_EXIT_X = 21.0


def city_traffic(now, cars=7, drones=2, incident=False, detours=()):
    result = {}
    # The eastbound lane yields while the trailer is still leaving the street.
    approach = TRUCK_APPROACH_SPEED * TRUCK_APPROACH_TIME
    clear_y = STREET_LANES[0] + STREET_CAR_SIZE[1] / 2 + .10
    clear_at = (clear_y - TRUCK[2] + approach) / TRUCK_APPROACH_SPEED
    stop_x = TRUCK[0] - STREET_CAR_SIZE[0] / 2 - .15
    leader_limit = stop_x + 5.0 * max(0.0, now - clear_at)
    for i in range(cars - 2):
        direction = 1 if i % 2 == 0 else -1
        index = i // 2
        if direction == 1:
            x = min(-11 + now * 5. - index * 22, leader_limit - index * (STREET_CAR_SIZE[0] + .50))
            if incident and now >= STREET_INCIDENT_TIME and index >= 1:
                if i in detours:
                    # Follow the courtyard street, the northern link and the eastern return.
                    # Progress is distance along the road, so corners do not teleport cars.
                    progress = x - STREET_BYPASS_ENTRY_X
                    vertical = STREET_LANES[0] - STREET_BYPASS_Y
                    horizontal = STREET_BYPASS_EXIT_X - STREET_BYPASS_ENTRY_X
                    if progress < 0:
                        y = STREET_LANES[0]
                    elif progress < vertical:
                        x = STREET_BYPASS_ENTRY_X
                        y = STREET_LANES[0] - progress
                    elif progress < vertical + horizontal:
                        x = STREET_BYPASS_ENTRY_X + progress - vertical
                        y = STREET_BYPASS_Y
                    elif progress < 2 * vertical + horizontal:
                        x = STREET_BYPASS_EXIT_X
                        y = STREET_BYPASS_Y + (progress - vertical - horizontal)
                    else:
                        x = STREET_BYPASS_EXIT_X + progress - (2 * vertical + horizontal)
                        y = STREET_LANES[0]
                else:
                    x = min(x, STREET_INCIDENT_X - 4.0 - (index - 1) * (STREET_CAR_SIZE[0] + .5))
                    y = STREET_LANES[0]
            else:
                y = STREET_LANES[0]
        else:
            x = 21 - now * 5. + index * 22
            y = STREET_LANES[1]
        if (-20 if incident else -13) <= x <= 23:
            result[f'{"sedan" if direction == 1 else "taxi"}_{i}'] = (x, y)
    for i in range(drones):
        center = (8., -3.) if i % 2 == 0 else (-5., 3.)
        angle = now * .22 + (i // 2) * 1.6
        result[f'drone_{i}'] = (center[0] + 3 * math.cos(angle), center[1] + 1.3 * math.sin(angle))
    return result


def pedestrian_tracks(now, count, lookahead=0.0):
    # Enter the pavement at the depot and residential entrance in two separated lanes.
    traffic = {}
    for i in range(count):
        distance = now * PEDESTRIAN_SPEED - (i // 2) * 1.4
        # Include pedestrians entering within the lookahead step in swept checks.
        if -lookahead * PEDESTRIAN_SPEED <= distance <= 13:
            if i % 2 == 0:
                traffic[i] = (2 + distance, PEDESTRIAN_LANES[0]), PEDESTRIAN_SPEED
            else:
                traffic[i] = (15 - distance, PEDESTRIAN_LANES[1]), -PEDESTRIAN_SPEED
    return traffic


def pedestrian_traffic(now, count, lookahead=0.0):
    return list(pedestrian_tracks(now, count, lookahead).values())


def pedestrian_positions(now, count):
    return [position for position, _ in pedestrian_traffic(now, count)]


def truck_bounds(now):
    # Truck approaches the crossing, yields, then accelerates out of the courtyard.
    offset = (min(now, TRUCK_APPROACH_TIME) - TRUCK_APPROACH_TIME) * TRUCK_APPROACH_SPEED + max(0., now-5.5)*2.
    left,right,rear,front = TRUCK
    return left,right,rear+offset,front+offset


@lru_cache(maxsize=16)
def _cyclist_timeline(count):
    """Advance the same cyclist queue for both versions of the courtyard."""
    half_length = CYCLIST_LENGTH / 2 + .10
    half_width = CYCLIST_WIDTH / 2 + .025
    road_left = COURTYARD_ROAD_X - COURTYARD_ROAD_HALF_WIDTH
    stop_x = road_left - CYCLIST_LENGTH / 2 - .20
    clear_x = TRUCK[1] + half_length
    crossing_time = (clear_x - stop_x) / CYCLIST_SPEED
    positions = tuple(CYCLIST_START_X - i * 4.0 for i in range(count))
    frames = [positions]
    while positions[-1] <= CYCLIST_END_X:
        now = (len(frames) - 1) * DT
        updated = []
        for x in positions:
            next_x = x + CYCLIST_SPEED * DT
            if updated:
                next_x = min(next_x, updated[-1] - CYCLIST_SPACING)
            if x <= stop_x < next_x:
                enter = now + (stop_x - x) / CYCLIST_SPEED
                rear = truck_bounds(enter)[2]
                front = truck_bounds(enter + crossing_time)[3]
                # The truck advances in +y. Check the entire crossing interval.
                if rear <= half_width and front >= -half_width:
                    next_x = stop_x
            updated.append(next_x)
        positions = tuple(updated)
        frames.append(positions)
    return tuple(frames)


def cyclist_tracks(now, count):
    """Return the positions and speeds of active cyclists keyed by rider index."""
    if count <= 0 or now < 0:
        return {}
    frames = _cyclist_timeline(count)
    step = now / DT
    tick = math.floor(step + 1e-9)
    if tick >= len(frames) - 1:
        return {}
    fraction = max(0.0, step - tick)
    traffic = {}
    for i, (previous, following) in enumerate(zip(frames[tick], frames[tick + 1])):
        distance = following - previous
        x = previous + distance * fraction
        if CYCLIST_START_X <= x <= CYCLIST_END_X:
            traffic[i] = (x, 0.), distance / DT
    return traffic


def cyclist_traffic(now, count):
    return list(cyclist_tracks(now, count).values())


def cyclist_positions(now, count):
    return [position for position, _ in cyclist_traffic(now, count)]


def hits_obstacle(a, b, now=0.):
    return any(hits_rectangle(a, b, bounds) for bounds in (truck_bounds(now), *BUILDINGS))


def hits_rectangle(a, b, bounds):
    """Test a line segment against the opaque rectangle."""
    low, high = 0.0, 1.0
    for p, q, lower, upper in zip(a, b, bounds[::2], bounds[1::2]):
        delta = q - p
        if abs(delta) < 1e-9:
            if not lower <= p <= upper:
                return False
            continue
        enter, leave = sorted(((lower - p) / delta, (upper - p) / delta))
        low, high = max(low, enter), min(high, leave)
        if low > high:
            return False
    return True


def segment_distance(point, a, b):
    if a == b:
        return math.dist(point, a)
    dx, dy = b[0] - a[0], b[1] - a[1]
    fraction = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx**2 + dy**2)
    fraction = min(1.0, max(0.0, fraction))
    return math.dist(point, (a[0] + dx * fraction, a[1] + dy * fraction))


def edge_distance(point, edge):
    a, b = (WAYPOINTS[key] for key in edge)
    return segment_distance(point, a, b)


def route(start, blocked, load, destination="goal"):
    queue = [(0.0, [start])]
    visited = set()
    while queue:
        cost, path = heappop(queue)
        here = path[-1]
        if here == destination:
            return path
        if here in visited:
            continue
        visited.add(here)
        for a, b in EDGES:
            if a == here and (a, b) not in blocked:
                distance = math.dist(WAYPOINTS[a], WAYPOINTS[b])
                heappush(queue, (cost + distance + 1.0 * load.get((a, b), 0), path + [b]))
    return []


def packet(kind, sender, recipient, now, size, ttl, payload):
    message = dict(kind=kind, sender=sender, recipient=recipient, created=now,
                   due=round(now + ttl, 6), payload=payload)
    message["size"] = size + len(json.dumps(message, separators=(",", ":")).encode())
    return message

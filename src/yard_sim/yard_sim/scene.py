"""Map, geometry, and the common message envelope."""

import json
import math
from heapq import heappop, heappush

DT = 0.05
DURATION = 24.0
TRUCK = (-3.65, -1.10, -13.05, -.55)
CAMERA = (-8.0, 2.3)
BASE = (-8.5, 5.0)
REFLECTOR = (0.6, -4.2)
RELAY = (2.3, 5.6)
RELAYS = (RELAY, (-5., -13.), (3., -13.), (14., -13.), (21., -3.))
REFLECTORS = (REFLECTOR, (8., 1.3), (15., -6.2))
WAYPOINTS = {
    "gate": (9.1,-4.6), "arcade": (10.5,-1.9), "clinic": (19., -6.), "house": (18., 1.25),
    "shop": (6., -6.7), "lobby": (13., 1.45), "depot": (2., 1.55),
    "start": (4.0, -4.6), "fork": (7.0, -4.6), "goal": (15.0, -4.6),
    "east": (7.0, 0.3), "north": (15.0, 0.3),
}
ORIGINS = ("start", "shop", "lobby", "depot")
EDGES = (("fork","arcade"), ("arcade","goal"), ("goal","clinic"), ("north","house"), ("shop","fork"), ("lobby","north"), ("depot","east"), ("start", "fork"), ("fork","gate"), ("gate","goal"), ("gate","arcade"), ("fork", "east"),
         ("east", "north"), ("north", "goal"))
BLOCKER = (10.6, -4.6)
CLOSURE_TIME = 1.65


BUILDINGS = ((4, 12, -12, -7), (-11, -6, -11, -5), (10, 20, 2, 6), (16,20,-12,-7), (-11,-7,-3,-.8), (3.4,7.8,3,5.8))


def city_traffic(now, cars=7, drones=2):
    result = {}
    # Release from the two street entrances, at least 7 m between cars in each lane.
    for i in range(cars - 2):
        direction = 1 if i % 2 == 0 else -1
        x = (-11 + now * 5. - (i // 2) * 7) if direction == 1 else (21 - now * 5. + (i // 2) * 7)
        if -13 <= x <= 23:
            result[f'{"sedan" if direction == 1 else "taxi"}_{i}'] = (x, -14.4 if direction == 1 else -17.6)
    for i in range(drones):
        center = (8., -3.) if i % 2 == 0 else (-5., 3.)
        angle = now * .22 + (i // 2) * 1.6
        result[f'drone_{i}'] = (center[0] + 3 * math.cos(angle), center[1] + 1.3 * math.sin(angle))
    return result


def pedestrian_positions(now, count):
    # Enter the pavement at the depot and residential entrance in two separated lanes.
    positions = []
    for i in range(count):
        distance = now * 1.2 - (i // 2) * 1.4
        if 0 <= distance <= 13:
            positions.append((2 + distance if i % 2 == 0 else 15 - distance,
                              .65 if i % 2 == 0 else 1.15))
    return positions


def cyclist_positions(now, count):
    return [(-12 + 2.8 * now - i * 4, 0.) for i in range(count)
            if -12 <= -12 + 2.8 * now - i * 4 <= 22]


def truck_bounds(now):
    # Truck approaches the crossing, yields, then accelerates out of the courtyard.
    offset = -2.4 + min(now, 3.) * .8 + max(0., now-5.5)*2.
    left,right,rear,front = TRUCK
    return left,right,rear+offset,front+offset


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


def edge_distance(point, edge):
    """Distance from a point to the drawn segment."""
    a, b = (WAYPOINTS[key] for key in edge)
    dx, dy = b[0] - a[0], b[1] - a[1]
    fraction = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx**2 + dy**2)
    fraction = min(1.0, max(0.0, fraction))
    return math.dist(point, (a[0] + dx * fraction, a[1] + dy * fraction))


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

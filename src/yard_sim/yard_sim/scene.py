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


def city_traffic(now):
    # Two cars travel on opposite lanes of the service road. Drones fly survey loops.
    return {
        "sedan_2": (-18 + now * 1.32, -14.4),
        "sedan_3": (-25 + now * 1.32, -14.4),
        "taxi_2": (28 - now * .95, -17.6),
        "sedan": (-11 + now * 1.32, -14.4),
        "taxi": (21 - now * .95, -17.6),
        "drone_1": (8 + 5 * math.cos(now * .25), -3 + 2 * math.sin(now * .25)),
        "drone_2": (-5 + 3 * math.cos(now * .22), 3 + 2 * math.sin(now * .22)),
    }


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

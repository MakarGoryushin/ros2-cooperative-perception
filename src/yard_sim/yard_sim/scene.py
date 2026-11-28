"""Map, geometry, and the common message envelope."""

import json
import math
from heapq import heappop, heappush

DT = 0.05
DURATION = 24.0
VAN = (-4.5, -1.3, -10.0, -3.5)
CAMERA = (-8.0, 2.3)
BASE = (-8.5, 5.0)
REFLECTOR = (0.6, -4.2)
RELAY = (2.3, 5.6)
WAYPOINTS = {
    "start": (4.0, -4.6), "fork": (7.0, -4.6), "goal": (15.0, -4.6),
    "east": (7.0, 0.3), "north": (15.0, 0.3),
}
EDGES = (("start", "fork"), ("fork", "goal"), ("fork", "east"),
         ("east", "north"), ("north", "goal"))
BLOCKER = (10.6, -4.6)
CLOSURE_TIME = 1.65


def hits_van(a, b):
    """Test a line segment against the opaque rectangle."""
    low, high = 0.0, 1.0
    for p, q, lower, upper in zip(a, b, VAN[::2], VAN[1::2]):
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


def route(start, blocked, load):
    queue = [(0.0, [start])]
    visited = set()
    while queue:
        cost, path = heappop(queue)
        here = path[-1]
        if here == "goal":
            return path
        if here in visited:
            continue
        visited.add(here)
        for a, b in EDGES:
            if a == here and (a, b) not in blocked:
                distance = math.dist(WAYPOINTS[a], WAYPOINTS[b])
                heappush(queue, (cost + distance + 0.15 * load.get((a, b), 0), path + [b]))
    return []


def packet(kind, sender, recipient, now, size, ttl, payload):
    message = dict(kind=kind, sender=sender, recipient=recipient, created=now,
                   due=round(now + ttl, 6), payload=payload)
    message["size"] = size + len(json.dumps(message, separators=(",", ":")).encode())
    return message

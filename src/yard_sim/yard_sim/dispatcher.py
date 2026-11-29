"""Application-layer coordinator. Its sole inputs are delivered packets."""
from collections import Counter

from .scene import DT, EDGES, edge_distance, packet, route

# These limits count reserved routes, including rovers still approaching the segment.
ROUTE_CAPACITY = {("fork", "east"): 6, ("north", "goal"): 6,
                  ("arcade", "goal"): 12, ("gate", "goal"): 2}


class Dispatcher:
    def __init__(self):
        self.robots = {}
        self.blocked = set()
        self.first_closure = None
        self.admissions = {}
        self.slow_zone = False
        self.street_incident = False

    def receive(self, now, inbox):
        outgoing = []
        for message in inbox:
            kind, sender, data = message["kind"], message["sender"], message["payload"]
            if kind == "camera_track":
                alert = packet("warning", "dispatcher", "car", now, 0, 0.1, data)
                alert["due"] = message["due"]
                outgoing.append(alert)
                self.slow_zone = True
            elif kind == "crossing_clear":
                outgoing.append(packet("crossing_clear", "dispatcher", "car", now, 0, .25, data))
            elif kind == "blind_exit":
                self.slow_zone = True
            elif kind == "street_incident":
                self.street_incident = True
            elif kind == "street_status" and self.street_incident:
                outgoing.append(packet("street_route", "dispatcher", sender, now, 0, .6,
                                       {"via": "southern_bypass", "incident": data["incident"]}))
            elif kind == "status":
                self.robots[sender] = (now, data)
                if data["started"]:
                    self.admissions.pop(sender, None)
            elif kind == "map" and data.get("obstacle"):
                point, sigma = data["obstacle"], data["sigma"]
                candidates = sorted((edge_distance(point, edge), edge) for edge in EDGES)
                (nearest, edge), (second, _) = candidates[:2]
                # A highly uncertain fix cannot identify which nearby road is blocked.
                if nearest < 0.75 + sigma and second - nearest > 2 * sigma:
                    if edge not in self.blocked:
                        self.blocked.add(edge)
                        if self.first_closure is None:
                            self.first_closure = now
        if round(now / DT) % 8 == 0:
            self.admissions = {name: grant for name, grant in self.admissions.items()
                               if now - grant[0] < 1.2}
            live = {name: info for name, (_, info) in self.robots.items()
                    if info["started"] and not info["done"]}
            load = Counter(edge for info in live.values()
                           for edge in zip(info["plan"], info["plan"][1:]))
            load.update(edge for _, path in self.admissions.values() for edge in zip(path, path[1:]))
            # The observed blind exit makes the adjacent approach costly to reserve.
            # It remains passable, so the planner can use it if no other path exists.
            if self.slow_zone:
                load[("fork", "gate")] += 8
                load[("gate", "arcade")] += 8
            for name, info in sorted(live.items()):
                previous = list(zip(info["plan"], info["plan"][1:]))
                if not self.blocked.intersection(previous) and not (self.slow_zone and ("fork", "gate") in previous):
                    continue
                load.subtract(previous)
                path = route(info["anchor"], self.blocked, load, info.get("destination","goal"))
                load.update(zip(path, path[1:]) if path else previous)
                if path and path != info["plan"]:
                    outgoing.append(packet("route", "dispatcher", name, now, 0, 0.6, path))
            for name, (seen, info) in sorted(self.robots.items()):
                if now - seen > 1.0 or info["started"] or name in self.admissions:
                    continue
                full = {edge for edge, capacity in ROUTE_CAPACITY.items() if load[edge] >= capacity}
                path = route(info["anchor"], self.blocked | full, load, info["destination"])
                if not path:
                    continue
                self.admissions[name] = now, path
                load.update(zip(path, path[1:]))
                outgoing.append(packet("admission", "dispatcher", name, now, 0, .6, path))
        return outgoing

    def state(self):
        return {"blocked": sorted(self.blocked), "first_closure_s": self.first_closure,
                "slow_zone": self.slow_zone, "street_incident": self.street_incident}

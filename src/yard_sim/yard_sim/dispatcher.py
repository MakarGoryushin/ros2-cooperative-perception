"""Application-layer coordinator. Its sole inputs are delivered packets."""
from collections import Counter

from .scene import DT, EDGES, edge_distance, packet, route


class Dispatcher:
    def __init__(self):
        self.robots = {}
        self.blocked = set()
        self.first_closure = None

    def receive(self, now, inbox):
        outgoing = []
        for message in inbox:
            kind, sender, data = message["kind"], message["sender"], message["payload"]
            if kind == "camera_track":
                alert = packet("warning", "dispatcher", "car", now, 0, 0.1, data)
                alert["due"] = message["due"]
                outgoing.append(alert)
            elif kind == "status":
                self.robots[sender] = (now, data)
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
            live = {name: info for name, (seen, info) in self.robots.items()
                    if now - seen <= 1.0 and not info["done"]}
            load = Counter(edge for info in live.values()
                           for edge in zip(info["plan"], info["plan"][1:]))
            for name, info in sorted(live.items()):
                previous = list(zip(info["plan"], info["plan"][1:]))
                load.subtract(previous)
                path = route(info["anchor"], self.blocked, load, info.get("destination","goal"))
                load.update(zip(path, path[1:]) if path else previous)
                if path and path != info["plan"]:
                    outgoing.append(packet("route", "dispatcher", name, now, 0, 0.6, path))
        return outgoing

    def state(self):
        return {"blocked": sorted(self.blocked), "first_closure_s": self.first_closure}

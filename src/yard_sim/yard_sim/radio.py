"""Packet transport and modelled radio ranging for the courtyard."""
import heapq
import itertools
import math
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace

from .scene import BASE, DT, REFLECTORS, RELAYS, hits_obstacle


@dataclass(frozen=True)
class Band:
    ghz: float
    rate: float
    budget: float
    k_rain: float
    alpha: float
    range_sigma_m: float
    angle_sigma_rad: float


# TS 38.104 table 5.3.2-1 and TS 38.306 §4.1.2, with model assumptions
# of one spatial layer, 16-QAM, code rate .55 and available slot share .55.
LOW = Band(3.5, 106 * 12 * 28_000 * 4 * .55 * .92 * .55,
           80.0, .0001155, 1.4544, .22, math.radians(1.0))
# Exploratory high-band link, assuming 200 MHz, 2 bit/s/Hz, and .55 availability.
HIGH = Band(150.0, 200e6 * 2 * .55, 100.3, 1.5823, .6494, .07, math.radians(.3))


# LTE band 42, 20 MHz, normal CP. Use the same scheduling share and MCS as LOW.
LTE = replace(LOW, rate=100 * 12 * 14_000 * 4 * .55 * .92 * .55)
PROFILES = {"4g": (LTE,), "5g": (LOW,), "6g": (HIGH, LOW)}


def margin(band, a, b, rain, extra_loss=0.0, distance=None):
    distance = max(.5, math.dist(a, b) if distance is None else distance)
    free_space = 20 * math.log10(4 * math.pi * distance * band.ghz * 1e9 / 299_792_458)
    rain_loss = band.k_rain * rain ** band.alpha * distance / 1000
    return band.budget - free_space - rain_loss - extra_loss


class Network:
    def __init__(self, generation="6g", weather="dry", rain_rate=60.0,
                 allow_reflector=True, allow_relay=True, seed=1, positioning=True):
        self.generation, self.weather, self.rain_rate = generation, weather, rain_rate
        self.allow_reflector, self.allow_relay = allow_reflector, allow_relay
        self.positioning = positioning
        self.random = random.Random(seed)
        self.queues = (deque(), deque())
        self.inflight = []
        self.sequence = itertools.count()
        self.available_at = 0.0
        self.sent, self.delivered, self.dropped = Counter(), Counter(), Counter()
        self.bands, self.routes = Counter(), Counter()
        self.latencies = defaultdict(list)
        self.recent_paths = {}
        self.map_bytes = 0
        self.current_link = None
        self.last_warning_link = None
        self.low_devices = set()
        self.last_band = {}
        self.first_switch = None
        self.first_warning = None
        self.peak_queue = 0

    def rain(self, now):
        if self.weather == "dry":
            return 0.0
        return self.rain_rate * min(1.0, max(0.0, (now - 2.0) / 2.0))

    def up(self, now):
        return self.weather != "outage" or not 1.25 <= now < 10.0

    def path(self, endpoint, rain, now=0.):
        """Antenna-to-device path. Returned coordinates are base to device."""
        for band in PROFILES[self.generation]:
            candidates = []
            direct = margin(band, BASE, endpoint, rain,
                            (20 if band is HIGH else 12) if hits_obstacle(BASE, endpoint, now) else 0)
            if direct >= 0:
                candidates.append((1, -direct, "direct", [BASE, endpoint]))
            if self.allow_reflector and band is HIGH:
                for reflector in REFLECTORS:
                    if hits_obstacle(BASE, reflector, now) or hits_obstacle(reflector, endpoint, now):
                        continue
                    length = math.dist(BASE, reflector) + math.dist(reflector, endpoint)
                    reflect = margin(band, BASE, endpoint, rain, extra_loss=.45, distance=length)
                    if reflect >= 0:
                        candidates.append((1, -reflect, "reflector", [BASE, reflector, endpoint]))
            if self.allow_relay:
                # Relays have a wired backhaul. The final radio hop shares the cell budget.
                for relay in RELAYS:
                    if hits_obstacle(relay, endpoint, now):
                        continue
                    strength = margin(band, relay, endpoint, rain)
                    if strength >= 0:
                        candidates.append((1, -strength, "relay", [relay, endpoint]))
            if candidates:
                hops, loss, name, points = min(candidates)
                return band, hops, dict(path=name, points=points, margin_db=-loss, ghz=band.ghz)
        return None

    def enqueue(self, messages):
        for message in messages:
            kind = message["kind"]
            self.sent[kind] += 1
            if message["sender"] == "camera":
                heapq.heappush(self.inflight, (message["created"], next(self.sequence), message, None))
            else:
                self.queues[int(kind == "map")].append(message)
        self.peak_queue = max(self.peak_queue, sum(map(len, self.queues)))

    def measure_positions(self, now, endpoints):
        if not self.positioning or not self.up(now) or round(now / DT) % 10:
            return {}
        fixes = {}
        rain = self.rain(now)
        for name, point in sorted(endpoints.items()):
            if not name.startswith("rover_") or hits_obstacle(BASE, point, now):
                continue
            for band in PROFILES[self.generation]:
                if margin(band, BASE, point, rain) < 0:
                    continue
                distance = math.dist(BASE, point)
                angle = math.atan2(point[1] - BASE[1], point[0] - BASE[0])
                measured_range = distance + self.random.gauss(0, band.range_sigma_m)
                measured_angle = angle + self.random.gauss(0, band.angle_sigma_rad)
                fixes[name] = {
                    "xy": [BASE[0] + measured_range * math.cos(measured_angle),
                           BASE[1] + measured_range * math.sin(measured_angle)],
                    "sigma": max(band.range_sigma_m, distance * band.angle_sigma_rad),
                    "ghz": band.ghz,
                }
                break
        return fixes

    def step(self, now, endpoints):
        rain = self.rain(now)
        # A shared half-duplex bottleneck. Each hop pays its serialization time.
        cursor = max(now, self.available_at)
        paths = {}
        while cursor < now + DT - 1e-9 and any(self.queues):
            queue = self.queues[0] or self.queues[1]
            message = queue.popleft()
            kind = message["kind"]
            device = message["sender"] if message["recipient"] == "dispatcher" else message["recipient"]
            if device not in paths:
                paths[device] = self.path(endpoints[device], rain, now) if device in endpoints and self.up(now) else None
            link = paths[device]
            if cursor > message["due"] or link is None:
                self.dropped[kind] += 1
                continue
            band, hops, description = link
            self.bands[str(band.ghz)] += 1
            self.routes[description["path"]] += 1
            if self.last_band.get(device) == HIGH.ghz and band is LOW:
                self.low_devices.add(device)
                if self.first_switch is None:
                    self.first_switch = now
            self.last_band[device] = band.ghz
            self.recent_paths[device] = (now, description["points"])
            if device == "car":
                self.current_link = {**description, "at": now}
            cursor += message["size"] * 8 / band.rate * hops
            # 1 ms per hop is a modelled processing allowance, separate from airtime.
            arrival = cursor + hops * .001
            heapq.heappush(self.inflight, (arrival, next(self.sequence), message, description))
        self.available_at = cursor

        local, edge = [], []
        while self.inflight and self.inflight[0][0] <= now + 1e-9:
            _, _, message, path = heapq.heappop(self.inflight)
            kind = message["kind"]
            if now > message["due"] + 1e-9 or (path is not None and not self.up(now)):
                self.dropped[kind] += 1
                continue
            self.delivered[kind] += 1
            if kind == "map":
                self.map_bytes += message["size"]
            origin = message["payload"].get("observed", message["created"]) if kind == "warning" else message["created"]
            self.latencies[kind].append(round(now - origin, 6))
            if kind == "warning":
                self.last_warning_link = path
                if self.first_warning is None:
                    self.first_warning = now
            (edge if message["recipient"] == "dispatcher" else local).append(message)
        if not self.up(now):
            self.current_link = None
        return local, edge, self.measure_positions(now, endpoints)

    def state(self, now):
        return {
            "paths": {k: p for k, (t, p) in self.recent_paths.items() if now - t < .25 and self.up(now)},
            "map_mbps": self.map_bytes * 8 / max(now, DT) / 1e6,
            "generation": self.generation, "weather": self.weather, "rain": self.rain(now),
            "up": self.up(now), "link": self.current_link, "warning_link": self.last_warning_link,
            "sent": dict(self.sent), "delivered": dict(self.delivered), "dropped": dict(self.dropped),
            "directions": dict(self.routes), "bands": dict(self.bands),
            "switched_devices": len(self.low_devices), "first_switch_s": self.first_switch,
            "first_warning_s": self.first_warning, "peak_queue": self.peak_queue,
            "warning_p95_ms": self.percentile("warning", 95),
        }

    def percentile(self, kind, percent):
        values = sorted(self.latencies[kind])
        return None if not values else round(values[math.ceil(len(values) * percent / 100) - 1] * 1000)

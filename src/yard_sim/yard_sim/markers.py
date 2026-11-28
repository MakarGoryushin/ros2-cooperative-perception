"""Top-down RViz view of the same state used in the replay."""
import math

from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from .scene import BASE, BLOCKER, CAMERA, CLOSURE_TIME, EDGES, REFLECTOR, RELAY, VAN, WAYPOINTS


def draw(world, state):
    scene = MarkerArray()

    def add(kind, xy, scale, color, *, z=0., label="", points=()):
        marker = Marker()
        marker.header.frame_id = "map"
        marker.ns = "yard"
        marker.id = len(scene.markers)
        marker.type, marker.action = kind, Marker.ADD
        marker.pose.position.x, marker.pose.position.y = map(float, xy)
        marker.pose.position.z = z
        marker.pose.orientation.w = 1.0
        marker.scale.x, marker.scale.y, marker.scale.z = map(float, scale)
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        marker.text = label
        marker.points = [Point(x=float(x), y=float(y), z=z) for x, y in points]
        scene.markers.append(marker)
        return marker

    def box(xy, size, color, z=0.05):
        return add(Marker.CUBE, xy, size, color, z=z)

    def text(xy, label, size=.44, color=(.93, .96, 1., 1.)):
        return add(Marker.TEXT_VIEW_FACING, xy, (0., 0., size), color, z=1.6, label=label)

    def line(points, color, width=.10, z=.17):
        return add(Marker.LINE_STRIP, (0., 0.), (width, 0., 0.), color, z=z, points=points)

    slate = (.19, .25, .32, 1.)
    cyan = (.17, .84, .91, 1.)
    lime = (.51, .89, .59, 1.)
    amber = (1., .70, .29, 1.)
    red = (1., .33, .30, 1.)
    pale = (.73, .81, .90, 1.)

    box((2.4, -4.7), (31.0, 15.2, .04), (.095, .125, .17, 1.), z=-.04)
    box((0., -5.2), (2.8, 16.0, .04), slate)
    box((.0, 0.), (26., 1.0, .045), (.30, .36, .41, 1.), z=.06)
    for y in (-12., -10., -8., -6., -4., -2., 2.):
        box((0., y), (.07, .72, .04), (.51, .57, .62, 1.), z=.08)

    x0, x1, y0, y1 = VAN
    box(((x0+x1)/2, (y0+y1)/2), (x1-x0, y1-y0, .75), (.42, .49, .58, 1.), z=.41)
    text(((x0+x1)/2, (y0+y1)/2), "Parked van", .40)
    for name, point in WAYPOINTS.items():
        box(point, (.34, .34, .12), pale)
    for edge in EDGES:
        blocked = tuple(edge) in {tuple(pair) for pair in state.get("blocked", [])}
        line([WAYPOINTS[name] for name in edge], red if blocked else (.33, .43, .52, 1.), .18)

    for xy, name, color in ((CAMERA, "Camera", cyan), (BASE, "Base + dispatcher", cyan),
                            (REFLECTOR, "Reflector", amber), (RELAY, "Relay", amber)):
        box(xy, (.45, .5, .70), color, z=.4)
        if xy == REFLECTOR:
            text((xy[0]+2.25, xy[1]+.67), name, .38)
        else:
            text((xy[0], xy[1]+.50), name, .41)
    line([CAMERA, BASE], (.44, .72, .77, 1.), .07, z=.35)

    link = state.get("link")
    if link and world.now - link["at"] < .45:
        line(link["points"], cyan if link["ghz"] > 100 else amber, .19, z=.4)
    if world.now >= CLOSURE_TIME:
        box(BLOCKER, (.75, .82, .58), red, z=.33)
        text((BLOCKER[0], BLOCKER[1]-.72), "Road closed", .42, red)

    box((0., world.car_y-1.95), (1.78, 3.9, .54), red if "brake" in world.car_reason else cyan, z=.34)
    box((0., world.car_y-.65), (1.50, 1.0, .59), (.14, .34, .45, 1.), z=.48)
    if -14 < world.cyclist[0] < 17:
        add(Marker.SPHERE, world.cyclist, (.48, .48, .48), amber, z=.31)
        if world.camera_sees():
            line([CAMERA, world.cyclist], (.71, .81, .87, .65), .055, z=.25)

    for robot in world.robots:
        # Maintain stable marker IDs. Scheduled or completed robots use transparent markers.
        visible = robot.started and not robot.done
        moving_color = amber if robot.waiting else lime
        box(robot.xy, (.43, .43, .36), moving_color if visible else (0., 0., 0., 0.), z=.22)
    selected = next((robot for robot in world.robots if robot.started and not robot.done), None)
    if selected and selected.plan:
        points = [selected.xy]
        if selected.return_to_anchor:
            points.extend(selected.return_to_anchor)
        points.extend(WAYPOINTS[name] for name in selected.plan[1:])
        if len(points) > 1:
            line(points, lime, .12, z=.22)
        cx, cy = selected.estimate
        radius = 2.0 * selected.sigma
        circle = [(cx + radius*math.cos(i*math.tau/40), cy + radius*math.sin(i*math.tau/40))
                  for i in range(41)]
        line(circle, cyan, .065, z=.30)

    weather = {"dry": "DRY", "rain": "RAIN", "outage": "OUTAGE DRILL"}
    label = f'{state.get("generation", "6g").upper()}  |  {weather.get(state.get("weather"), "")}  |  {world.now:04.1f} s'
    text((2.4, 7.0), label, .70)
    text((2.4, -12.3), f'Deliveries {state["tasks_done"]}/{state["robots"]}    '
                      f'Rerouted {state["rerouted"]}    '
                      f'Band changes {state.get("switched_devices", 0)}', .51)
    sent, received = state.get("sent", {}), state.get("delivered", {})
    radio = "LINK DOWN" if not state.get("up", True) else f'Rain {state.get("rain", 0):.0f} mm/h'
    text((2.4, -13.3), f'{radio}    Alerts {received.get("warning", 0)}/{sent.get("warning", 0)}'
                      f'    Maps {received.get("map", 0)}/{sent.get("map", 0)}', .48, pale)
    reasons = {"Cruise": "Cruising", "Exited courtyard": "Vehicle clear",
               "Cautious approach / limited view": "Limited view / cautious approach",
               "Onboard brake / camera warning": "Braking / camera warning",
               "Onboard brake / own sensor": "Braking / onboard sensor",
               "Onboard brake / crossing occupied": "Braking / crossing occupied"}
    reason = reasons.get(world.car_reason, "")
    if link and world.now - link["at"] < .45:
        reason += f'    |    Car link: {link["path"]}, {link["ghz"]:g} GHz'
    text((2.4, -14.3), reason, .48, amber)

    # Optional markers change IDs as links appear; clear the old snapshot first.
    clear = Marker()
    clear.action = Marker.DELETEALL
    scene.markers.insert(0, clear)
    return scene

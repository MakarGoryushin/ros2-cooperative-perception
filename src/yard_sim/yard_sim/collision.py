"""Footprint checks for linear motion during one simulation step."""

from .scene import hits_rectangle, segment_distance


def boxes_overlap(start, end, size, other_start, other_end, other_size, clearance=0.0):
    """Test two axis-aligned boxes, including overlaps between samples."""
    x = (size[0] + other_size[0]) / 2 + clearance - 1e-9
    y = (size[1] + other_size[1]) / 2 + clearance - 1e-9
    a = (start[0] - other_start[0], start[1] - other_start[1])
    b = (end[0] - other_end[0], end[1] - other_end[1])
    if min(a[0], b[0]) > x or max(a[0], b[0]) < -x or min(a[1], b[1]) > y or max(a[1], b[1]) < -y:
        return False
    return hits_rectangle(a, b, (-x, x, -y, y))


def circles_overlap(start, end, radius, other_start, other_end, other_radius):
    a = (start[0] - other_start[0], start[1] - other_start[1])
    b = (end[0] - other_end[0], end[1] - other_end[1])
    return segment_distance((0., 0.), a, b) < radius + other_radius - 1e-9


def box_circle_overlap(start, end, size, circle_start, circle_end, radius):
    a = (circle_start[0] - start[0], circle_start[1] - start[1])
    b = (circle_end[0] - end[0], circle_end[1] - end[1])
    x, y = size[0] / 2, size[1] / 2
    radius -= 1e-9
    # A box expanded by a disk has two rectangular strips and four rounded corners.
    if hits_rectangle(a, b, (-x - radius, x + radius, -y, y)):
        return True
    if hits_rectangle(a, b, (-x, x, -y - radius, y + radius)):
        return True
    return any(segment_distance((cx, cy), a, b) < radius for cx in (-x, x) for cy in (-y, y))

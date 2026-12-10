"""Connected native waypoint routes; no straight-line off-road extrapolation."""

import math
from research_selection.engine.geometry import Route, wrap


def extend(wp, distance, backward=False):
    result = [wp]
    for _ in range(int(distance / 1.0)):
        choices = wp.previous(1.0) if backward else wp.next(1.0)
        if not choices:
            break
        heading = wp.transform.rotation.yaw
        wp = min(choices, key=lambda p: abs(wrap(math.radians(p.transform.rotation.yaw - heading))))
        result.append(wp)
    return result


def through(wp, before=100, after=240):
    points = list(reversed(extend(wp, before, True)))[:-1] + extend(wp, after)
    route = Route(
        [[p.transform.location.x, p.transform.location.y, p.transform.location.z] for p in points]
    )
    return route, [
        dict(
            road=p.road_id,
            lane=p.lane_id,
            s=p.s,
            junction=p.is_junction,
            marking_left=str(p.left_lane_marking.type),
            marking_right=str(p.right_lane_marking.type),
        )
        for p in points
    ]

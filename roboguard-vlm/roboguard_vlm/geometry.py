import math

def wrap(a: float) -> float:
    while a > math.pi: a -= 2 * math.pi
    while a < -math.pi: a += 2 * math.pi
    return a

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def bearing_to(rx, ry, rth, tx, ty) -> float:
    """Signed bearing of target relative to robot heading, radians. Positive = to the LEFT."""
    return wrap(math.atan2(ty - ry, tx - rx) - rth)

def ray_circle(ox, oy, dx, dy, cx, cy, r):
    """Distance along unit ray (dx,dy) to circle, or None."""
    fx, fy = ox - cx, oy - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - r * r
    disc = b * b - c
    if disc < 0: return None
    t = -b - math.sqrt(disc)
    if t < 0:
        t = -b + math.sqrt(disc)
    return t if t >= 0 else None

def ray_bounds(ox, oy, dx, dy, W, H):
    ts = []
    if dx > 1e-9: ts.append((W - ox) / dx)
    if dx < -1e-9: ts.append((0 - ox) / dx)
    if dy > 1e-9: ts.append((H - oy) / dy)
    if dy < -1e-9: ts.append((0 - oy) / dy)
    return min(ts) if ts else 1e9

"""Grid A* over the static map (walls + crates). People are handled reactively by the lidar controller."""
import heapq, math

def _free(x, y, W, H, obstacles, margin):
    if x < margin or y < margin or x > W - margin or y > H - margin: return False
    return all(math.hypot(x - ox, y - oy) > r + margin for ox, oy, r in obstacles)

def _los(a, b, W, H, obstacles, margin):
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.25))
    return all(_free(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, W, H, obstacles, margin) for i in range(n + 1))

def plan(W, H, obstacles, start, goal, res=0.5, margin=0.95):
    nx, ny = int(W / res), int(H / res)
    cell = lambda p: (min(nx - 1, max(0, int(p[0] / res))), min(ny - 1, max(0, int(p[1] / res))))
    ctr = lambda c: ((c[0] + .5) * res, (c[1] + .5) * res)
    ok = lambda c: _free(*ctr(c), W, H, obstacles, margin)
    def nearest_free(c):
        if ok(c): return c
        for rad in range(1, 12):
            for dx in range(-rad, rad + 1):
                for dy in range(-rad, rad + 1):
                    cc = (c[0] + dx, c[1] + dy)
                    if 0 <= cc[0] < nx and 0 <= cc[1] < ny and ok(cc): return cc
        return None
    s, g = nearest_free(cell(start)), nearest_free(cell(goal))
    if s is None or g is None: return [goal]
    openq, came, cost = [(0, s)], {}, {s: 0.0}
    while openq:
        _, c = heapq.heappop(openq)
        if c == g: break
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not ok(n): continue
            nc = cost[c] + math.hypot(dx, dy)
            if nc < cost.get(n, 1e18):
                cost[n] = nc; came[n] = c
                heapq.heappush(openq, (nc + math.hypot(n[0] - g[0], n[1] - g[1]), n))
    if g not in came and g != s: return [goal]
    path = [g]
    while path[-1] != s: path.append(came[path[-1]])
    pts = [ctr(c) for c in reversed(path)]
    out, i = [pts[0]], 0                                   # string-pull: keep only needed corners
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not _los(pts[i], pts[j], W, H, obstacles, margin - 0.1): j -= 1
        out.append(pts[j]); i = j
    out[-1] = goal if _los(out[-2] if len(out) > 1 else out[-1], goal, W, H, obstacles, 0.6) else out[-1]
    return out[1:] if len(out) > 1 else out

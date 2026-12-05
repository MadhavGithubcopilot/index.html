"""Lightweight headless SIMULATED school (pure Python + Pillow). Renders a real camera image for the VLM.
No physics engine: kinematic robot, circle collisions. Used for tests and for running without PyBullet."""
import math, random
from dataclasses import dataclass
from PIL import Image, ImageDraw
from .geometry import wrap, bearing_to, ray_circle, ray_bounds, clamp

ROLE_COL = {"student": (53, 87, 122), "teacher": (77, 107, 72), "visitor": (138, 90, 58)}

@dataclass
class Person:
    id: int; name: str; role: str; x: float; y: float
    hand_raised: bool = False
    leaving: bool = False
    goal: tuple = None
    speed: float = 0.8
    wait: float = 0.0

class FakeSim:
    W, H = 30.0, 20.0
    ZONE = (18.0, 4.0, 24.0, 10.0)           # restricted zone x1,y1,x2,y2
    ROBOT_R = 0.45
    FOV = math.radians(90)
    IMG_W, IMG_H = 320, 240

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.t = 0.0
        self.x, self.y, self.th = 3.0, 3.0, 0.0
        self.head = 0.0                      # camera head pan relative to body (rad)
        self.battery = 100.0
        self.collisions = 0
        self.obstacles = [(10.0, 3.0, 0.5), (15.0, 10.0, 0.6), (22.0, 15.0, 0.5)]
        self.people = [
            Person(0, "Aarav", "student", 8, 6, speed=0.7),
            Person(1, "Meera", "student", 12, 14, speed=0.6),
            Person(2, "Mr. Sharma", "teacher", 5, 10, speed=0.4),
            Person(3, "Mr. Rao", "visitor", 26, 16, speed=0.55),
        ]
        self.spoken = []
        for p in self.people: p.goal = self._rand_goal(p)

    # ---------- world ----------
    def in_zone(self, x, y):
        x1, y1, x2, y2 = self.ZONE
        return x1 < x < x2 and y1 < y < y2

    def _rand_goal(self, p):
        for _ in range(50):
            g = (self.rng.uniform(1, self.W - 1), self.rng.uniform(1, self.H - 1))
            if not self.in_zone(*g) and all(math.hypot(g[0]-o[0], g[1]-o[1]) > o[2]+.7 for o in self.obstacles):
                return g
        return (3.0, 3.0)

    def _blocked(self, x, y, r, ignore_person=None):
        if x < r or y < r or x > self.W - r or y > self.H - r: return True
        for ox, oy, orr in self.obstacles:
            if math.hypot(x - ox, y - oy) < r + orr: return True
        return False

    # ---------- stepping ----------
    def step(self, dt, v, w):
        self.t += dt
        self.th = wrap(self.th + w * dt)
        nx, ny = self.x + math.cos(self.th) * v * dt, self.y + math.sin(self.th) * v * dt
        def free(x, y):
            return not self._blocked(x, y, self.ROBOT_R) and not any(math.hypot(x - p.x, y - p.y) < self.ROBOT_R + 0.35 for p in self.people)
        if free(nx, ny): self.x, self.y = nx, ny
        elif free(nx, self.y): self.x = nx                 # slide along obstacles
        elif free(self.x, ny): self.y = ny
        elif abs(v) > 0.05: self.collisions += 1
        self.battery = max(0.0, self.battery - dt * (0.01 + 0.02 * abs(v)))
        for p in self.people: self._move_person(p, dt)

    def _move_person(self, p, dt):
        if p.hand_raised: return
        dr = math.hypot(p.x - self.x, p.y - self.y)
        if dr < 1.3 and not p.leaving:               # politely steps away from the robot
            nx, ny = p.x + (p.x - self.x) / max(dr, 1e-6) * 0.7 * dt, p.y + (p.y - self.y) / max(dr, 1e-6) * 0.7 * dt
            if not self._blocked(nx, ny, 0.3): p.x, p.y = nx, ny
            return
        if p.wait > 0:
            p.wait -= dt; return
        gx, gy = p.goal
        d = math.hypot(gx - p.x, gy - p.y)
        if d < 0.3:
            if p.leaving: p.leaving = False
            p.goal = self._rand_goal(p); p.wait = self.rng.uniform(1, 4); return
        nx, ny = p.x + (gx - p.x) / d * p.speed * dt, p.y + (gy - p.y) / d * p.speed * dt
        if not self._blocked(nx, ny, 0.3) and (p.leaving or self.in_zone(p.x, p.y) or not self.in_zone(nx, ny)):
            p.x, p.y = nx, ny
        else:
            p.goal = self._rand_goal(p)

    # ---------- events (operator buttons) ----------
    def trigger_help(self, pid):
        self.people[pid].hand_raised = True

    def resolve_help(self, pid):
        self.people[pid].hand_raised = False

    def trigger_zone(self, pid):
        p = self.people[pid]
        x1, y1, x2, y2 = self.ZONE
        p.x, p.y = (x1 + x2) / 2, (y1 + y2) / 2
        p.goal = (p.x + .5, p.y); p.wait = 999.0

    def person_request_leave(self, pid):
        """Robot asked a person to leave the zone. Simulated compliance if the robot is close enough."""
        p = self.people[pid]
        if math.hypot(p.x - self.x, p.y - self.y) > 5.0: return False
        x1, y1, x2, y2 = self.ZONE
        p.goal = (x1 - 2.5, (y1 + y2) / 2); p.leaving = True; p.wait = 0.0
        return True

    # ---------- sensors ----------
    def lidar(self):
        def cast(offset_deg):
            a = self.th + math.radians(offset_deg)
            dx, dy = math.cos(a), math.sin(a)
            best = min(ray_bounds(self.x, self.y, dx, dy, self.W, self.H), 12.0)
            for ox, oy, r in self.obstacles:
                t = ray_circle(self.x, self.y, dx, dy, ox, oy, r)
                if t is not None: best = min(best, t)
            for p in self.people:
                t = ray_circle(self.x, self.y, dx, dy, p.x, p.y, 0.35)
                if t is not None: best = min(best, t)
            return best - self.ROBOT_R
        def sector(lo, hi):
            return min(cast(a) for a in range(lo, hi + 1, 5))
        return {"front": sector(-30, 30), "fl": sector(31, 60), "fr": sector(-60, -31),
                "left": sector(61, 100), "right": sector(-100, -61)}

    def detections(self):
        """SIMULATED perception module output (stands in for a real detector). Visible people only."""
        out = []
        for p in self.people:
            d = math.hypot(p.x - self.x, p.y - self.y)
            b = bearing_to(self.x, self.y, self.th, p.x, p.y)
            bc = bearing_to(self.x, self.y, self.th + self.head, p.x, p.y)
            if d > 12 or abs(bc) > self.FOV / 2: continue
            dx, dy = (p.x - self.x) / max(d, 1e-6), (p.y - self.y) / max(d, 1e-6)
            blocked = any((t := ray_circle(self.x, self.y, dx, dy, ox, oy, r)) is not None and t < d - 0.3
                          for ox, oy, r in self.obstacles)
            if blocked: continue
            out.append({"track_id": p.id, "name": p.name, "role": p.role,
                        "bearing_deg": round(math.degrees(b), 1), "distance_m": round(d, 1),
                        "hand_raised": p.hand_raised, "in_restricted_zone": self.in_zone(p.x, p.y)})
        return out

    def camera(self) -> Image.Image:
        W, H, f = self.IMG_W, self.IMG_H, self.IMG_W / 2 / math.tan(self.FOV / 2)
        img = Image.new("RGB", (W, H), (205, 220, 235))
        g = ImageDraw.Draw(img, "RGBA")
        g.rectangle([0, H // 2, W, H], fill=(150, 145, 135))
        for k in range(1, 8):
            yy = H // 2 + int(f * 1.0 / (k * 1.6)); g.line([0, yy, W, yy], fill=(130, 125, 115, 120))
        cth = self.th + self.head
        def proj(px, py):
            dx, dy = px - self.x, py - self.y
            fwd = dx * math.cos(cth) + dy * math.sin(cth)
            left = -dx * math.sin(cth) + dy * math.cos(cth)
            return fwd, left
        x1, y1, x2, y2 = self.ZONE
        pts = [proj(*c) for c in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
        if all(p[0] > 0.4 for p in pts):
            g.polygon([(W / 2 - l / d * f, H / 2 + 1.0 / d * f) for d, l in pts], fill=(242, 106, 27, 110), outline=(242, 106, 27, 255))
        items = [(proj(ox, oy)[0], "crate", (ox, oy, r)) for ox, oy, r in self.obstacles] + \
                [(proj(p.x, p.y)[0], "person", p) for p in self.people]
        for d, kind, o in sorted(items, key=lambda i: -i[0]):
            if d < 0.4: continue
            if kind == "crate":
                _, l = proj(o[0], o[1]); cx = W / 2 - l / d * f; s = f * 0.9 / d; fy = H / 2 + f / d
                if -s < cx < W + s: g.rectangle([cx - s / 2, fy - s, cx + s / 2, fy], fill=(138, 107, 71), outline=(242, 106, 27))
            else:
                _, l = proj(o.x, o.y); cx = W / 2 - l / d * f; fy = H / 2 + f / d
                ph, pw = f * 1.7 / d, f * 0.5 / d
                if cx < -pw or cx > W + pw: continue
                col = ROLE_COL[o.role]
                g.rectangle([cx - pw / 2, fy - ph * .55, cx + pw / 2, fy - ph * .1], fill=col)       # torso
                g.rectangle([cx - pw / 2, fy - ph * .1, cx + pw / 2, fy], fill=(45, 52, 59))          # legs
                hr = ph * 0.075; g.ellipse([cx - hr, fy - ph * .72, cx + hr, fy - ph * .72 + 2 * hr], fill=(210, 165, 125))
                if o.hand_raised:
                    g.line([cx + pw / 2, fy - ph * .5, cx + pw * .8, fy - ph * .95], fill=(210, 165, 125), width=max(2, int(pw * .22)))
        return img

    def observe(self):
        return {"t": round(self.t, 1), "pose": {"x": round(self.x, 2), "y": round(self.y, 2), "heading_deg": round(math.degrees(self.th), 1), "head_pan_deg": round(math.degrees(self.head), 1)},
                "battery_pct": round(self.battery), "lidar_m": {k: round(v, 2) for k, v in self.lidar().items()},
                "detections": self.detections(), "image": self.camera()}

    # ---------- debug map ----------
    def render_map(self, scale=20) -> Image.Image:
        img = Image.new("RGB", (int(self.W * scale), int(self.H * scale)), (232, 228, 218))
        g = ImageDraw.Draw(img, "RGBA")
        x1, y1, x2, y2 = self.ZONE
        g.rectangle([x1*scale, y1*scale, x2*scale, y2*scale], fill=(242, 106, 27, 90), outline=(242, 106, 27))
        for ox, oy, r in self.obstacles: g.ellipse([(ox-r)*scale, (oy-r)*scale, (ox+r)*scale, (oy+r)*scale], fill=(138, 107, 71))
        for p in self.people:
            c = (200, 40, 40) if p.hand_raised else ROLE_COL[p.role]
            g.ellipse([(p.x-.3)*scale, (p.y-.3)*scale, (p.x+.3)*scale, (p.y+.3)*scale], fill=c)
        rx, ry = self.x * scale, self.y * scale
        g.ellipse([rx-9, ry-9, rx+9, ry+9], fill=(47, 52, 58), outline=(242, 106, 27), width=2)
        g.line([rx, ry, rx + math.cos(self.th) * 18, ry + math.sin(self.th) * 18], fill=(242, 106, 27), width=3)
        return img

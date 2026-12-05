"""Agent loop: perceive -> VLM decides (tool calls) -> safety guard -> tool executor -> low-level controller.
The VLM never touches the wheels. The controller always stops for obstacles."""
import json, math, os, time
from .geometry import wrap, clamp, bearing_to
from .planner import plan

PATROL = [(3, 3), (3, 17), (14, 17), (27, 17), (27, 12.5), (13, 7), (14, 1.5), (3, 1.5)]

class Guard:
    MAX_ACTIONS = 4
    def check(self, act):
        t, a = act.get("tool"), dict(act.get("args") or {})
        if t == "speak": a["text"] = str(a.get("text", ""))[:160]
        elif t == "hold_position": a["seconds"] = clamp(float(a.get("seconds", 3)), 0, 15)
        elif t == "approach":
            a["distance_m"] = clamp(float(a.get("distance_m", 0)), 0, 15); a["bearing_deg"] = clamp(float(a.get("bearing_deg", 0)), -180, 180)
        elif t == "raise_alert":
            a["level"] = a.get("level") if a.get("level") in ("info", "warning", "danger") else "info"
            a["title"] = str(a.get("title", "Alert"))[:40]; a["detail"] = str(a.get("detail", ""))[:80]
        elif t == "log_note": a["text"] = str(a.get("text", ""))[:120]
        elif t not in ("ask_to_leave_zone", "resume_patrol"): return None
        return {"tool": t, "args": a}

class Agent:
    def __init__(self, sim, vlm, patrol=PATROL, think_every=3.0, dt=0.1, log_path=None, out_dir=None):
        self.sim, self.vlm, self.patrol = sim, vlm, patrol
        self.think_every, self.dt = think_every, dt
        self.guard = Guard()
        self.pi = 0; self.task = None; self.hold = 0.0; self.task_age = 0.0
        self.memory, self.alerts, self.speech, self.events = [], [], [], []
        self.log_path, self.out_dir = log_path, out_dir
        self._last_think = -1e9; self._since_save = 1e9
        self.vlm_calls = 0; self.vlm_failures = 0
        self._pbest, self._pbest_i, self._pbest_t = 1e9, -1, 0.0
        self._path, self._pg, self._pt = [], None, -1e9
        if out_dir: os.makedirs(out_dir, exist_ok=True)

    # ---- tools ----
    def _exec(self, act):
        t, a, s = act["tool"], act["args"], self.sim
        if t == "approach":
            b = s.th + math.radians(a["bearing_deg"]); d = a["distance_m"]
            self.task = {"pt": (s.x + math.cos(b) * d, s.y + math.sin(b) * d), "id": a.get("track_id"), "stop": 1.6, "reached": False, "seen": s.t}
            self.task_age = 0.0; return "approaching"
        if t == "ask_to_leave_zone":
            ok = s.person_request_leave(a["track_id"]); self.speech.append((s.t, "Please leave the marked area.")); return "asked" if ok else "too far"
        if t == "speak": self.speech.append((s.t, a["text"])); return "spoken"
        if t == "raise_alert":
            if any(x[2:] == (a["title"], a["detail"]) and s.t - x[0] < 20 for x in self.alerts): return "duplicate alert suppressed"
            self.alerts.append((s.t, a["level"], a["title"], a["detail"])); return "alert"
        if t == "hold_position": self.hold = a["seconds"]; return "holding"
        if t == "resume_patrol": self.task = None; self.hold = 0.0; return "resumed"
        if t == "log_note": self.memory.append(a["text"]); return "noted"

    def _think(self, obs):
        self.vlm_calls += 1
        try:
            dec = self.vlm.decide(obs, self.memory)
        except Exception as e:                      # VLM down: keep patrolling safely
            self.vlm_failures += 1; self._log({"t": obs["t"], "error": str(e)[:200]}); return
        done = []
        for act in dec.actions[: Guard.MAX_ACTIONS]:
            safe = self.guard.check(act)
            done.append(f"{act.get('tool')}: " + (self._exec(safe) if safe else "REFUSED by guard"))
        self._log({"t": obs["t"], "source": dec.source, "thought": dec.thought, "actions": done})

    def _log(self, rec):
        self.events.append(rec)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")

    # ---- low-level controller (not AI) ----
    def _drive_to(self, pt, stop):
        s = self.sim; lid = s.lidar()
        d = math.hypot(pt[0] - s.x, pt[1] - s.y)
        if d <= stop: return 0.0, 0.0, True
        err = bearing_to(s.x, s.y, s.th, *pt)
        w = clamp(2.0 * err, -1.5, 1.5)
        v = 1.4 * max(0.0, math.cos(err)) * min(1.0, (d - stop) / 1.5 + 0.2)
        clear = min(lid["front"], lid["fl"], lid["fr"])
        v = min(v, max(0.0, 1.2 * (clear - 0.15)))                    # speed limited by clearance ahead
        if clear < 0.5:                                                # something close ahead: turn to the freer side
            w = 0.9 if lid["fl"] + lid["left"] >= lid["fr"] + lid["right"] else -0.9
        elif min(lid["left"], lid["right"]) < 0.3:                     # hugging something at the side: ease away
            v = min(v, 0.25); w = -0.9 if lid["right"] < lid["left"] else 0.9
        return v, w, False

    def _follow(self, goal, stop):
        """Plan around static obstacles (A*), then drive waypoint by waypoint."""
        s = self.sim
        if self._pg is None or math.hypot(goal[0] - self._pg[0], goal[1] - self._pg[1]) > 0.8 or s.t - self._pt > 3:
            self._path = plan(s.W, s.H, s.obstacles, (s.x, s.y), goal); self._pg = goal; self._pt = s.t
        while len(self._path) > 1 and math.hypot(self._path[0][0] - s.x, self._path[0][1] - s.y) < 0.8: self._path.pop(0)
        if len(self._path) > 1:
            v, w, _ = self._drive_to(self._path[0], 0.3); return v, w, False
        return self._drive_to(goal, stop)

    def step(self):
        s = self.sim; obs = s.observe()
        if self.out_dir and s.t - self._since_save >= 5.0 or (self.out_dir and self._since_save > 1e8):
            n = int(s.t); obs["image"].save(os.path.join(self.out_dir, f"cam_{n:04d}.png")); s.render_map().save(os.path.join(self.out_dir, f"map_{n:04d}.png")); self._since_save = s.t
        s.head = 0.0 if self.task else 1.2 * math.sin(0.6 * s.t)      # head pans left/right while patrolling
        if s.t - self._last_think >= self.think_every:
            self._last_think = s.t; self._think(obs)
        self.task_age += self.dt
        v = w = 0.0
        if self.hold > 0: self.hold -= self.dt
        elif self.task:
            tk = self.task
            if tk["id"] is not None:                # keep tracking the person while they are visible
                for d in obs["detections"]:
                    if d["track_id"] == tk["id"]:
                        b = s.th + math.radians(d["bearing_deg"]); tk["pt"] = (s.x + math.cos(b) * d["distance_m"], s.y + math.sin(b) * d["distance_m"]); tk["seen"] = s.t
            v, w, done = self._follow(tk["pt"], tk["stop"])
            if done and not tk["reached"]: tk["reached"] = True; tk["t_reach"] = s.t
            if tk["reached"] and s.t - tk["t_reach"] > 6.0: self.task = None      # assist finished, resume patrol
            dist = math.hypot(tk["pt"][0] - s.x, tk["pt"][1] - s.y)
            if dist < tk.get("best", 1e9) - 0.3: tk["best"] = dist; tk["t_best"] = s.t
            elif s.t - tk.get("t_best", s.t) > 12 and not tk["reached"]:
                self._log({"t": s.t, "watchdog": "no progress to target, task dropped"}); self.task = None
            if self.task_age > 60: self.task = None
        else:
            tgt = self.patrol[self.pi]
            v, w, done = self._follow(tgt, 0.6)
            dist = math.hypot(tgt[0] - s.x, tgt[1] - s.y)
            if self._pbest_i != self.pi or dist < self._pbest - 0.3: self._pbest_i, self._pbest, self._pbest_t = self.pi, dist, s.t
            if done or s.t - self._pbest_t > 15:                       # reached, or stuck for 15 s: next waypoint
                if not done: self._log({"t": s.t, "watchdog": f"patrol waypoint {self.pi} unreachable, skipped"})
                self.pi = (self.pi + 1) % len(self.patrol); self._pbest = 1e9
        s.step(self.dt, v, w)

    def run(self, seconds):
        for _ in range(int(seconds / self.dt)): self.step()

import math, unittest, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from roboguard_vlm.sim_fake import FakeSim
from roboguard_vlm.agent import Agent, Guard
from roboguard_vlm.vlm import MockVLM, ClaudeVLM, Decision, TOOLS

def run(scn, seed, secs=150):
    sim = FakeSim(seed); ag = Agent(sim, MockVLM()); fired = False; mind = 99; near_ppl = 99
    for _ in range(int(secs / ag.dt)):
        if not fired and sim.t > 10 and scn != "patrol":
            (sim.trigger_help(0) if scn == "help" else sim.trigger_zone(3)); fired = True
        ag.step()
        for p in sim.people: near_ppl = min(near_ppl, math.hypot(p.x - sim.x, p.y - sim.y))
    return sim, ag, near_ppl

class T(unittest.TestCase):
    def test_camera_image(self):
        sim = FakeSim(); o = sim.observe(); self.assertEqual(o["image"].size, (320, 240))
    def test_patrol_no_collisions(self):
        for seed in range(5):
            sim, ag, near = run("patrol", seed, 240)
            self.assertEqual(sim.collisions, 0, seed); self.assertGreater(ag.pi + 0, -1)
            self.assertGreater(math.hypot(sim.x - 3, sim.y - 3) + sim.t, 100)
    def test_patrol_covers_route(self):
        sim = FakeSim(1); ag = Agent(sim, MockVLM()); seen = set()
        for _ in range(int(400 / ag.dt)): ag.step(); seen.add(ag.pi)
        self.assertEqual(seen, set(range(len(ag.patrol))))
    def test_help_scenario(self):
        for seed in range(5):
            sim, ag, near = run("help", seed)
            self.assertTrue(any("how can I help" in t for _, t in ag.speech), seed)
            self.assertEqual(sim.collisions, 0, seed); self.assertGreater(near, 0.7)
    def test_zone_scenario(self):
        for seed in range(5):
            sim, ag, near = run("zone", seed, 150)
            self.assertTrue(any(a[1] == "danger" for a in ag.alerts), seed)
            self.assertFalse(sim.in_zone(sim.people[3].x, sim.people[3].y), seed)
            self.assertEqual(sim.collisions, 0, seed)
    def test_guard(self):
        g = Guard()
        self.assertIsNone(g.check({"tool": "set_wheel_speed", "args": {}}))
        self.assertEqual(g.check({"tool": "hold_position", "args": {"seconds": 999}})["args"]["seconds"], 15)
        self.assertEqual(len(g.check({"tool": "speak", "args": {"text": "x" * 500}})["args"]["text"]), 160)
    def test_vlm_failure_keeps_patrolling(self):
        class Bad:
            def decide(self, o, m): raise RuntimeError("down")
        sim = FakeSim(); ag = Agent(sim, Bad()); ag.run(60)
        self.assertGreater(ag.vlm_failures, 5); self.assertEqual(sim.collisions, 0)
        self.assertGreater(math.hypot(sim.x - 3, sim.y - 3), 1)
    def test_parse_claude_response(self):
        j = {"content": [{"type": "text", "text": "Student waving."}, {"type": "tool_use", "name": "approach", "input": {"bearing_deg": 10, "distance_m": 5}}]}
        d = ClaudeVLM.parse_response(j); self.assertEqual(d.actions[0]["tool"], "approach"); self.assertEqual(d.thought, "Student waving.")
    def test_request_shape(self):
        v = ClaudeVLM(api_key="x"); r = v.build_request(FakeSim().observe(), [])
        c = r["messages"][0]["content"]; self.assertEqual(c[0]["type"], "image"); self.assertEqual(len(r["tools"]), len(TOOLS))
        self.assertNotIn("detections", ClaudeVLM(api_key="x", include_detections=False).build_request(FakeSim().observe(), [])["messages"][0]["content"][1]["text"])
unittest.main()

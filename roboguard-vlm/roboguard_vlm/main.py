import argparse, os
from .agent import Agent
from .vlm import ClaudeVLM, MockVLM

def make_sim(kind):
    if kind == "pybullet":
        from .sim_pybullet import PyBulletSim; return PyBulletSim()
    from .sim_fake import FakeSim; return FakeSim()

def main():
    ap = argparse.ArgumentParser(description="ROBOGUARD VLM agent (SIMULATION)")
    ap.add_argument("--sim", choices=["fake", "pybullet"], default="fake")
    ap.add_argument("--vlm", choices=["mock", "claude"], default="mock")
    ap.add_argument("--scenario", choices=["patrol", "help", "zone"], default="help")
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--out", default="out")
    ap.add_argument("--vision-only", action="store_true", help="do not give the VLM the simulated detector list (image only)")
    a = ap.parse_args()
    sim = make_sim(a.sim)
    vlm = ClaudeVLM(include_detections=not a.vision_only) if a.vlm == "claude" else MockVLM()
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, "decisions.jsonl")
    if os.path.exists(log): os.remove(log)
    ag = Agent(sim, vlm, log_path=log, out_dir=a.out)
    print(f"SIMULATION | sim={a.sim} vlm={a.vlm} scenario={a.scenario}")
    fired = False
    for _ in range(int(a.seconds / ag.dt)):
        if not fired and sim.t > 10 and a.scenario != "patrol":
            (sim.trigger_help(0) if a.scenario == "help" else sim.trigger_zone(3)); fired = True
            print(f"[t={sim.t:.0f}s] scenario event: {a.scenario}")
        ag.step()
    print("collisions:", sim.collisions, "| VLM calls:", ag.vlm_calls, "| failures:", ag.vlm_failures)
    print("alerts:", ag.alerts); print("speech:", ag.speech)
    print("decisions log:", log, "| camera frames + maps in:", a.out)

if __name__ == "__main__":
    main()

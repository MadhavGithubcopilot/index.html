# ROBOGUARD VLM — agentic school-safety robot (SIMULATION, made by Madhav)

Everything runs in a SIMULATED school. No real robot, camera or sensor is used.

## What it is
A Python agent where a **vision-language model (VLM)** looks at the robot's simulated front-camera image and decides what to do by **calling tools**:
`approach`, `ask_to_leave_zone`, `speak`, `raise_alert`, `hold_position`, `resume_patrol`, `log_note`.

    camera image + status  ->  VLM (Claude)  ->  tool calls  ->  safety Guard  ->  executor
                                                                    low-level controller (A* + lidar stop; NOT AI) -> robot

* The VLM never drives the wheels. A non-AI controller plans paths, limits speed and stops for obstacles.
* A Guard validates every tool call (unknown tools refused, values clamped).
* If the VLM is unreachable the robot keeps patrolling safely.
* The head camera pans left/right while patrolling, so people are seen.

## Run (Windows, Python 3.10+)
    pip install -r requirements.txt
    python -m roboguard_vlm.main --vlm mock --scenario help     # offline: MockVLM (NOT a VLM, simple rules)
    set ANTHROPIC_API_KEY=your_key
    python -m roboguard_vlm.main --vlm claude --scenario zone   # real VLM
    python -m roboguard_vlm.main --vlm claude --vision-only     # image only, no simulated detector list

Scenarios: `patrol`, `help` (a student raises a hand), `zone` (a visitor stands in the restricted zone).
Output folder `out/`: `cam_*.png` (what the VLM sees), `map_*.png` (top-down), `decisions.jsonl` (thought + actions).

## Tests
    python tests/test_agent.py

## Honest limits
* The built-in simulator is a simple 2-D world that renders a simplified camera image (flat-shaded people). Not photorealistic.
* The VLM is Claude through the API. This repo does not train a VLM. To train your own you would fine-tune an open VLM on logged frames + decisions (`decisions.jsonl`).
* "Detections" in hybrid mode come from a SIMULATED detector. `--vision-only` removes them.
* Tested here only with the MockVLM and unit tests. The real API call (`ClaudeVLM`) has not been run against the live service.
* A physics engine (PyBullet / MuJoCo / Isaac Sim) backend and a humanoid with real walking are not included yet.

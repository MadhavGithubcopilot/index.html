"""VLM backends. A VLM receives the robot's camera image + a text observation and answers with tool calls.
 - ClaudeVLM: a real vision-language model through the Anthropic Messages API (needs ANTHROPIC_API_KEY).
 - MockVLM:   NOT a VLM. Simple rules on the simulated detector output, for offline tests and demos."""
import base64, io, json, os, urllib.request, urllib.error
from dataclasses import dataclass, field

SYSTEM_PROMPT = """You are the decision layer of ROBOGUARD RG-01, a SIMULATED school safety robot in a virtual school.
Each turn you get (1) an image from the robot's front camera and (2) a text status: pose, battery, lidar ranges and,
when available, detections from a simulated detector. Bearing is in degrees, positive = LEFT of the robot's heading.
Decide what to do by calling tools. Rules:
- Look at the image. A person with a raised hand wants help: approach and assist.
- A person standing on the orange taped floor area is inside the restricted zone: raise an alert, approach, then ask them to leave.
- Be calm, polite and short. Warn before escalating. Never push or block anyone.
- If nothing needs attention, call NO tools (the robot keeps patrolling by itself).
- You do not control the wheels directly; low-level driving and collision stopping are handled by a safety controller.
- This is a simulation. Never claim to be a real robot or to use real sensors.
Write one short sentence of reasoning before any tool call."""

def _obj(props, req=()):
    return {"type": "object", "properties": props, "required": list(req)}

TOOLS = [
    {"name": "approach", "description": "Drive towards a spot given by bearing (deg, +left) and distance (m) as seen from the robot now. Stops ~1.6 m short. Optionally pass track_id to follow that detected person.",
     "input_schema": _obj({"bearing_deg": {"type": "number"}, "distance_m": {"type": "number"}, "track_id": {"type": "integer"}, "reason": {"type": "string"}}, ["bearing_deg", "distance_m"])},
    {"name": "ask_to_leave_zone", "description": "Politely ask the detected person (track_id) to leave the restricted zone. Robot must be within ~5 m.",
     "input_schema": _obj({"track_id": {"type": "integer"}}, ["track_id"])},
    {"name": "speak", "description": "Say a short sentence out loud.", "input_schema": _obj({"text": {"type": "string"}}, ["text"])},
    {"name": "raise_alert", "description": "Show an alert on the dashboard.",
     "input_schema": _obj({"title": {"type": "string"}, "detail": {"type": "string"}, "level": {"type": "string", "enum": ["info", "warning", "danger"]}}, ["title", "level"])},
    {"name": "hold_position", "description": "Stay still for a few seconds (max 15).", "input_schema": _obj({"seconds": {"type": "number"}}, ["seconds"])},
    {"name": "resume_patrol", "description": "Finish assisting and go back to the patrol route.", "input_schema": _obj({})},
    {"name": "log_note", "description": "Remember a short fact for later turns.", "input_schema": _obj({"text": {"type": "string"}}, ["text"])},
]

@dataclass
class Decision:
    thought: str = ""
    actions: list = field(default_factory=list)   # [{"tool": str, "args": dict}]
    source: str = ""

def image_to_b64(img) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def observation_text(obs, memory, include_detections=True) -> str:
    d = {"time_s": obs["t"], "pose": obs["pose"], "battery_pct": obs["battery_pct"], "lidar_m": obs["lidar_m"],
         "memory": memory[-5:]}
    if include_detections: d["detections"] = obs.get("detections", [])
    return json.dumps(d)

class ClaudeVLM:
    def __init__(self, model=None, api_key=None, include_detections=True, timeout=45):
        self.model = model or os.environ.get("ROBOGUARD_MODEL", "claude-sonnet-5-5")
        self.key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.include_detections = include_detections
        self.timeout = timeout
        if not self.key: raise RuntimeError("Set ANTHROPIC_API_KEY to use ClaudeVLM (or run with --vlm mock).")

    def build_request(self, obs, memory):
        return {"model": self.model, "max_tokens": 500, "system": SYSTEM_PROMPT, "tools": TOOLS,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_to_b64(obs["image"])}},
                    {"type": "text", "text": "Robot status (JSON):\n" + observation_text(obs, memory, self.include_detections)}]}]}

    @staticmethod
    def parse_response(j) -> Decision:
        blocks = j.get("content", [])
        thought = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()[:300]
        acts = [{"tool": b["name"], "args": b.get("input", {})} for b in blocks if b.get("type") == "tool_use"]
        return Decision(thought, acts, "Claude VLM")

    def decide(self, obs, memory) -> Decision:
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(self.build_request(obs, memory)).encode(),
                                     headers={"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return self.parse_response(json.load(r))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"API error {e.code}: {e.read()[:200]!r}")

class MockVLM:
    """NOT a vision model. Reads the simulated detector's flags. Lets you test the whole agent offline."""
    def __init__(self): self.handled = set()
    def decide(self, obs, memory) -> Decision:
        dets = obs.get("detections", [])
        z = next((d for d in dets if d["in_restricted_zone"]), None)
        if z:
            acts = [{"tool": "raise_alert", "args": {"title": "Restricted zone", "detail": z["name"], "level": "danger"}},
                    {"tool": "approach", "args": {"bearing_deg": z["bearing_deg"], "distance_m": z["distance_m"], "track_id": z["track_id"]}}]
            if z["distance_m"] < 5: acts.append({"tool": "ask_to_leave_zone", "args": {"track_id": z["track_id"]}})
            return Decision(f"{z['name']} is on the restricted area.", acts, "MOCK (not a VLM)")
        h = next((d for d in dets if d["hand_raised"]), None)
        if h:
            acts = [{"tool": "approach", "args": {"bearing_deg": h["bearing_deg"], "distance_m": h["distance_m"], "track_id": h["track_id"]}}]
            if h["distance_m"] < 2.2: acts.append({"tool": "speak", "args": {"text": f"Hello {h['name']}, how can I help?"}})
            return Decision(f"{h['name']} raised a hand.", acts, "MOCK (not a VLM)")
        return Decision("Nothing needs attention.", [], "MOCK (not a VLM)")

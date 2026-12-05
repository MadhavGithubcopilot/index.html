// ROBOGUARD LLM brain server (SIMULATION helper). Node 18+, no dependencies.
// Run:  set ANTHROPIC_API_KEY=your_key   (Windows CMD)   then   node server.js
// The key stays on YOUR computer, never inside the web page.
const http = require("http");
const KEY = process.env.ANTHROPIC_API_KEY;
const MODEL = process.env.MODEL || "claude-sonnet-5-5";
const PORT = process.env.PORT || 8787;
if (!KEY) { console.error("Set ANTHROPIC_API_KEY first."); process.exit(1); }

const SYSTEM = `You are the decision layer of ROBOGUARD RG-01, a SIMULATED school safety robot in a virtual classroom.
You receive a JSON observation of the simulation. Decide what the robot should do by calling tools.
Rules: only use the tools; be calm and polite; warn before escalating; help people with raised hands;
if someone is in the restricted zone, raise an alert, go to them and ask them to leave;
do nothing (no tool calls) when nothing needs attention; never claim to be a real robot or use real sensors.
Always include one short sentence of reasoning in text.`;

const obj = (props, req) => ({ type: "object", properties: props, required: req || [] });
const TOOLS = [
  { name: "go_to_person", description: "Drive to a person by id.", input_schema: obj({ person_id: { type: "integer" } }, ["person_id"]) },
  { name: "ask_to_leave_zone", description: "Politely ask a person in the restricted zone to leave.", input_schema: obj({ person_id: { type: "integer" } }, ["person_id"]) },
  { name: "speak", description: "Say something short out loud.", input_schema: obj({ text: { type: "string" } }, ["text"]) },
  { name: "raise_alert", description: "Show an alert on the dashboard.", input_schema: obj({ title: { type: "string" }, detail: { type: "string" }, level: { type: "string", enum: ["safe", "warning", "danger"] } }, ["title", "level"]) },
  { name: "hold_position", description: "Stay still for a few seconds (max 15).", input_schema: obj({ seconds: { type: "number" } }, ["seconds"]) },
  { name: "resume_patrol", description: "Stop assisting and continue the patrol.", input_schema: obj({}) },
  { name: "log_note", description: "Remember a short fact for later.", input_schema: obj({ text: { type: "string" } }, ["text"]) }
];

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Access-Control-Allow-Private-Network": "true"
};

http.createServer(async (req, res) => {
  if (req.method === "OPTIONS") { res.writeHead(204, cors); return res.end(); }
  if (req.method !== "POST" || req.url !== "/decide") { res.writeHead(404, cors); return res.end(); }
  let body = ""; for await (const c of req) { body += c; if (body.length > 20000) break; }
  try {
    const obs = JSON.parse(body);
    const r = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: { "x-api-key": KEY, "anthropic-version": "2023-06-01", "content-type": "application/json" },
      body: JSON.stringify({ model: MODEL, max_tokens: 400, system: SYSTEM, tools: TOOLS,
        messages: [{ role: "user", content: "Observation:\n" + JSON.stringify(obs) }] })
    });
    const j = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(j).slice(0, 200));
    const thought = (j.content.filter(b => b.type === "text").map(b => b.text).join(" ") || "").slice(0, 200);
    const actions = j.content.filter(b => b.type === "tool_use").map(b => ({ tool: b.name, args: b.input }));
    res.writeHead(200, { ...cors, "Content-Type": "application/json" });
    res.end(JSON.stringify({ thought, actions }));
  } catch (e) {
    console.error(e.message);
    res.writeHead(500, { ...cors, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: e.message }));
  }
}).listen(PORT, () => console.log("ROBOGUARD brain server on http://localhost:" + PORT + "/decide  (model " + MODEL + ")"));

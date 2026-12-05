# ROBOGUARD RG-01 — simulation (made by Madhav)

Everything here is a SIMULATION. No real robot, camera or sensor is involved.

## Use the page
Open `index.html` (or the GitHub Pages link). Press Start. The "AI brain" card decides every ~3 s.

## Use a real LLM as the brain (optional)
1. Install Node 18+.
2. In a terminal: `set ANTHROPIC_API_KEY=your_key` then `node server.js` (Windows CMD).
3. On the page choose "LLM brain" in the AI brain card. Keep the URL `http://localhost:8787/decide`.
The key stays on your computer. If the server is off the page falls back to the built-in rule brain.
Note: Chrome allows an https page to call localhost; some other browsers may block it. If so, open `index.html` from your own disk.

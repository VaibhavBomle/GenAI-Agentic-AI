# Run the Google ADK agent

The agent entry point is `google_adk/agent.py`. Run the ADK web server from
`AGENT/AI`, the directory containing the `google_adk` agent folder.

## Start the web UI

From the repository root:

```bash
source .venv313/bin/activate
export GOOGLE_API_KEY="YOUR_GOOGLE_API_KEY"
cd AGENT/AI
adk web
```

If `.venv313` does not exist yet, create it from the repository root and install
the ADK package:

```bash
python3.13 -m venv .venv313
source .venv313/bin/activate
python -m pip install google-adk
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and select `google_adk`
in the agent list. Press `Ctrl+C` in the terminal to stop the server.

Keep your API key private; do not commit it to the repository.

# GenAI-Agentic-AI

## Setup

Use Python 3.12 for the project dependencies. On Python 3.15, ChromaDB's
`onnxruntime` dependency has no matching distribution for macOS ARM64, which
can make pip backtrack until it reports `resolution-too-deep`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

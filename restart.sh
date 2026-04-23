#!/bin/bash
set -e
cd ~/.openclaw/workspace/token-gate
source .venv/bin/activate

# Kill old
pkill -f "uvicorn.*8005" 2>/dev/null || true
sleep 1

# Start fresh
nohup python3 -c "import uvicorn; from main import app; uvicorn.run(app, host='0.0.0.0', port=8005)" > /tmp/tokengate.log 2>&1 &
echo "TokenGate restarted on :8005"
sleep 2
curl -s http://localhost:8005/health | python3 -m json.tool

#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "=== TokenGate Setup ==="

# Create venv
if [ ! -d .venv ]; then
    python3 -m venv .venv
    echo "Virtual environment created."
fi

source .venv/bin/activate
pip install -q -r requirements.txt
touch .venv/.installed

# Create .env if not exists
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env — edit it and add your API key."
fi

# Create data dir
mkdir -p ~/.openclaw/token-gate

# Install systemd user service
if command -v systemctl &> /dev/null; then
    mkdir -p ~/.config/systemd/user
    sed "s|/home/joao/.openclaw/workspace/token-gate|$(pwd)|g" token-gate.service > ~/.config/systemd/user/token-gate.service
    systemctl --user daemon-reload
    echo "Systemd service installed: token-gate.service"
    echo "  Start: systemctl --user start token-gate"
    echo "  Enable: systemctl --user enable token-gate"
fi

echo ""
echo "Setup complete. Next steps:"
echo "  1. Edit .env and add your API key"
echo "  2. ./start.sh  (or systemctl --user start token-gate)"
echo "  3. Test: curl http://localhost:8000/health"

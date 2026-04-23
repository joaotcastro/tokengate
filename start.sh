#!/bin/bash
set -e

cd "$(dirname "$0")"

# Check if venv exists
if [ ! -d .venv ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

source .venv/bin/activate

# Install deps if needed
if [ ! -f .venv/.installed ]; then
    echo "Installing dependencies..."
    pip install -q -r requirements.txt
    touch .venv/.installed
fi

# Check for API key
if [ -z "$KIMI_API_KEY" ] && [ -z "$OPENAI_API_KEY" ]; then
    echo "WARNING: No API key set. Set KIMI_API_KEY or OPENAI_API_KEY."
fi

# Check Ollama
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "WARNING: Ollama not responding on :11434. Compression will be disabled."
fi

echo "Starting TokenGate on http://0.0.0.0:8000"
python3 main.py

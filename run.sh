#!/usr/bin/env bash

set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

if ! command -v uv >/dev/null 2>&1; then
    echo "This project needs uv, but uv was not found on your PATH." >&2
    echo "Install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

echo "Preparing the environment..."
uv sync --quiet

port="${PORT:-8501}"

echo "Starting the Genetic Algorithm Blueprint web UI..."
echo "Open http://localhost:${port} in your browser when the server is ready."
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
exec uv run streamlit run app.py --server.headless=true --server.port="$port"

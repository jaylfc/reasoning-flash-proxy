#!/usr/bin/env bash
# Loads config from .env and starts the proxy. Usage: ./run.sh [port]
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .env ]; then
  set -a; . ./.env; set +a
fi
: "${UPSTREAM_URL:?set UPSTREAM_URL in .env}"
exec python3 reasoning_flash_proxy.py "${1:-${PORT:-8765}}"

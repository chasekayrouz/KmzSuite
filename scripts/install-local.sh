#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec /usr/bin/python3 -B scripts/install_local.py "$@"

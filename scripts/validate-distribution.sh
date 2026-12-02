#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$KMZ_ROOT"
KMZ_DISTRIBUTION="${1:-$HOME/Applications/KmzSuite}"
.venv/bin/python scripts/validate_distribution.py "$KMZ_DISTRIBUTION"

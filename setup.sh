#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$#" -eq 0 ]; then
  exec "$DIR/mantle.sh" --check
else
  exec "$DIR/mantle.sh" "$@"
fi

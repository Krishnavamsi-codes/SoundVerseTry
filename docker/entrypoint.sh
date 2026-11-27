#!/bin/sh
# Build the deterministic synthetic test pack on first start (audio is git-ignored), then run the command.
set -e
if [ ! -d testpack/audio ] || [ -z "$(ls -A testpack/audio 2>/dev/null)" ]; then
  echo "[entrypoint] building synthetic test pack (about 2-3 min, first run only)..."
  python testpack/build_synthetic.py
fi
exec "$@"

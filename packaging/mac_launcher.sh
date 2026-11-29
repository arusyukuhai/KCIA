#!/bin/sh
set -eu
RES="$(CDPATH= cd -- "$(dirname -- "$0")/../Resources" && pwd)"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
if [ -f "$RES/app/update-channel.json" ]; then export KCIA_UPDATE_CONFIG="$RES/app/update-channel.json"; fi
# Keep training data outside the signed application bundle. Preserve an explicit data-root setting and the existing pinned root.
cd "$HOME"
exec "$RES/runtime/bin/python3.12" "$RES/app/kcia.py" "$@"

#!/usr/bin/env bash
# Start Label Studio for RoadAI field data, reachable from this computer only.
#
#   ml/labelling/start_label_studio.sh            # then open http://127.0.0.1:8080
#
# Frames are served from ~/Downloads/roadai_field (prepare_field_data.py writes there). Label Studio's own
# database, with your labels, is kept beside them in ~/Downloads/roadai_field/label_studio_data. Nothing is
# in the repository and nothing is sent out: usage statistics and the update check are off.
set -euo pipefail

FIELD_ROOT="${ROADAI_FIELD_ROOT:-$HOME/Downloads/roadai_field}"
PORT="${PORT:-8080}"
LS="${LABEL_STUDIO:-$HOME/.venvs/label-studio/bin/label-studio}"

if [[ ! -x "$LS" ]]; then
  cat >&2 <<EOF
Label Studio is not installed at $LS. Install it in its own environment (Python 3.12):
  python3.12 -m venv ~/.venvs/label-studio
  ~/.venvs/label-studio/bin/pip install label-studio "sentry-sdk>=2,<3"
EOF
  exit 1
fi
mkdir -p "$FIELD_ROOT/label_studio_data"

export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$FIELD_ROOT"
export LABEL_STUDIO_COLLECT_ANALYTICS=false
export LABEL_STUDIO_LATEST_VERSION_CHECK=false
export LABEL_STUDIO_CONVERTER_DOWNLOAD_RESOURCES=false

echo "Label Studio: http://127.0.0.1:$PORT   (frames from $FIELD_ROOT; Ctrl+C to stop)"
exec "$LS" start --data-dir "$FIELD_ROOT/label_studio_data" \
  --internal-host 127.0.0.1 --host "http://127.0.0.1:$PORT" --port "$PORT"

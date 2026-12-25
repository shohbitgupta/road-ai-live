#!/usr/bin/env python3
"""Run the RoadAI road-damage model on a recorded video (phase P1).

Usage (from the repo root):
    ml/.venv/bin/python edge/detect_video.py --source ~/Videos/road.mp4 --fps 15 --annotated-video

See edge/README.md for all options and the output format.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from roadai_edge.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

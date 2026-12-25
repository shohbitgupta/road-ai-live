"""RoadAI Live edge agent: runs the road-damage model on recorded video (phase P1).

The same agent is meant to read webcams and network streams later, so input handling,
detection and record keeping are separate modules:

    sources.py   video file / webcam / RTSP input, frame timestamps, frame sampling
    detector.py  ONNX model with the Android app's exact pre- and post-processing
    records.py   ontology records (frames, inference runs, detections) and their checks
    output.py    events.jsonl, run.json, optional annotated video and frames
    pipeline.py  the processing loop and its timing statistics
    cli.py       command line
"""

__version__ = "0.1.0"

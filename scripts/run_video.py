"""
Run the PPE alarm pipeline on a video.

    python scripts/run_video.py --video site.mp4 --formulation direct --out annotated.mp4

Detect + track (ByteTrack) -> per-worker alarm rule -> persistence filter -> annotated video + event log.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ppe_study as ps  # noqa: E402

# Alarm thresholds chosen on validation data in notebook 03 (seed 0)
DEFAULT_THRESHOLD = {"direct": 0.05, "compositional": 0.10}

p = argparse.ArgumentParser()
p.add_argument("--video", required=True)
p.add_argument("--formulation", choices=["direct", "compositional"], default="direct")
p.add_argument("--weights", default=None, help="defaults to weights/<formulation>_seed0.pt")
p.add_argument("--threshold", type=float, default=None)
p.add_argument("--persist-frames", type=int, default=15, help="frames an alarm must persist to switch on/off")
p.add_argument("--out", default="annotated.mp4")
p.add_argument("--device", default="cpu", help="'cpu' or a GPU index such as 0")
a = p.parse_args()

weights = a.weights or Path(__file__).resolve().parents[1] / "weights" / f"{a.formulation}_seed0.pt"
tau = a.threshold if a.threshold is not None else DEFAULT_THRESHOLD[a.formulation]
device = int(a.device) if a.device.isdigit() else a.device

res = ps.run_video(weights, a.formulation, tau, a.video, a.out, persist_frames=a.persist_frames, device=device)
events = Path(a.out).with_suffix(".events.csv")
pd.DataFrame(res.pop("events")).to_csv(events, index=False)
print(json.dumps(res, indent=2, default=float))
print(f"\nannotated video: {a.out}\nevent log: {events}")

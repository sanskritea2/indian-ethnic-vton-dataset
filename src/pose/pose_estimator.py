"""MediaPipe Pose → normalized 33-landmark JSON per image."""
from __future__ import annotations
import json
from pathlib import Path
import cv2

try:
    import mediapipe as mp
except ImportError:
    mp = None

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"

VTON_KEY = {
    11:"left_shoulder", 12:"right_shoulder",
    13:"left_elbow",    14:"right_elbow",
    15:"left_wrist",    16:"right_wrist",
    23:"left_hip",      24:"right_hip",
}

class PoseEstimator:
    def __init__(self):
        if mp is None: raise RuntimeError("mediapipe not installed")
        self.pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2)

    def estimate(self, image_path: Path) -> dict | None:
        im = cv2.imread(str(image_path))
        if im is None: return None
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        if not res.pose_landmarks: return None
        lms = res.pose_landmarks.landmark
        compact = {VTON_KEY[i]: [round(lms[i].x,4), round(lms[i].y,4)] for i in VTON_KEY}
        full = {f"lm_{i}": [round(l.x,4), round(l.y,4), round(l.z,4), round(l.visibility,3)]
                for i, l in enumerate(lms)}
        return {"image_id": image_path.name, "compact": compact, "landmarks": full}

def main():
    out = DATA / "metadata" / "poses.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    est = PoseEstimator()
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for img in DATA.rglob("*.jpg"):
            if "metadata" in img.parts: continue
            rec = est.estimate(img)
            if rec: f.write(json.dumps(rec) + "\n"); n += 1
    print(f"Wrote {n} pose records")

if __name__ == "__main__":
    main()

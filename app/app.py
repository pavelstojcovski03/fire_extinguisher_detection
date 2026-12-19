"""
Real-time detection and inventory of fire extinguishers (YOLO + ByteTrack).

Run:
    python app.py                       # asks for location in the terminal
    python app.py --location "Building 2, Floor 1, Corridor A"
    python app.py --source video.mp4    # test on a recorded video instead of the webcam

Keys in the video window:
    q  - save the inventory record for the current location and quit
    n  - save the record and start a NEW location (type the new location in the terminal)
    r  - reset the count for the current location without saving
"""

import argparse
import csv
import os
import time
from datetime import datetime

import cv2
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="best.pt", help="path to trained weights")
    p.add_argument("--source", default="0", help="webcam index (0, 1, ...) or a video file")
    p.add_argument("--location", default=None, help="building / floor / corridor")
    p.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    p.add_argument("--min-frames", type=int, default=5,
                   help="a track must be seen this many frames before it is counted "
                        "(filters out short false detections)")
    p.add_argument("--count-conf", type=float, default=0.6,
                   help="a track is counted only if its best confidence reaches this value "
                        "(boxes below it are still drawn, in orange)")
    p.add_argument("--merge-seconds", type=float, default=3.0,
                   help="a new track that appears where a counted extinguisher was lost "
                        "within this many seconds is treated as the same extinguisher")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out", default="inventory", help="output folder for CSV and snapshots")
    return p.parse_args()


TRACKER_YAML = """\
# ByteTrack settings tuned for walking past extinguishers
tracker_type: bytetrack
track_high_thresh: 0.5
track_low_thresh: 0.1
new_track_thresh: 0.6
track_buffer: 90      # keep a lost track ~3 s (default 30) so it keeps its ID
match_thresh: 0.8
fuse_score: True
"""


def write_tracker_config(path="tracker_fire.yaml"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(TRACKER_YAML)
    return path


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def near(a, b):
    """True if two boxes overlap or their centres are close relative to box size."""
    if iou(a, b) > 0.2:
        return True
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5 < 0.75 * size


def ask_location():
    loc = input("Location (building, floor, corridor): ").strip()
    return loc or "Unknown location"


def safe_name(text):
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")[:60]


class Inventory:
    """Keeps the unique-count state for one location."""

    def __init__(self, location, out_dir, min_frames, count_conf=0.6, merge_seconds=3.0):
        self.location = location
        self.out_dir = out_dir
        self.min_frames = min_frames
        self.count_conf = count_conf
        self.merge_seconds = merge_seconds
        self.started = datetime.now()
        self.seen_frames = {}      # track_id -> number of frames the track was seen
        self.best_conf = {}        # track_id -> best confidence seen so far
        self.counted = {}          # counted extinguisher id -> best confidence
        self.alias = {}            # tracker id -> counted extinguisher id (merged tracks)
        self.last_box = {}         # counted id -> last box seen
        self.last_time = {}        # counted id -> time last seen
        self.snapshots = {}        # counted id -> snapshot file path
        self.merged = 0            # how many duplicate tracks were merged
        stamp = self.started.strftime("%Y%m%d_%H%M%S")
        self.snap_dir = os.path.join(out_dir, "snapshots", f"{stamp}_{safe_name(location)}")

    def resolve(self, tid):
        """Tracker id -> id of the counted extinguisher it belongs to (or itself)."""
        return self.alias.get(tid, tid)

    def is_counted(self, tid):
        return self.resolve(tid) in self.counted

    def update(self, frame, boxes):
        """boxes: list of (track_id, conf, x1, y1, x2, y2)."""
        now = time.time()
        visible = {self.resolve(t) for t, *_ in boxes}
        for tid, conf, x1, y1, x2, y2 in boxes:
            box = (x1, y1, x2, y2)
            self.seen_frames[tid] = self.seen_frames.get(tid, 0) + 1
            self.best_conf[tid] = max(self.best_conf.get(tid, 0.0), conf)
            cid = self.resolve(tid)

            if cid in self.counted:
                self.last_box[cid], self.last_time[cid] = box, now
                if conf > self.counted[cid]:
                    # keep the most confident view of each extinguisher
                    self.counted[cid] = conf
                    self._save_snapshot(frame, cid, *box)
                continue

            # new track: is it an extinguisher we already counted and just lost?
            match = None
            for old, old_box in self.last_box.items():
                if old in visible:
                    continue
                if now - self.last_time[old] <= self.merge_seconds and near(box, old_box):
                    match = old
                    break
            if match is not None:
                self.alias[tid] = match
                self.merged += 1
                self.last_box[match], self.last_time[match] = box, now
                continue

            # count it only once it is stable and confident enough
            if (self.seen_frames[tid] >= self.min_frames
                    and self.best_conf[tid] >= self.count_conf):
                self.counted[tid] = conf
                self.last_box[tid], self.last_time[tid] = box, now
                self._save_snapshot(frame, tid, *box)

    def _save_snapshot(self, frame, tid, x1, y1, x2, y2):
        os.makedirs(self.snap_dir, exist_ok=True)
        h, w = frame.shape[:2]
        pad = 20
        crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if crop.size == 0:
            return
        path = os.path.join(self.snap_dir, f"extinguisher_id{tid}.jpg")
        cv2.imwrite(path, crop)
        self.snapshots[tid] = path

    @property
    def unique_count(self):
        return len(self.counted)

    def save(self):
        os.makedirs(self.out_dir, exist_ok=True)
        csv_path = os.path.join(self.out_dir, "inventory.csv")
        new_file = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["location", "start_time", "end_time", "unique_count",
                            "track_ids", "merged_duplicates", "snapshot_folder"])
            w.writerow([
                self.location,
                self.started.strftime("%Y-%m-%d %H:%M:%S"),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                self.unique_count,
                " ".join(str(t) for t in sorted(self.counted)),
                self.merged,
                self.snap_dir if self.counted else "",
            ])
        print(f"[saved] {self.location}: {self.unique_count} extinguishers "
              f"({self.merged} duplicate tracks merged) -> {csv_path}")


def draw_panel(frame, location, in_view, unique, fps):
    h, w = frame.shape[:2]
    panel_h = 70
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, f"Location: {location}", (10, h - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"In view: {in_view}   Unique counted: {unique}", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "q: save+quit  n: new location  r: reset", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    args = parse_args()
    model = YOLO(args.model)
    source = int(args.source) if args.source.isdigit() else args.source

    # ask for the location BEFORE opening the camera, otherwise the webcam
    # stream times out while waiting for input
    location = args.location or ask_location()

    def new_inventory(loc):
        return Inventory(loc, args.out, args.min_frames, args.count_conf, args.merge_seconds)

    inv = new_inventory(location)
    tracker_cfg = write_tracker_config()

    if isinstance(source, int) and os.name == "nt":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  # more stable on Windows than MSMF
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open source: {args.source}")
        return
    failed_reads = 0

    prev = time.time()
    fps = 0.0
    window = "Fire extinguisher inventory"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if isinstance(source, int) and failed_reads < 30:
                    time.sleep(0.05)  # webcam hiccup: try again
                    continue
                print("End of stream.")
                break
            failed_reads = 0

            results = model.track(frame, persist=True, conf=args.conf, imgsz=args.imgsz,
                                  tracker=tracker_cfg, verbose=False)[0]

            boxes = []
            if results.boxes is not None and results.boxes.id is not None:
                ids = results.boxes.id.int().tolist()
                confs = results.boxes.conf.tolist()
                xyxy = results.boxes.xyxy.int().tolist()
                for tid, conf, (x1, y1, x2, y2) in zip(ids, confs, xyxy):
                    boxes.append((tid, conf, x1, y1, x2, y2))

            inv.update(frame, boxes)

            # draw boxes after the snapshot so snapshots stay clean
            for tid, conf, x1, y1, x2, y2 in boxes:
                color = (0, 200, 0) if inv.is_counted(tid) else (0, 165, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"fire_extinguisher ID {inv.resolve(tid)} {conf:.2f}"
                cv2.putText(frame, label, (x1, max(15, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            draw_panel(frame, inv.location, len(boxes), inv.unique_count, fps)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                inv.save()
                inv = new_inventory(ask_location())
                try:  # restart track IDs for the new location
                    model.predictor.trackers[0].reset()
                except Exception:
                    pass
            if key == ord("r"):
                inv = new_inventory(inv.location)
                print("[reset] count cleared")
    except KeyboardInterrupt:
        pass
    finally:
        inv.save()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
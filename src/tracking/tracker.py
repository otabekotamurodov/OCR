import math

class WagonTracker:
    def __init__(self, max_distance=80, max_missing=10):
        self.tracks = {}
        self.next_id = 1
        self.max_distance = max_distance
        self.max_missing = max_missing

    def _center(self, bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def _distance(self, c1, c2):
        return math.hypot(c1[0] - c2[0], c1[1] - c2[1])

    def update(self, detections, frame_idx):
        """
        detections: list of bbox [x1,y1,x2,y2]
        """
        assigned = set()

        for track_id, track in self.tracks.items():
            track["matched"] = False

        for det in detections:
            cx, cy = self._center(det)
            best_id = None
            best_dist = self.max_distance

            for track_id, track in self.tracks.items():
                px, py = track["center"]
                dist = self._distance((cx, cy), (px, py))
                if dist < best_dist:
                    best_dist = dist
                    best_id = track_id

            if best_id is not None:
                self.tracks[best_id]["center"] = (cx, cy)
                self.tracks[best_id]["last_seen"] = frame_idx
                self.tracks[best_id]["bboxes"].append(det)
                self.tracks[best_id]["matched"] = True
            else:
                self.tracks[self.next_id] = {
                    "center": (cx, cy),
                    "bboxes": [det],
                    "ocr_results": [],
                    "confidences": [],
                    "frames": [],
                    "last_seen": frame_idx,
                    "matched": True
                }
                self.next_id += 1

        # remove lost tracks
        remove_ids = []
        for track_id, track in self.tracks.items():
            if frame_idx - track["last_seen"] > self.max_missing:
                remove_ids.append(track_id)

        for rid in remove_ids:
            del self.tracks[rid]

        return self.tracks

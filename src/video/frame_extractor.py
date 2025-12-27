import os
import cv2

class FrameExtractor:
    def __init__(self, save_dir, original_fps, target_fps):
        self.save_dir = save_dir
        self.original_fps = original_fps
        self.target_fps = target_fps

        self.skip = max(1, int(original_fps / target_fps))
        os.makedirs(save_dir, exist_ok=True)

    def should_save(self, frame_idx):
        return frame_idx % self.skip == 0

    def save(self, frame, frame_idx):
        name = f"frame_{frame_idx:06d}.jpg"
        path = os.path.join(self.save_dir, name)
        cv2.imwrite(path, frame)
        return path

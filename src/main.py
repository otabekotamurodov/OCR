import cv2
import zmq
import time
import os
from ultralytics import YOLO

# ===============================
# CONFIG
# ===============================
VIDEO_PATH = "D:/projects/OCR/data/videos/2_crop.mp4"
YOLO_MODEL_PATH = "D:/projects/OCR/models/yolo/yolov8.pt"
OCR_ENDPOINT = "tcp://127.0.0.1:5555"

SAVE_DIR = "D:/projects/OCR/data/tmp_crops"
OUT_VIDEO = "D:/projects/OCR/data/videos/2_crop_result.mp4"

CONF_THRES = 0.4
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_VIDEO), exist_ok=True)

# ===============================
# INIT YOLO
# ===============================
print("[MAIN] Loading YOLO model...")
yolo = YOLO(YOLO_MODEL_PATH)

# ===============================
# INIT ZMQ (REQ → OCR)
# ===============================
ctx = zmq.Context()
ocr_socket = ctx.socket(zmq.REQ)
ocr_socket.connect(OCR_ENDPOINT)

# ===============================
# VIDEO INPUT
# ===============================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("❌ Video ochilmadi")

fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ===============================
# VIDEO OUTPUT
# ===============================
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (w, h))

print("[MAIN] Real-time OCR loop started")

frame_id = 0

# ===============================
# REAL-TIME LOOP
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # -------------------------------
    # YOLO DETECTION
    # -------------------------------
    results = yolo(frame, conf=CONF_THRES, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for i, box in enumerate(r.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # -------------------------------
            # SAVE CROP
            # -------------------------------
            crop_name = f"crop_{frame_id}_{i}.jpg"
            # crop_path = os.path.join(SAVE_DIR, crop_name)
            crop_path = SAVE_DIR + "/" + crop_name
            cv2.imwrite(crop_path, frame)

            # -------------------------------
            # SEND TO OCR
            # -------------------------------
            req = {
                "frame_id": frame_id,
                "track_id": 0,
                "bbox": [x1, y1, x2, y2],
                "image": crop_path
            }

            ocr_socket.send_json(req)
            ocr_resp = ocr_socket.recv_json()

            text = ocr_resp.get("text")
            score = ocr_resp.get("confidence", 0.0)

            # -------------------------------
            # OVERLAY
            # -------------------------------
            if text:
                label = f"{text} ({score:.2f})"
                color = (0, 255, 0)
            else:
                label = "NO VALID TEXT"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # -------------------------------
    # SHOW + SAVE FRAME
    # -------------------------------
    cv2.imshow("YOLO + OCR REALTIME", frame)
    writer.write(frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
writer.release()
cv2.destroyAllWindows()

print("[MAIN] Finished")
print("[MAIN] Saved video:", OUT_VIDEO)

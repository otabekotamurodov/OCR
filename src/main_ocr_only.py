import cv2
import zmq
import re
import os

# ===============================
# CONFIG
# ===============================
VIDEO_PATH = "D:/projects/OCR/data/videos/1_crop.mp4"
OUT_VIDEO  = "D:/projects/OCR/data/videos/ocr_only_10fps_result.mp4"
OCR_ENDPOINT = "tcp://127.0.0.1:5555"

PROCESS_EVERY_N_FRAME = 20
WAGON_REGEX = re.compile(r"^\d{7,8}$")

# ===============================
# INIT ZMQ OCR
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

orig_fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 👉 output FPS = original / 10
out_fps = orig_fps / PROCESS_EVERY_N_FRAME

# ===============================
# VIDEO OUTPUT (faqat ishlangan kadrlar)
# ===============================
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_VIDEO, fourcc, out_fps, (w, h))

print(f"[MAIN] OCR-only started | every {PROCESS_EVERY_N_FRAME} frame")
print(f"[MAIN] Input FPS: {orig_fps} → Output FPS: {out_fps}")

frame_id = 0
processed_id = 0

last_text = ""
last_conf = 0.0

# ===============================
# MAIN LOOP
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # -------------------------------
    # SKIP FRAMES
    # -------------------------------
    if frame_id % PROCESS_EVERY_N_FRAME != 0:
        continue

    processed_id += 1

    # -------------------------------
    # TEMP FRAME FOR OCR
    # -------------------------------
    tmp_path = "tmp_frame.jpg"
    cv2.imwrite(tmp_path, frame)

    # -------------------------------
    # OCR REQUEST
    # -------------------------------
    req = {
        "frame_id": frame_id,
        "track_id": 0,
        "bbox": [0, 0, w, h],
        "image": tmp_path
    }

    ocr_socket.send_json(req)
    resp = ocr_socket.recv_json()

    text = resp.get("text", "")
    conf = float(resp.get("confidence", 0.0))

    # -------------------------------
    # WAGON RULE
    # -------------------------------
    if text and WAGON_REGEX.match(text):
        last_text = text
        last_conf = conf

    # -------------------------------
    # OVERLAY
    # -------------------------------
    label = "WAGON: ---"
    color = (0, 0, 255)

    if last_text:
        label = f"WAGON: {last_text} | acc: {last_conf:.2f}"
        color = (0, 255, 0)

    cv2.putText(
        frame,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Processed frame: {processed_id}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # -------------------------------
    # SHOW & SAVE ONLY PROCESSED
    # -------------------------------
    cv2.imshow("OCR ONLY (1 / 10 frames)", frame)
    writer.write(frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
writer.release()
cv2.destroyAllWindows()

if os.path.exists("tmp_frame.jpg"):
    os.remove("tmp_frame.jpg")

print("[MAIN] Finished")
print("[MAIN] Processed frames:", processed_id)
print("[MAIN] Saved video:", OUT_VIDEO)

import cv2
import zmq
import re
import os

# ===============================
# CONFIG
# ===============================
VIDEO_PATH = "D:/projects/OCR/data/videos/2_crop.mp4"
OUT_VIDEO  = "D:/projects/OCR/data/videos/ocr_only_lighttext_bw.mp4"
OCR_ENDPOINT = "tcp://127.0.0.1:5555"

PROCESS_EVERY_N_FRAME = 10
WAGON_REGEX = re.compile(r"^\d{7,8}$")

# yozuvlar odatda oq/kul bo‘lgani uchun
TEXT_LIGHT_THRESHOLD = 170

# ===============================
# OCR PREPROCESS (LIGHT → BLACK)
# ===============================
def preprocess_light_text_to_black(frame):
    # 1. Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Yorug‘ ranglarni ajratish (yozuvlar)
    _, mask = cv2.threshold(
        gray,
        TEXT_LIGHT_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )
    # mask: yozuv = oq, fon = qora

    # 3. Invert:
    # yozuv → qora, fon → oq
    inverted = cv2.bitwise_not(mask)

    # 4. Morphology — raqamlarni birlashtirish
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    processed = cv2.morphologyEx(
        inverted,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    return processed  # 1-kanalli BW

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

out_fps = orig_fps / PROCESS_EVERY_N_FRAME

# ===============================
# VIDEO OUTPUT (BW VISUAL)
# ===============================
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_VIDEO, fourcc, out_fps, (w, h))

print("[MAIN] OCR LIGHT-TEXT BW started (1 / 10 frames)")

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
    if frame_id % PROCESS_EVERY_N_FRAME != 0:
        continue

    processed_id += 1

    # -------------------------------
    # PREPROCESS → LIGHT TEXT → BLACK
    # -------------------------------
    bw = preprocess_light_text_to_black(frame)

    # BW → BGR (overlay & video uchun)
    bw_bgr = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

    # -------------------------------
    # OCR
    # -------------------------------
    tmp_path = "tmp_bw.jpg"
    cv2.imwrite(tmp_path, bw)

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

    if text and WAGON_REGEX.match(text):
        last_text = text
        last_conf = conf

    # -------------------------------
    # OVERLAY (BW FRAME USTIGA)
    # -------------------------------
    label = "WAGON: ---"
    color = (0, 0, 255)

    if last_text:
        label = f"WAGON: {last_text} | acc: {last_conf:.2f}"
        color = (0, 255, 0)

    cv2.putText(
        bw_bgr,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2
    )

    cv2.putText(
        bw_bgr,
        "OCR INPUT: LIGHT TEXT → BLACK | 1/10 FRAMES",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # -------------------------------
    # SHOW & SAVE
    # -------------------------------
    cv2.imshow("OCR BW REALTIME", bw_bgr)
    writer.write(bw_bgr)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
writer.release()
cv2.destroyAllWindows()

if os.path.exists("tmp_bw.jpg"):
    os.remove("tmp_bw.jpg")

print("[MAIN] Finished")
print("[MAIN] Processed frames:", processed_id)
print("[MAIN] Saved video:", OUT_VIDEO)

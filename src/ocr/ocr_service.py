import zmq
import base64
import cv2
import numpy as np
import time
from paddleocr import PaddleOCR

# OCR init (GPU avtomatik)
ocr = PaddleOCR()

# ZeroMQ REP
ctx = zmq.Context()
socket = ctx.socket(zmq.REP)
socket.bind("tcp://127.0.0.1:5555")

print("[OCR] Service started on port 5555")

while True:
    msg = socket.recv_json()
    print("[OCR] Received msg {}".format(msg))
    t0 = time.time()

    # # decode image
    # img_bytes = base64.b64decode(msg["image"])
    # img_np = np.frombuffer(img_bytes, np.uint8)
    # img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

    result = ocr.predict(msg["image"])

    texts = result[0]["rec_texts"]
    scores = result[0]["rec_scores"]

    if texts:
        for t, s in zip(texts, scores):
            clean = t.replace(" ", "")
            if clean.isdigit() and len(clean) > 6:
                text = clean
                score = float(s)
                break
            else:
                text = ""
                score = 0.0
    else:
        text = ""
        score = 0.0

    print("[OCR] Text is: {}".format(texts))
    response = {
        "frame_id": msg["frame_id"],
        "track_id": msg["track_id"],
        "text": text,
        "confidence": score,
        "ocr_time_ms": int((time.time() - t0) * 1000)
    }

    socket.send_json(response)

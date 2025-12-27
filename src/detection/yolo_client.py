import zmq
import cv2
import base64
import os

# ZeroMQ REQ
ctx = zmq.Context()
socket = ctx.socket(zmq.REQ)
socket.connect("tcp://127.0.0.1:5555")

# test image
img_path = os.path.join("D:/projects/OCR/data", "test_ocr2.png")
img = cv2.imread(img_path)

if img is None:
    raise RuntimeError("test_ocr.png topilmadi")

_, buffer = cv2.imencode(".jpg", img)
img_b64 = base64.b64encode(buffer).decode("utf-8")

request = {
    "frame_id": 1,
    "track_id": 1,
    "bbox": [0, 0, img.shape[1], img.shape[0]],
    "image": img_b64
}

socket.send_json(request)
response = socket.recv_json()

print("[YOLO CLIENT] OCR RESPONSE:")
print(response)

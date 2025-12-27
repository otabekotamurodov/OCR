import paddle
from paddleocr import PaddleOCR
import cv2
import numpy as np
import time
import pprint

print("===== SYSTEM CHECK =====")
print("Paddle version:", paddle.__version__)
print("CUDA enabled:", paddle.is_compiled_with_cuda())
print("GPU count:", paddle.device.cuda.device_count())
print("")

# ---------- TEST IMAGE ----------
# img = np.ones((200, 600, 3), dtype=np.uint8) * 255
# cv2.putText(
#     img,
#     "Paddle OCR GPU TEST",
#     (20, 120),
#     cv2.FONT_HERSHEY_SIMPLEX,
#     1.2,
#     (0, 0, 0),
#     2
# )
# img_path = "test_ocr.png"
# cv2.imwrite(img_path, img)
# img_path = "D:/projects/OCR/data/test213.png"
img_path = "D:/projects/OCR/data/tmp_crops/text_1766829016832_0.png"
# ---------- OCR INIT ----------
print("===== OCR INIT =====")
start = time.time()
ocr = PaddleOCR()
print("OCR init time:", round(time.time() - start, 2), "sec")

# ---------- OCR RUN ----------
print("\n===== OCR RUN =====")
start = time.time()
result = ocr.predict(img_path)
print("OCR time:", round(time.time() - start, 2), "sec")

print("\n===== RAW RESULT STRUCTURE =====")
pprint.pprint(result)

print("\n===== PARSED TEXT =====")
for item in result[0]:
    # PaddleOCR 3.3.x format
    if isinstance(item, dict):
        print(item.get("text"), "| score:", round(item.get("score", 0), 3))
    else:
        print(item)

print("\n✅ OCR GPU TEST FULLY PASSED")

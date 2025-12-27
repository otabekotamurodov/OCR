=================

```
RTX 3050 6GB

Driver: 591.44

CUDA Runtime: 13.1 (driver darajasida)
```

=================

✅ CUDA 11.8 (tavsiya qilinadi ⭐)

Sabablar:

```
PaddleOCR eng ko‘p test qilingan va stabil variant

numpy / opencv / paddleocr bilan kam konflikt

Windows’da minglab userlar ishlatyapti

Drivering 591.xx → orqaga moslik bor, muammo bo‘lmaydi
```

⚠️ Qolgan variantlar haqida
⚠️ CUDA 12.6

```
Ishlashi mumkin

Lekin PaddleOCR + ba’zi modellarda hali noaniqliklar bor
```

❌ CUDA 12.9

```
Juda yangi

OCR uchun hali tavsiya etilmaydi

Bug / crash ehtimoli yuqori
```

=================

✅ Odatiy venv ishlatamiz (tavsiya)
Nega venv?

```
Windows + PaddleOCR + GPU bilan eng kam muammo

CUDA / Paddle versiyalarini to‘liq nazorat qilamiz

Yengil, tez, ortiqcha bog‘liqlik yo‘q

Anaconda’dagi cudatoolkit ko‘pincha Paddle bilan to‘qnashadi
```

❌ Anaconda nega tavsiya etilmaydi?

```
cudatoolkit versiyasi Paddle’ga mos kelmay qoladi

numpy ABI xatolari tez-tez chiqadi (sen oldin ko‘rgansan)

Paddle jamoasi ham rasman venv/pip yo‘lini tavsiya qiladi
```

=================

## NVIDIA GPU

```
PS C:\Users\Nitro> wmic path win32_VideoController get name
Name
NVIDIA GeForce RTX 3050 6GB Laptop GPU
AMD Radeon(TM) Graphics

PS C:\Users\Nitro> nvidia-smi
Sat Dec 20 13:37:58 2025
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 591.44                 Driver Version: 591.44         CUDA Version: 13.1     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3050 ...  WDDM  |   00000000:01:00.0 Off |                  N/A |
| N/A   35C    P0             10W /   65W |       0MiB /   6144MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

## INTALL

### 3️⃣ Pip, setuptools yangilash

```
python -m pip install --upgrade pip setuptools wheel
```

### 4️⃣ PaddlePaddle GPU (CUDA 11.8) o‘rnatish ⭐

Juda muhim: faqat shu buyruqni ishlatish kerak

```
 python -m pip install paddlepaddle-gpu==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
```

### 5️⃣ Paddle GPU ishlayaptimi — TEST

```
python 
import paddle
print("Paddle:", paddle.__version__)
print("CUDA enabled:", paddle.is_compiled_with_cuda())
print("GPU count:", paddle.device.cuda.device_count())
exit()
```

YOKI

```
python -c "import paddle; print('Paddle:', paddle.__version__); print('CUDA enabled:', paddle.is_compiled_with_cuda()); print('GPU count:', paddle.device.cuda.device_count())"
```

✅ Kutilgan natija:

```
Paddle: 3.2.2
CUDA enabled: True
GPU count: 1
```

Agar True chiqsa — hammasi joyida 🔥

### 6️⃣ PaddleOCR o‘rnatish

```bash
pip install paddleocr
```

### 7️⃣ Barchasini test qilish uchun ocr_gpu_test.py ni run qilish kerak.

```bash
python ocr_gpu_test.py
```

### Yolo  !!! Alohida Muhitda bo'lishi kerak
```
pip install ultralytics
```

## 🧱 2. ARXITEKTURA (REAL WORKFLOW)

```
VIDEO
  ↓
FRAME (i)
  ↓
YOLO → [bbox_1, bbox_2, ...]  # qayerda raqam bor
  ↓
TRACKING (ID biriktirish)   # bu qaysi vagon
  ↓
CROP    # raqam bor joyni kesish
  ↓
OCR     # nima deb o‘qildi
  ↓
STORE (track_id ga bog‘lab)
  ↓
VOTING → FINAL WAGON NUMBER     # final raqam
```

## 🧩 3. TRACKING QANDAY ISHLAYDI?

Biz soddalashtirilgan, lekin ishonchli yondashuvdan boshlaymiz:

📌 Asosiy prinsip

* Har bir bbox → markaz nuqta (cx, cy)
* Oldingi frame dagi bbox’lar bilan masofa solishtiriladi
* Eng yaqin bbox → bir xil vagon
* Topilmasa → yangi vagon (new ID)

Bu SORT/DeepSORTning soddaroq varianti.

## 🧠 4. DATA STRUCTURE (ENG MUHIM)

```python
tracks = {
    1: {
        "bboxes": [...],
        "ocr_results": [...],
        "confidences": [...],
        "frames": [...],
        "last_seen": frame_idx
    },
    2: {...}
}
```

👉 HAMMA QAROR SHU STRUCTURE GA ASOSLANADI

## 🟦 REAL-TIME PIPELINE ARXITEKTURASI

```
┌─────────────┐
│ VideoReader │
└──────┬──────┘
       ↓ frame
┌─────────────┐
│ YOLO Detect │   (venv_yolo)
└──────┬──────┘
       ↓ bbox
┌─────────────┐
│ CROP (RAM)  │
└──────┬──────┘
       ↓ image
┌─────────────┐
│ OCR Engine  │   (venv_ocr)
└──────┬──────┘
       ↓ text, conf
┌─────────────┐
│ Tracker     │
└──────┬──────┘
       ↓ ID
┌─────────────┐
│ Voting      │
└──────┬──────┘
       ↓ final
┌─────────────┐
│ Overlay UI  │  ← realtime ko‘rinadi
└──────┬──────┘
       ↓
┌─────────────┐
│ Async Logger│
└─────────────┘
```

## 🧩 MULTI-VENV MUAMMOSINI REAL-TIME QANDAY HAL QILAMIZ?

#### ✅ RAM orqali FRAME MESSAGE

Biz processlar orasida faqat image + metadata uzatamiz.

**ZeroMQ / gRPC** - production bosqichida

🧱 REAL-TIME LOOP (PSEUDO-CODE)

```python
while True:
    frame = video.read()

    detections = yolo.detect(frame)

    for det in detections:
        crop = frame[y1:y2, x1:x2]

        ocr_result = ocr.process(crop)

        tracker.update(det, ocr_result)

    overlay(frame, tracker.state)

    show(frame)
```

## 🪟 REAL-TIME UI (TEXT AREA + OVERLAY)

Oynada ko‘rinadi:

* bbox
* track_id
* oxirgi o‘qilgan raqam
* confidence
* “FINAL” bo‘lsa yashil rang

Bu operator ishonchi uchun.

👉 Biz ZeroMQ’dan boshlaymiz (gRPC’ga tayyor bo‘ladigan qilib).

## 🧠 YAKUNIY ARXITEKTURA (REAL-TIME) ZeroMQ / gRPC

```
┌────────────────────┐
│ YOLO PROCESS       │   (venv_yolo)
│ - Video frame      │
│ - Detect bbox      │
│ - Tracking ID      │
│ - Crop (RAM)       │
└─────────┬──────────┘
          │  ZeroMQ (image + meta)
          ▼
┌────────────────────┐
│ OCR PROCESS        │   (venv_ocr)
│ - OCR              │
│ - Confidence       │
│ - Return result    │
└─────────┬──────────┘
          │  ZeroMQ
          ▼
┌────────────────────┐
│ YOLO PROCESS       │
│ - Voting           │
│ - Overlay UI       │
│ - Async logging    │
└────────────────────┘
```

👉 OCR natijasi o‘sha kadr ichida qaytadi
👉 Diskka yozish shart emas (faqat debug uchun)

## 🟦 1-BOSQICH — PROTOKOLNI ANIQLAYMIZ (ENG MUHIM)

Biz oddiy, lekin kengaytiriladigan message ishlatamiz.

**📦 YOLO → OCR (request)**
```json
{
  "frame_id": 123,
  "track_id": 5,
  "bbox": [120, 340, 380, 420],
  "image": "<base64 or bytes>",
  "timestamp": 1710000000.123
}
```

**📤 OCR → YOLO (response)**
```json
{
  "frame_id": 123,
  "track_id": 5,
  "text": "12345678",
  "confidence": 0.94,
  "ocr_time_ms": 18
}
```

👉 Keyin gRPC qilganda aynan shu schema protobuf’ga o‘tadi.
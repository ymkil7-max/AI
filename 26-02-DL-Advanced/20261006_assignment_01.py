"""
 2026.10.06 DeepLearningAdvaanced Assingment 01
 name   : Kil YoungMin
 desc   : 1. Load the pretrained YOLOv8n object detection model
              Select CUDA when available or load the model on the CPU
          2. Read data/YoloTest.png from the working directory
              Convert the input image to RGB with Pillow
          3. Run detection and inspect the model outputs
              Print each class ID, confidence score, and bounding box coordinates
          4. Visualize the detected objects and report elapsed time
              Save the annotated image as detected.jpg and open a preview
"""

# [프로그램 5-1] YOLOv8 모델 불러오기
import sys
import time
from datetime import datetime
# Keep Python's original print function for the local timestamped wrapper.
_orig_print = print
def print(*args, **kwargs):
    ts = datetime.now().strftime('%Y/%m/%d %H:%M:%S')
    _orig_print('[' + ts + '] ', *args, **kwargs)
"""
Ultralytics 기본 로거 포맷터(Formatter)에 타임스탬프 직접 주입
"""
import logging
from ultralytics.utils import LOGGER

# Ultralytics 전용 로거 포맷에 타임스탬프 추가
# Apply timestamps to the existing Ultralytics log handlers as well.
formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
for handler in LOGGER.handlers:
    handler.setFormatter(formatter)
print("<20261006_assignment_01.py> Starting YOLOv8 Test...")
# YOLO 설치
# pip install ultralytics
import torch
from ultralytics import YOLO
# 타이머 시작
# Start measuring elapsed time before selecting and loading the detection model.
start_time = time.time()
# 장치 선택
# Use a CUDA device when PyTorch detects one, or select the CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 사전 학습된 모델 로드 8n: 나노모델(경량)
# Load the pretrained nano detector and move its parameters to the selected device.
# The checkpoint is resolved from the working directory or by Ultralytics.
model = YOLO("yolov8n.pt").to(device)

# [프로그램 5-2] 테스트 이미지 불러오기

from PIL import Image
from pathlib import Path
# Resolve the input relative to the directory from which Python was launched.
current_dir = Path.cwd()
#parent_dir = current_dir.parent
image_path = current_dir / "data" / "YoloTest.png"
# Normalize the image mode to three RGB channels before passing it to the model.
img = Image.open(image_path).convert("RGB")

"""
#COCO 이미지 예시를 사용
from PIL import Image
from io import BytesIO
import requests

url = "http://farm9.staticflickr.com/8261/8702818172_05105ccf66_z.jpg"

resp = requests.get(url, timeout=10)
resp.raise_for_status()  # HTTP 오류면 예외
img = Image.open(BytesIO(resp.content)).convert("RGB")
"""



# Run inference on the Pillow image. Ultralytics handles resizing, input
# preprocessing, and detection postprocessing.
# [프로그램 5-3] 모델 추론 실행하기
results = model.predict(img, device=device) # device=device를 통해 GPU 사용 여부 결정

# [프로그램 5-4] 탐지 결과를 텍스트로 확인하기
# Iterate over one result per input image and one box per retained detection.
for r in results:
    for box in r.boxes:
        # Extract the predicted class index and its confidence as Python scalars.
        cls_id = int(box.cls)
        score = float(box.conf)
        # Read the top-left and bottom-right corners as image pixel coordinates.
        x1, y1, x2, y2 = box.xyxy[0].tolist()   # 경계 상자 좌표
        print(f">>> class={cls_id:2d}, score={score:.3f}, box=({x1:5.1f},{y1:5.1f})-({x2:5.1f},{y2:5.1f})")

# [프로그램 5-5] 탐지 결과를 시각화하기
# Save the overlay image in the working directory, then display the same result
# using the available image viewer.
results[0].save("detected.jpg")      # 탐지 결과 이미지 저장
results[0].show()                    # 주피터/콜랩 환경에서 시각화

# 타이머 종료 및 총 소요시간 출력
# Stop timing after loading, inference, and the save and display calls.
end_time = time.time()
print(f"Using device: {device}")
# This GPU-name query calls CUDA directly, even when the CPU was selected.
print(f"Current GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")  # 현재 사용 중인 GPU 이름 확인
print(f"Total Time executed in {end_time - start_time:.2f} seconds")
print("<20261006_assignment_01.py> End YOLOv8 Test...")
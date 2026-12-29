"""
 2026.10.06 DeepLearningAdvaanced Assignment 02
 name   : Kil YoungMin
 desc   : 1. Generate 200 synthetic grayscale images with foreground shapes
              Draw an ellipse or a rectangle on each 64 x 64 black canvas
              Reuse each binary image as its target segmentation mask
          2. Build a mini U-Net for binary pixel segmentation
              Encode the image, upsample the features, and concatenate a skip connection
              Predict one foreground probability per input pixel
          3. Train for 10 epochs with binary cross-entropy and Adam
              Use a batch size of 8 and a learning rate of 0.001
          4. Compare the input, target mask, and prediction for one training image
"""

# [프로그램 5-6] 임의의 도형 분할 데이터 생성하기
# Use the companion logging utility to prefix console messages with timestamps.
from myUtils import init_logging  
init_logging()  # print문 앞에 날짜 추가 함수

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw
import random
import time

# 간단한 도형 이미지를 생성하는 함수
# Draw one solid foreground shape on a black grayscale canvas.
def generate_shape_image(size=64):
    img = Image.new("L", (size, size), 0)  # 흑백, 배경 0
    draw = ImageDraw.Draw(img)
# Randomize the shape type, position, and horizontal and vertical extents.
    shape_type = random.choice(["circle", "square"])
    x1, y1 = random.randint(5, 25), random.randint(5, 25)
    x2, y2 = x1 + random.randint(20, 35), y1 + random.randint(20, 35)
    
    if shape_type == "circle":
        draw.ellipse((x1, y1, x2, y2), fill=255)
    else:
        draw.rectangle((x1, y1, x2, y2), fill=255)
        
# Convert pixel values 0 and 255 to a float32 binary mask containing 0 and 1.
    return np.array(img, dtype=np.float32) / 255.0

# Dataset 정의
# Generate the images once and reuse them in each training epoch.
class ShapeDataset(Dataset):
    def __init__(self, n=200):
        self.images = [generate_shape_image() for _ in range(n)]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]
        # Add a channel to the input tensor for Conv2d, while keeping the
        # target mask two-dimensional. Both contain the same binary values.
        # 입력과 정답 동일 (self-supervised segmentation)
        return torch.tensor(img).unsqueeze(0), torch.tensor(img)

print("<20261006_assignment_02.py> Starting U-Net Test...")
# Measure device setup, dataset creation, training, and plot preparation.
start_time = time.time()

# ----------------- GPU / CPU 디바이스 설정 -----------------
# Use CUDA when available and otherwise keep the model and batches on the CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"Current GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
# ------------------------------------------------------------

dataset = ShapeDataset()
# Shuffle the 200 samples and group them into 25 batches of eight per epoch.
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# [프로그램 5-7] 간단한 U-Net 모델 구성
import torch.nn as nn
import torch.nn.functional as F

# Encode spatial features, then combine high-resolution encoder features
# with upsampled features to predict a mask at the original resolution.
class UNetMini(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 인코더
        # Encode the input into eight full-resolution feature maps.
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1), nn.ReLU()
        )  # output: (B,8,64,64)
        
        # Encode the pooled feature maps at half resolution with 16 channels.
        self.enc2 = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )  # output: (B,16,32,32)
        
        # 디코더
        # Refine the 24 channels formed by combining eight skip channels
        # with 16 upsampled channels.
        self.dec1 = nn.Sequential(
            nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )  # output: (B,16,64,64)
        
        # Use a 1 x 1 convolution to produce one logit at each spatial position.
        self.final = nn.Conv2d(16, 1, 1)  # output: (B,1,64,64)
        
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        # 인코더
        x1 = self.enc1(x)               # (B,8,64,64)
        # Max pooling reduces the feature map from 64 x 64 to 32 x 32.
        x2 = self.pool(x1)              # (B,8,32,32)
        x2 = self.enc2(x2)              # (B,16,32,32)
        
        # 업샘플링 + 잔차 연결
        x3 = F.interpolate(x2, scale_factor=2, mode="bilinear", align_corners=False)  # (B,16,64,64)
        # Concatenate encoder and upsampled features along the channel axis.
        x_cat = torch.cat([x1, x3], dim=1)   # (B, 24, 64,64)
        
        # 디코더
        x4 = self.dec1(x_cat)           # (B,16,64,64)
        # Convert the logits into foreground probabilities for binary cross-entropy.
        out = torch.sigmoid(self.final(x4))  # (B,1,64,64)
        
        return out

# 모델을 GPU로 이동
# Move the model parameters to the selected device before training.
model = UNetMini().to(device)

# [프로그램 5-8] BCE 손실 함수 사용
# Compare each foreground probability with its binary target pixel.
# Adam updates the model with a learning rate of 0.001.
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# [프로그램 5-9] 학습 루프 실행하기
num_epochs = 10

# Use every training image once per epoch.
for epoch in range(num_epochs):
    total_loss = 0.0
    for images, masks in loader:
        # 배치를 GPU로 이동
        images = images.to(device)
        masks = masks.to(device)
        
        # Clear the preceding batch's gradients before computing a new update.
        optimizer.zero_grad()
        # Remove the singleton prediction channel to match the target mask shape.
        preds = model(images).squeeze(1)  # (8,64,64)
        
        loss = criterion(preds, masks)
        # Backpropagate the batch loss and apply the optimizer update.
        loss.backward()
        optimizer.step()
        
        # Report the sum of the mean losses for all batches in this epoch.
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1:3d}, Loss: {total_loss:9.4f}")

# [프로그램 5-10] 분할 결과 시각화하기
# Switch to evaluation mode and select one image from the training dataset.
model.eval()
sample_img, sample_mask = dataset[0]

# 샘플 이미지를 GPU로 전달 후 추론, 결과를 다시 CPU로 가져와 numpy 변환
# Run inference without gradients and move the probability map to the CPU.
with torch.no_grad():
    input_tensor = sample_img.unsqueeze(0).to(device)
    pred = model(input_tensor).squeeze().cpu().numpy()

# Show the input, binary target, and unthresholded prediction in one row.
plt.figure(figsize=(8,3))
plt.subplot(1,3,1); plt.imshow(sample_img.squeeze(), cmap='gray'); plt.title("Input"); plt.axis('off')
plt.subplot(1,3,2); plt.imshow(sample_mask, cmap='gray'); plt.title("Target"); plt.axis('off')
plt.subplot(1,3,3); plt.imshow(pred, cmap='gray'); plt.title("Prediction"); plt.axis('off')
end_time = time.time()
print(f"Total Time executed in {end_time - start_time:.2f} seconds")
plt.show()
print("<20261006_assignment_02.py> End U-Net Test...")
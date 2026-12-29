"""
 2026.09.29 DeepLearningAdvaanced Assignment 01
 name   : Kil YoungMin
 desc   : 1. Load and preprocess a subset of the MNIST training dataset
              Scale image pixels to [-1, 1] using tensor conversion and normalization
              Select the first 5,000 images and shuffle them in batches of 32
          2. Build a small convolutional neural network for digit classification
              Use two convolution layers, ReLU activations, and one max-pooling layer
              Flatten the feature maps and output ten class logits for digits 0 to 9
          3. Train for 10 epochs with cross-entropy and Adam (learning rate 0.001)
              Report each epoch's sum of batch losses and the elapsed training time
          4. Visualize eight predictions from a shuffled training batch
              Convert predicted class indices and images to CPU tensors for plotting
"""

# [프로그램 4-1] MNIST의 축소 버전 구성하기
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time # 시간 측정을 위한 라이브러리

# Use a local print wrapper to prefix this script's console messages
# with the current date and time.
from datetime import datetime
_orig_print = print

def print(*args, **kwargs):
    ts = datetime.now().strftime('%Y/%m/%d %H:%M:%S')
    _orig_print('[' + ts + '] ', *args, **kwargs)

#  GPU 사용 가능 여부 확인 및 장치(device) 설정
# Use CUDA when available and keep the model and its input tensors
# on the same device.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("<20260929_assignment_01.py>  Image classification using small CNN ")
# Start timing before dataset preparation so the reported time includes loading.
start_time = time.time() # 시작 시간 기록

# ToTensor scales the grayscale pixels to [0, 1] and adds a channel.
# Normalize applies (pixel - 0.5) / 0.5 to map that range to [-1, 1].
transform = transforms.Compose([
    transforms.ToTensor(), # ToTensor()를 사용하여 이미지를 텐서로 변환. 0에서 1 사이의 값으로 정규화
    transforms.Normalize((0.5,), (0.5,)) #  Normalize()를 사용하여 평균 0.5, 표준편차 0.5로 정규화
])

# Load the official training split and cache its files under the working directory.
train_dataset = datasets.MNIST(
    root='data', #  데이터를 저장할 경로 지정
    train=True, # 학습용 데이터셋을 로드
    transform=transform, # 변환(transform) 적용
    download=True # 로컬에 데이터가 없으면 다운로드
)

# Use indices 0 through 4,999 from the original training split.
# Shuffle their order for each new pass through the DataLoader.
subset = torch.utils.data.Subset(train_dataset, range(5000))  # 학습 데이터셋에서 5000개의 샘플만 사용하도록 Subset 생성
loader = DataLoader(subset, batch_size=32, shuffle=True) # DataLoader를 사용하여 데이터를 배치 단위로 로드하고, 데이터를 섞어서 학습하도록 설정

# [프로그램 4-2] CNN 모델 구성하기
import torch.nn as nn

# Convert one grayscale image channel into ten digit logits.
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Padding of one preserves spatial dimensions for each 3 x 3 convolution.
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)   # → (Batch_size, 8, 28, 28)  (batch size, feature_map_cnt, height, width)
        # A 2 x 2 pooling window with stride two halves the height and width.
        self.pool = nn.MaxPool2d(2, 2)                           # → (Batch_size, 8, 14, 14)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)  # → (Batch_size, 16, 14, 14)
        # The classifier receives 16 x 14 x 14 = 3,136 features per image.
        self.fc = nn.Linear(16 * 14 * 14, 10)                    # → (Batch_size, 10) 10개의 클래스(숫자 0~9)를 분류하기 위한 fully connected layer  

    def forward(self, x):
        # Extract features and downsample once before the second convolution.
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        # Keep the batch dimension and return raw logits for the loss function.
        x = x.view(x.size(0), -1)   # flatten the tensor to (Batch_size, 16*14*14) for the fully connected layer -> (Batch_size, 3136)
        x = self.fc(x)              # softmax는 CrossEntropyLoss에서 내부적으로 계산되므로 여기서는 생략
        return x

# 모델 생성 후 GPU로 이동
# Transfer the model parameters to the selected device before training.
model = SmallCNN().to(device)

# [프로그램 4-3] 손실 함수와 최적화 알고리즘 설정하기
# CrossEntropyLoss takes ten raw logits per image and an integer digit label.
# Adam updates the weights using a learning rate of 0.001.
criterion = nn.CrossEntropyLoss() # CrossEntropyLoss는 softmax와 Negative Log Likelihood Loss를 결합한 손실 함수로, 다중 클래스 분류 문제에서 자주 사용됨
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# [프로그램 4-4] 학습 루프 실행하기
num_epochs = 10
# Enable training mode and make one full pass over the subset per epoch.
model.train()
for epoch in range(num_epochs):
    running_loss = 0.0

    for images, labels in loader:
        # 이미지와 라벨을 GPU로 이동
        images = images.to(device)
        labels = labels.to(device)

        # Clear accumulated gradients before calculating this batch's gradients.
        optimizer.zero_grad()

        # Compute the logits and compare them with the digit labels.
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backpropagate the loss and apply one optimizer update.
        loss.backward()
        optimizer.step()

        # Add each batch's mean loss to the reported epoch total.
        running_loss += loss.item()

    print(f"Epoch {(epoch+1):02d}, Loss: {running_loss:8.4f}")

# Measure elapsed time before preparing the prediction figure.
end_time = time.time()
print(f"Using device: {device}")  # GPU 사용 시 'cuda'가 표시됨
# This GPU name lookup requires CUDA, even when the device above is CPU.
print(f"Current GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")  # 현재 사용 중인 GPU 이름 확인
print(f"Training completed in {end_time - start_time:.2f} seconds")

# [프로그램 4-5] 학습 모델 시각화하기
import matplotlib.pyplot as plt

# Switch to evaluation mode and disable gradient tracking for prediction.
model.eval()
with torch.no_grad():
    # Draw a shuffled training batch for visual inspection of predictions.
    sample_images, sample_labels = next(iter(loader))
    # 샘플 이미지를 GPU로 이동
    sample_images = sample_images.to(device)
    # Select the class index with the highest logit for each image.
    preds = model(sample_images).argmax(dim=1)
    # 결과(CPU로 복원하여 시각화)
    preds = preds.cpu()
    sample_images = sample_images.cpu()

# Show the first eight images from the batch with their predicted digits.
plt.figure(figsize=(8, 6))
for i in range(8):
    plt.subplot(2, 4, i+1)
    plt.imshow(sample_images[i].squeeze(), cmap='gray')
    plt.title(f"pred: {preds[i].item()}")
    plt.axis('off')
plt.show()
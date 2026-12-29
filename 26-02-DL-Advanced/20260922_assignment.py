"""
 2026.09.22 DeepLearningAdvaanced Assignment 01
 name   : Kil YoungMin
 desc   : 1. Generate a synthetic binary classification dataset
              Draw 200 samples with two standard-normal features each
              Assign class 1 if the sum of the features is positive, or class 0 otherwise
          2. Split the dataset into training and test subsets (8:2)
              Use 160 samples for training and 40 for testing
              Shuffle the training samples and load them in batches of 16
          3. Train a 2-4-1 feedforward neural network for 30 epochs
              Apply ReLU in the hidden layer and sigmoid at the output
              Minimize binary cross-entropy with SGD (learning rate 0.1)
          4. Evaluate the model on the held-out test set
              Predict class 1 when the probability exceeds 0.5, or class 0 otherwise
              Report the epoch loss totals and test accuracy
"""

# [프로그램 3-1] 데이터셋과 데이터로더 구성 (훈련:테스트 = 8:2 분리)
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import time
import random

# Enable timestamped logging when the companion myUtils module is available.
# An import failure leaves the default print function available.
# Deug를 위해 날짜를 출력하는 print문을 만들기 위해 myUtils.py의 init_logging() 함수를 import
try:
    from myUtils import init_logging 
    init_logging()
except ImportError:
    pass
print("<20260922_assignment.py> Binary classification with PyTorch...")
# Record the starting wall-clock time for optional runtime measurement.
start_time = time.time()
import numpy as np

# Define an optional helper that seeds Python, NumPy, and PyTorch RNGs.
# The main script uses its own PyTorch seeds for generation and splitting.
def set_seed(seed=42):
    # 1. 파이썬 내장 random 모듈 시드 고정
    random.seed(seed)
    
    # 2. Numpy 시드 고정 (현재 코드에 없더라도 확장성을 위해 추가 권장)
    np.random.seed(seed)
    
    # 3. PyTorch CPU 시드 고정
    torch.manual_seed(seed)
    
    # 4. PyTorch GPU 시드 고정
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 멀티 GPU 환경일 경우를 위해 추가
        
        # Prefer deterministic cuDNN kernels and disable benchmark-based selection.
        # LSTM/RNN 사용 시 CuDNN의 비결정론적 연산 고정
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Implement PyTorch's dataset interface so a DataLoader can batch samples
# as pairs of a two-feature tensor and an integer class label.
# 간단한 데이터셋 정의
class SimpleDataset(Dataset):
    def __init__(self):
        # Seed PyTorch before drawing 200 pairs from the standard normal distribution.
        torch.manual_seed(0)
        self.X = torch.randn(200, 2)                # 입력 데이터 (200 × 2)
        # Assign class 1 when x1 + x2 is positive and class 0 otherwise.
        # This makes x1 + x2 = 0 the true decision boundary.
        self.y = (self.X[:, 0] + self.X[:, 1] > 0).long()  # 이진 라벨 생성

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = SimpleDataset()

# 8:2 분리 (200개 중 훈련 160개, 테스트 40개)
total_size = len(dataset)
train_size = int(total_size * 0.8)   # 160
test_size = total_size - train_size  # 40

# Use a separately seeded generator to make the split indices repeatable.
train_dataset, test_dataset = random_split(dataset, [train_size, test_size],
                                           generator=torch.Generator().manual_seed(0))

# Draw training batches of 16 in a shuffled order each epoch.
# Keep the test loader ordered for possible batch-wise evaluation.
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)   # 훈련은 shuffle
test_loader  = DataLoader(test_dataset,  batch_size=16, shuffle=False)  # 테스트는 shuffle 불필요

# [프로그램 3-2] 모델, 손실 함수, 최적화 알고리즘 정의
import torch.nn as nn
import torch.optim as optim

# Map two inputs to four ReLU activations, then to a single sigmoid output.
# The output is the model's estimated probability of class 1.
model = nn.Sequential( nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid())

# GPU 사용 가능 시 cuda, 아니면 cpu 선택
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

# Keep the model parameters and training data on the same device.
model = model.to(device) # 예시 모델 생성 후 지정한 device로 이동

# Binary cross-entropy compares each probability with a float target of 0 or 1.
# SGD updates the parameters using a learning rate of 0.1.
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# [프로그램 3-3] 이진 분류 모델의 학습 루프 구현
num_epochs = 30
loss_history = []   # 모든 에포크의 loss를 수집

# Make one pass over the training subset in each epoch.
for epoch in range(num_epochs):
    epoch_loss = 0.0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device) # GPU로 이동
        y_batch = y_batch.to(device) # GPU로 이동

        # Clear accumulated gradients before computing this batch's update.
        optimizer.zero_grad()
        # Remove the single output column to match the batch of target labels.
        outputs = model(X_batch).squeeze()
        loss = criterion(outputs, y_batch.float())
        # Backpropagate the batch loss, then apply the SGD parameter update.
        loss.backward()
        optimizer.step()

        # Sum the scalar batch-mean losses for the epoch-level output.
        epoch_loss += loss.item()

    loss_history.append(epoch_loss)

# Print the 30 epoch totals in three rows with up to ten values per row.
# 10에포크마다 한 줄로 정렬 출력
group_size = 10
col_w = 7   # 각 열 너비 고정 (값 6자 + 여백 1자)

# 헤더
header = f"{'Epoch':<6}" + "".join(f"{'E'+str(i+1):>{col_w}}" for i in range(group_size))
print(header)
print("-" * len(header))

for start in range(0, len(loss_history), group_size):
    chunk = loss_history[start : start + group_size]
    end   = start + len(chunk)
    label = f"{start+1}-{end}"
    row   = f"{label:<6}" + "".join(f"{v:>{col_w}.4f}" for v in chunk)
    print(row)

# [프로그램 3-4] 테스트 세트에서 정확도 평가
# Evaluate the held-out samples with gradient tracking disabled.
# Use the test subset's indices to gather all 40 samples in one pass.
with torch.no_grad():
    X_test = test_dataset.dataset.X[test_dataset.indices].to(device) #GPU로 이동
    y_test = test_dataset.dataset.y[test_dataset.indices].to(device) #GPU로 이동
    # Assign class 1 above 0.5 and class 0 at or below 0.5.
    # Accuracy is the fraction of test labels that match the predictions.
    preds = (model(X_test).squeeze() > 0.5).long()
    accuracy = (preds == y_test).float().mean().item()
print(f"Using device: {device} <{device_name}>")
print(f"Epoch Count {num_epochs}")
print(f"Train_Size:Test_Size = {train_size}:{test_size}")
print(f"Test accuracy: {accuracy:.4f}\n")
end_time = time.time()
print(f"Total Time executed in {end_time - start_time:.2f} seconds")
print("<20260922_assignment.py> End Binary Classification Test...")
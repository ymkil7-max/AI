"""
 2026.09.29 DeepLearningAdvaanced Assignment 02
 name   : Kil YoungMin
 desc   : 1. Generate a sine-wave series with 1,000 samples
              Use the previous 20 values to predict the next value
              Build 980 sliding-window examples and shuffle them in batches of 32
          2. Build an LSTM forecaster with 16 hidden units
              Feed the last time step's LSTM output into a linear layer
              Return one scalar forecast per input window
          3. Train for 20 epochs with mean squared error and Adam
              Use a learning rate of 0.001 and report the sum of batch losses
          4. Forecast 50 successive values from an observed 20-point window
              Append each prediction to the window for the next forecast
              Plot the observed input window followed by the predicted values
"""

# [프로그램 4-6] 시계열 데이터 생성하기
import time
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

# Prefix messages printed by this script with the local date and time.
from datetime import datetime
_orig_print = print

def print(*args, **kwargs):
    ts = datetime.now().strftime('%Y/%m/%d %H:%M:%S')
    _orig_print('[' + ts + '] ', *args, **kwargs)



# Select CUDA when it is available and place the model and training tensors
# on the selected device.
# GPU 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Measure elapsed time from data generation through the end of training.
# 타이머 시작
start_time = time.time()
print("<20260929_assignment_02.py>  Time-Series Forecasting using LSTM ")
# Sample the sine function at 1,000 equally spaced points in [0, 100].
# Store the amplitudes as float32 to match the model's default dtype.
t = np.linspace(0, 100, 1000) # 1000개의 시계열 데이터 생성 0에서 100까지 균일하게 분포된 값 1000개 생성
data = np.sin(t).astype(np.float32) # sin 함수를 적용하여 시계열 데이터 생성, float32 타입으로 변환

window = 20 # 윈도우 크기 설정, 즉 LSTM이 한 번에 볼 시계열 데이터의 길이

# Pair each overlapping input window with the single observation that
# immediately follows it in the original series.
class SineDataset(Dataset):
    def __init__(self, data, window):
        self.data = data     # 시계열 데이터
        self.window = window # 윈도우 크기
    
    # Reserve one observed value after every input window, giving 980 examples.
    def __len__(self):
        return len(self.data) - self.window # 윈도우 크기만큼 뺀 길이 반환, 즉 마지막 윈도우 이후의 값은 예측할 수 없으므로 제외
    
    # Return a (window, 1) input tensor and a scalar target tensor.
    def __getitem__(self, idx):
        x = self.data[idx:idx+self.window]      # shape: (20,) 입력값   (idx) 에서  (idx + window) - 1 구간을 **슬라이싱**하여 입력 x 로 추출 [시작인덱스:끝인덱스]  시작인덱스포함, 끝인덱스 불포함   
        y = self.data[idx+self.window]          # shape: ()    window 이후의 값 (정답), 즉 20개 다음에 올 값을 예측할 값
        return torch.tensor(x).unsqueeze(1), torch.tensor(y)   # idx=0 이면 x = data[0:20], y = data[20]  -> x shape: (20, 1), y shape: ()  -> unsqueeze(1)로 차원 추가하여 (20,) -> (20, 1) 로 변환

dataset = SineDataset(data, window)
# Shuffle the order of windows between epochs while keeping the time steps
# inside each window in chronological order.
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# [프로그램 4-7] LSTM 모델 정의하기
import torch.nn as nn

# Map a batch of one-feature sequences to one predicted value per sequence.
class LSTMForecaster(nn.Module): # nn.Module을 상속받아 LSTMForecaster 클래스 정의
    def __init__(self):          # 모델 초기화 메서드. LSTMForecaster()를 호출하면 실행.
        super().__init__()       # 부모 클래스 nn.Module.__init__()를 호출하여 파라미터 등록 시스템을 활성화. 이걸 안 하면 parameters()가 아무것도 찾지 못한다.
        # Use one recurrent layer with 16 hidden units and the batch axis first.
        self.lstm = nn.LSTM(input_size=1, hidden_size=16, batch_first=True) # input_size=1: 입력 데이터의 feature 수, 
                                                                            # hidden_size=16: LSTM의 은닉 상태 크기(Cell상태크기도 16), 
                                                                            # batch_first=True: 입력 데이터의 첫 번째 차원이 배치 크기임을 나타냄
                                                                            # 즉 입력 shape: (batch, seq_len, input_size) = (32, 20, 1) => (batch, window, feature)
        self.fc = nn.Linear(16, 1)  # fully connected layer, LSTM의 마지막 은닉 상태를 받아서 최종 예측값을 출력

    # The LSTM returns a hidden output for each time step in every sequence.
    def forward(self, x):
        out, _ = self.lstm(x)            # out shape: (batch, 20, 16)
        # Extract the final time step because it summarizes all 20 inputs.
        last = out[:, -1, :]             # 마지막 시점의 은닉 상태
        y = self.fc(last)                # shape: (batch, 1)
        # Remove the singleton output dimension to match the target shape (batch_size,).
        return y.squeeze(1)

model = LSTMForecaster().to(device) # 모델을 GPU로 이동

# MSE compares each scalar forecast with its target. Adam applies the
# parameter updates using a learning rate of 0.001.
# [프로그램 4-8] 손실 함수와 최적화 알고리즘 설정하기
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# [프로그램 4-9] 학습 루프 실행하기
num_epochs = 20

# Visit all 980 training windows once per epoch, including the last partial batch.
for epoch in range(num_epochs):
    total_loss = 0.0
    for X_batch, y_batch in loader:
        # Clear the previous batch's gradients before the forward and backward passes.
        optimizer.zero_grad()
        
        # Move both tensors to the selected device. forward() squeezes the
        # output, so both the predictions and targets have shape (batch_size,).
        preds = model(X_batch.to(device)) # preds shape: (batch, 1) = (32, 1),  GPU로 이동
        loss = criterion(preds, y_batch.to(device)) # loss shape: () = scalar,  GPU로 이동
        
        # Backpropagate the batch's mean squared error and apply one Adam update.
        loss.backward()
        optimizer.step()
        
        # Sum the batch-mean losses for the reported epoch value.
        total_loss += loss.item()
    
    print(f"Epoch {(epoch+1):02d}, Loss: {total_loss:8.4f}")

# 타이머 종료 및 총 소요시간 출력
end_time = time.time()

print(f"Using device: {device}")
# This device-name query calls CUDA directly, even when CPU was selected above.
print(f"Current GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")  # 현재 사용 중인 GPU 이름 확인
print(f"Training completed in {end_time - start_time:.2f} seconds")

# [프로그램 4-10] 미래 예측 시각화하기
import matplotlib.pyplot as plt

# Switch the model to evaluation mode before generating the forecast.
model.eval()

# Use the observed samples at indices 200 through 219 as the starting window.
test_input = data[200:200+window]                 # shape: (20,)
current = torch.tensor(test_input).unsqueeze(0).unsqueeze(2).to(device) # shape: (1, 20, 1)  # unsqueeze(0)로 배치 차원 추가, unsqueeze(2)로 feature 차원 추가, GPU로 이동

preds = []

# Predict one value at a time without recording gradients.
for _ in range(50):
    with torch.no_grad():
        y_hat = model(current)                    # shape: (1,)
    preds.append(y_hat.item())
    
    # Drop the oldest time step and append the prediction so the window stays
    # 20 points long. Later forecasts therefore depend on earlier predictions.
    new_seq = torch.cat([current[:, 1:, :], y_hat.view(1, 1, 1)], dim=1)
    current = new_seq

# Plot the input at positions 0-19 and the forecast at positions 20-69.
plt.plot(range(20), test_input, label='Input Sequence')
plt.plot(range(20, 70), preds, label='Predicted')
plt.grid(True, linestyle='--', linewidth=0.5)  # 가이드 선 (점선 grid)
plt.legend()
plt.title("LSTM Time-Series Forecast")
plt.show()


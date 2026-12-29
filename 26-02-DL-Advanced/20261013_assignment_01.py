"""
 2026.10.13 DeepLearningAdvaanced Assignment 01
 name   : Kil YoungMin
 desc   : 1. Prepare English-Korean sentence pairs from the Tatoeba corpus
              Normalize the text, filter long pairs, and add five practice pairs
              Build separate vocabularies and encode fixed-length token sequences
          2. Build an LSTM encoder-decoder with Bahdanau attention
              Encode the English input and predict one Korean token per decoder step
          3. Train for 20 epochs with teacher forcing and cross-entropy
              Ignore padded targets and update the parameters using Adam
          4. Generate Korean translations with greedy decoding
              Print the fixed practice examples and five sampled training pairs
"""

import os
import re
import urllib.request
import zipfile
import time
import random
from collections import Counter
# PyTorch로 텐서를 만들고 신경망을 학습
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Enable timestamped console logging when the companion helper is importable.
try:
    from myUtils import init_logging # print문 앞에 날짜 추가 함수
    init_logging()
except ImportError:
    pass

print("<20261013_assignment_01.py> Starting Seq2Seq Test...")
start_time = time.time()

import numpy as np

# Seed Python, NumPy, and PyTorch. The CUDA branch also requests
# deterministic cuDNN behavior for recurrent operations.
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
        
        # LSTM/RNN 사용 시 CuDNN의 비결정론적 연산 고정
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# 시드 적용 (원하는 숫자로 변경 가능)
# Use seed 40 for initialization, shuffling, and teacher-forcing decisions.
set_seed(40)

# Store model parameters and input batches on the same CPU or CUDA device.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tatoeba kor-eng 데이터셋 다운로드 및 압축 해제 함수
# Reuse an extracted kor.txt file when present. Otherwise download
# and extract the archive into the working directory's data folder.
def download_tatoeba_dataset(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    txt_path = os.path.join(data_dir, "kor.txt")
    zip_path = os.path.join(data_dir, "kor-eng.zip")

    if not os.path.exists(txt_path):
        print("Tatoeba kor-eng 데이터셋 다운로드 중...")
        url = "http://www.manythings.org/anki/kor-eng.zip"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
        }
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response, open(zip_path, "wb") as out_file:
            out_file.write(response.read())

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(data_dir)
        print("다운로드 및 압축 해제 완료!")

    return txt_path

data_path = download_tatoeba_dataset()

# 모든 문장부호도 보존하고, 소문자로 변환 및 공백 제거 (문장부호도 1개의 토큰으로 취급)
# Lowercase the text and make question marks, periods, exclamation marks,
# and commas separate tokens before whitespace tokenization.
def clean_text(text):
    text = text.lower().strip() # 소문자 변환 및 앞뒤 공백 제거
    text = re.sub(r"([?.!,])", r" \1 ", text)
    text = re.sub(r'[" "]+', " ", text)
    return text.strip()

max_len = 15 # 최대 토큰 길이
# 문장 쌍 저장 리스트
pairs = []

# Tatoeba 데이터 로드
# Read the first two tab-separated fields as the English source and Korean
# target. Reserve two of the 15 slots for the sequence boundary markers.
with open(data_path, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            src_sent = clean_text(parts[0]) # 영어 문장 원본
            tgt_sent = clean_text(parts[1]) # 한국어 문장 원본
            if len(src_sent.split()) <= max_len - 2 and len(tgt_sent.split()) <= max_len - 2: # <sos>와 <eos>를 고려하여 길이 제한
                pairs.append((src_sent, tgt_sent))

# 과제 테스트용 필수 문장 추가 주입
# Append five fixed examples to training so the later practice outputs
# demonstrate decoding on sentences the model has already seen.
toy_pairs = [
    ("i love you .", "나는 너를 사랑해 ."),
    ("he is happy .", "그는 행복하다 ."),
    ("she is a student .", "그녀는 학생이다 ."),
    ("good morning .", "좋은 아침 ."),
    ("thank you .", "고마워 .")
]
for src, tgt in toy_pairs:
    pairs.append((clean_text(src), clean_text(tgt)))

print(f"총 로드된 학습 문장 쌍 개수: {len(pairs)}개")

# <unk> 방지를 위해 등장 빈도 1 이상인 모든 단어를 사전에 포함
min_freq = 1
src_counter = Counter() # 영어 단어 등장 빈도 저장소
tgt_counter = Counter() # 한국어 단어 등장 빈도 저장소


for src, tgt in pairs:
    src_counter.update(src.split())  # 영어 단어 등장 빈도 계산
    tgt_counter.update(tgt.split())  # 한국어 단어 등장 빈도 계산

# 단어 사전 구성
# 영어 사전과 한국어 사전을 따로 생성 단어를 정수 ID로 변환하기 위한 표임
# <pad>: 길이 맞춤용 빈칸, <sos>: 문장 시작, <eos>: 문장 끝
# Keep separate vocabularies while sharing IDs 0-3 for the special tokens.
src_vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
tgt_vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}

# 모든 문장을 읽으며 처음 보는 단어에 현재 사전 크기를 ID로 부여
for w, count in src_counter.items():
    if count >= min_freq:
        src_vocab[w] = len(src_vocab) # 영어단어를 숫자로 변환

for w, count in tgt_counter.items():
    if count >= min_freq:
        tgt_vocab[w] = len(tgt_vocab) # 한국어 단어를 숫자로 변환

# 한국어 ID → 단어의 역방향 사전임 예측한 ID를 사람이 읽는 단어로 복원
# Map predicted Korean token IDs back to text for the console output.
inv_tgt = {v: k for k, v in tgt_vocab.items()}
print(f"영어 어휘 사전 크기: {len(src_vocab)}, 한국어 어휘 사전 크기: {len(tgt_vocab)}")

# 토크나이저 
# 공백으로 분리된 단어를 토큰으로 취급
# Wrap the token sequence with start and end markers, pad or truncate
# it to 15 positions, and replace out-of-vocabulary tokens with <unk>.
def encode(sentence, vocab):
    tokens = ["<sos>"] + sentence.split() + ["<eos>"] # 시작은 <sos>, 끝은 <eos>로 표시 
    tokens = tokens[:max_len] + ["<pad>"] * (max_len - len(tokens)) # 최대 길이보다 짧으면 <pad>로 채움
    return torch.tensor([vocab.get(t, vocab["<unk>"]) for t in tokens]) # 사전에 없는 단어는 <unk>로 치환

# 데이터셋 클래스 정의
# Return paired English and Korean token-ID tensors for each sample.
class TranslationDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        return encode(src, src_vocab), encode(tgt, tgt_vocab)


batch_size = 64
dataset = TranslationDataset(pairs) # 데이터셋 객체 생성
# Shuffle sentence pairs for each pass and group them into batches of 64.
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True) # 데이터로더 객체 생성 (배치 단위로 데이터를 제공, 학습 시 무작위 섞기)

# Bahdanau(가산) 어텐션: 디코더의 상태를 기준으로 입력의 각 위치가 얼마나 중요한지 계산
# 기호: B=배치 크기, T=입력 길이, H=은닉 벡터 크기
# Score each encoder position using the current decoder hidden state
# and use the normalized scores to form a weighted context vector.
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        # 인코더의 각 위치 벡터를 어텐션 계산용 공간으로 변환
        self.W1 = nn.Linear(hidden_size, hidden_size)
        # 디코더의 은닉 벡터를 같은 크기의 공간으로 변환
        self.W2 = nn.Linear(hidden_size, hidden_size)
        # 결합된 H차원 벡터를 위치별 중요도 점수 1개로 변환
        self.V = nn.Linear(hidden_size, 1)

    def forward(self, decoder_hidden, encoder_outputs):
        # decoder_hidden: (B, H)
        # encoder_outputs: (B, T, H)
        # score: (B, T, 1)
        # W1(encoder_outputs): (B,T,H), W2(decoder_hidden): (B,H)
        # unsqueeze(1)로 (B,1,H)를 만들면 입력의 T개 위치에 방송(broadcast)하여 더할 수 있음
        # tanh를 거친 뒤 V를 적용하면 각 위치의 점수 (B,T,1)가 됨
        score = self.V(torch.tanh(self.W1(encoder_outputs) + self.W2(decoder_hidden).unsqueeze(1)))
        # dim=1은 입력 위치 축임 각 문장의 T개 가중치 합이 1이 되도록 softmax를 적용
        # 이 예제는 패딩 마스크가 없어 <pad> 위치도 어텐션에 포함됨
        # Normalize over all encoder positions, including padding positions.
        attn_weights = F.softmax(score, dim=1) # (B, T, 1)
        # 각 입력 벡터에 가중치를 곱한 뒤 위치 축으로 합산
        # 예: 가중치가 [0.7, 0.2, 0.1]이면 context = 0.7*h1 + 0.2*h2 + 0.1*h3
        context = (attn_weights * encoder_outputs).sum(dim=1) # (B, H)
        return context, attn_weights

# 인코더는 영어 문장을 읽고 각 위치의 특징과 마지막 LSTM 상태를 생성
# B=배치 크기, T=문장 길이, E=임베딩 크기, H=은닉 크기, V=한국어 사전 크기
# Read the 15 source positions with a single-layer LSTM and keep both
# the per-position outputs and the final recurrent state.
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        # 단어 ID 하나를 학습 가능한 E차원 벡터로 변환
        self.embed = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        # 과적합 방지를 위해 드롭아웃 적용
        self.dropout = nn.Dropout(0.2)
        # LSTM은 입력 시퀀스를 읽고 각 위치의 특징 벡터와 마지막 상태를 반환
        # batch_first=True이므로 입력 순서는 (배치, 시간, 특징)임
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)

    def forward(self, x):
        # x: (B, T)
        # (B,T)의 정수 ID를 (B,T,E)의 실수 벡터로 변환
        x = self.dropout(self.embed(x)) # (B, T, E)
        # LSTM에 입력하면 각 위치의 특징 벡터와 마지막 상태를 반환
        # outputs는 모든 위치의 은닉 상태임 h와 c는 마지막 은닉 상태와 셀 상태임
        # 현재 단층·단방향 LSTM에서 h, c의 크기는 각각 (1,B,H)임
        # 입력 전체를 처리하므로 여기서 마지막 상태에는 뒤쪽 <pad> 처리도 반영됨        
        outputs, (h, c) = self.lstm(x)   # outputs: (B, T, H)
        return outputs, (h, c)

    
# 디코더는 토큰 하나와 어텐션 문맥을 받아 다음 한국어 토큰을 예측합니다
# B=배치 크기, T=문장 길이, E=임베딩 크기, H=은닉 크기, V=한국어 사전 크기
# Predict the next Korean token from its previous-token embedding,
# the attention context, and the decoder's recurrent state.
class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, attention):
        super().__init__()
        # 단어 ID 하나를 학습 가능한 E차원 벡터로 변환
        self.embed = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        # 과적합 방지를 위해 드롭아웃 적용
        self.dropout = nn.Dropout(0.2)
        # 임베딩 E차원과 문맥 H차원을 이어 붙이므로 입력 특징 크기는 E+H임
        self.lstm = nn.LSTM(embed_size + hidden_size, hidden_size, batch_first=True)
        # Bahdanau 어텐션 모듈
        self.attn = attention
        # LSTM의 H차원 출력을 한국어 사전의 V개 점수로 변환
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden, cell, encoder_outputs):
        # x: (B,) 단일 토큰
        # 토큰 ID (B,) → 임베딩 (B,E) → 시간 축을 추가한 (B,1,E)
        # 한 번의 호출에서 시간 단계 하나만 처리
        # 드롭아웃 적용
        x = self.dropout(self.embed(x)).unsqueeze(1)
        # 디코더 현재 은닉 상태
        # hidden[-1]은 마지막 층의 은닉 상태임 (1,B,H)에서 (B,H)를 추출
        decoder_hidden = hidden[-1]  # (B,H)

        # 어텐션 계산
        # 직전 디코더 상태를 질의로 사용하여 입력 문장에서 참고할 정보를 수집
        # 첫 단계에서는 인코더의 마지막 은닉 상태를 사용 _는 사용하지 않는 어텐션 가중치임        
        context, _ = self.attn(decoder_hidden, encoder_outputs)  # (B,H)
        #  문맥 (B,H)에 시간 축을 추가하여 임베딩과 결합
        context = context.unsqueeze(1) # (B,1,H)

        # LSTM 입력 결합
        # dim=2는 특징 축임, 임베딩 (B,1,E) + 문맥 (B,1,H) → (B,1,E+H)
        # Join the 256-dimensional embedding and 512-dimensional context
        # before passing the single time step to the decoder LSTM.
        lstm_input = torch.cat([x, context], dim=2) # (B,1,E+H)

        # 이전 hidden, cell을 받아 한 단계 진행하고 갱신된 h, c를 반환
        # outputs: (B,1,H), h: (1,B,H), c: (1,B,H) 
        outputs, (h, c) = self.lstm(lstm_input, (hidden, cell)) # outputs: (B,1,H)
        # squeeze(1)은 크기가 1인 시간 축만 제거: (B,1,H) → (B,H)
        # logits는 확률 변환 전의 V개 점수이며, CrossEntropyLoss에 그대로 전달        
        logits = self.fc(outputs.squeeze(1)) # (B,V)
        return logits, (h, c)
    
# 인코더와 디코더를 연결한 전체 번역 모델임
# Use the encoder's last hidden and cell states to start decoding.
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        # 영어 문장을 한 번 인코딩하고, 마지막 h와 c로 디코더를 초기화
        encoder_outputs, (h, c) = self.encoder(src)
        # 아래 주석은 배치 크기를 확인하는 용도로 남겨둠 , 별도로 사용않함
        # batch_size = src.size(0)

        # 여기서 T는 정답 문장의 길이임 이 예제에서는 입력·정답 모두 길이 15임
        T = tgt.size(1) 
        # 디코더의 출력 logits를 저장할 리스트
        outputs = []
        # 모든 문장의 첫 토큰 <sos>를 선택 크기는 (B,)임
        token = tgt[:, 0]
        
        # <sos> 다음부터 마지막 위치까지 총 T-1번 예측
        for t in range(1, T):
            # 디코더에 현재 토큰과 이전 hidden, cell, 인코더 출력을 전달하여 다음 토큰 예측
            logits, (h, c) = self.decoder(token, h, c, encoder_outputs)
            # (B,V)에 시간 축을 추가한 (B,1,V)를 리스트에 저장
            outputs.append(logits.unsqueeze(1))
            # teacher forcing 여부 결정
            # teacher forcing: 정답 토큰을 다음 입력으로 사용
            # teacher forcing 비율은 0.5로 설정하여 무작위로 결정
            # is_teacher가 True이면 정답 토큰을 사용하고, False이면 모델이 예측한 토큰을 사용
            # teacher forcing을 사용하면 학습이 빨라지지만, 테스트 시에는 정답 토큰이 없으므로 모델이 예측한 토큰을 사용해야 함 
            # Draw one teacher-forcing decision per time step for the whole
            # batch. Feed the target token with probability 0.5 during training.
            is_teacher = random.random() < teacher_forcing_ratio
            # 모델이 예측한 토큰은 logits에서 argmax를 통해 선택
            top1 = logits.argmax(dim=1)
            # teacher forcing 여부에 따라 다음 입력 토큰 결정
            # teacher forcing이 True이면 정답 토큰을 사용하고, False이면 모델이 예측한 토큰을 사용
            token = tgt[:, t] if is_teacher else top1
        
        # 시간 축으로 이어 붙여 (B,T-1,V)를 반환 각 위치에는 다음 토큰의 점수가 있음
        # Stack the 14 generated steps into a (batch, time, vocabulary) tensor.
        return torch.cat(outputs, dim=1) # (B, T-1, V)

# 단어 하나를 표현하는 벡터의 차원 E=256임
embed_size = 256
# LSTM 상태와 어텐션 문맥의 차원 H=512임
hidden_size = 512


# 같은 은닉 크기를 사용하여 어텐션, 인코더, 디코더를 구성하고 전체 모델로 연결
attention = BahdanauAttention(hidden_size)
encoder = Encoder(len(src_vocab), embed_size, hidden_size)
decoder = Decoder(len(tgt_vocab), embed_size, hidden_size, attention)
model = Seq2Seq(encoder, decoder).to(device)

# 정답 토큰의 점수가 높아지도록 교차 엔트로피 손실을 최소화
# <pad> 정답은 손실에서 제외 <eos>는 학습 대상임
# 손실에서 패딩을 제외하는 것과 어텐션에서 패딩을 가리는 것은 별개의 처리임
# Ignore padding in the target loss while still training the end token.
criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab["<pad>"])
# Adam이 모델의 모든 학습 가능한 파라미터를 학습률 0.001로 갱신
# Apply Adam to the encoder, decoder, and attention parameters together.
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 전체 학습 데이터를 20회 반복하여 학습
num_epochs = 20 

# 모델을 학습 모드로 전환
# 모델 학습 시에는 드롭아웃이 적용되고, 평가 시에는 드롭아웃이 적용되지 않도록 함
model.train() 
for epoch in range(num_epochs):
    # 현재 epoch의 배치별 손실을 합산할 변수임
    total_loss = 0.0
    # 영어와 한국어 ID 텐서 배치를 불러오기 각각 (B, T)임 (T=15)
    for src, tgt in loader: 
        src = src.to(device) # 영어 문장 ID 배치를 GPU/CPU로 이동
        tgt = tgt.to(device) # 한국어 문장 ID 배치를 GPU/CPU로 이동

        # 이전 배치의 기울기를 초기화 PyTorch의 기울기는 기본적으로 누적되기 때문
        optimizer.zero_grad()

        # 정답을 입력으로 쓰는 teacher forcing으로 (B, T-1, V) 의 예측 점수를 획득 (T = 15)
        logits = model(src, tgt, teacher_forcing_ratio=0.5)

        # 모든 배치·시간 위치를 펼쳐 토큰 분류 문제로 계산
        # 예측 점수 : (B, T-1, V) → reshape → (B*(T-1), V)   (T=15)
        # 정답 토큰 : (B, T-1) → reshape → (B*(T-1),)
        # CrossEntropyLoss는 (B*(T-1), V)와 (B*(T-1),)를 비교하여 손실을 계산
        # tgt[:,1:]은 <sos>를 제외한 다음 토큰 정답이며 예측 위치와 일치
        # Align the 14 decoder steps with target positions after <sos>, then
        # flatten the batch and time axes for cross-entropy.
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt[:, 1:].reshape(-1),
        )

        # 손실에서 각 파라미터로 역전파하여 기울기를 계산
        loss.backward()
        # 계산된 기울기를 이용해 파라미터를 갱신
        optimizer.step()

        # loss.item()은 스칼라 텐서를 Python 숫자로 추출
        total_loss += loss.item()
    
    # total_loss는 배치별 평균 손실의 합임 전체 토큰에 대한 평균은 아님
    # 배치별 평균 손실의 합을 배치 개수로 나누어 평균 손실 계산
    # Average the batch losses equally to produce the reported epoch loss.
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1:02d}/{num_epochs}: Average Loss = {avg_loss:.4f}")

# 추론에서는 정답 문장 없이 이전에 예측한 토큰을 입력으로 사용
# 현재 코드는 eval()/no_grad()를 사용하지 않으므로 추론 시에도 연산 그래프가 만들어짐
# 실용적인 추론 코드에서는 model.eval()과 torch.no_grad() 사용을 권장
# The implementation below uses eval mode and disables gradient tracking
# during translation.
def translate(sentence):
    # 모델을 평가 모드로 전환
    # 평가 모드에서는 드롭아웃이 적용되지 않음
    model.eval()
    with torch.no_grad(): # 평가 시에는 기울기 계산을 하지 않음
        # 입력 문장을 정리하고 토큰화하여 ID 텐서로 변환
        sentence = clean_text(sentence)
        # 영어 문장 (T, )에 배치 축을 추가하여 (1,T)로 생성 (T=15)
        # encode 함수는 <sos>와 <eos>를 추가하고 <pad>로 길이를 맞춤
        # GPU/CPU로 이동
        src = encode(sentence, src_vocab).unsqueeze(0).to(device)
        # 입력 특징을 구하고 인코더의 마지막 상태로 디코더를 초기화
        encoder_outputs, (h, c) = encoder(src)

        # 첫 입력은 한국어 문장 시작 토큰 <sos> 하나임 크기는 (1,)임
        # 첫 번째 토큰은 항상 <sos>로 시작하며, 이후에는 모델이 예측한 토큰을 사용
        token = torch.tensor([tgt_vocab["<sos>"]], device=device)
        # 최대 길이까지 반복하여 번역을 생성
        result = []

        # 최대 길이까지 반복하여 번역을 생성
        # 종료 토큰이 나오지 않아도 최대 max_len단계까지만 생성 (max_len=15)
        # Feed the highest-scoring token back into the decoder until it predicts
        # <eos> or reaches the 15-step limit.
        for _ in range(max_len):
            # 현재 토큰과 상태로 다음 토큰 점수를 계산하고 LSTM 상태를 갱신
            logits, (h, c) = decoder(token, h, c, encoder_outputs)

            # V개 점수 중 가장 큰 점수의 토큰 ID를 선택하는 탐욕적(greedy) 생성임
            # 학습 때와 달리 이 예측 ID 자체를 다음 단계 입력으로 사용            
            token = logits.argmax(dim=1)
            # 예측한 토큰 ID를 한국어 단어로 변환
            # inv_tgt는 ID → 단어의 역방향 사전임
            # 사전에 없는 ID는 <unk>로 치환
            word = inv_tgt.get(token.item(), "<unk>")

            # <eos>를 예측하면 번역을 종료하며 종료 토큰 자체는 결과에 넣지 않음
            if word == "<eos>":
                break
            # 생성한 단어를 순서대로 수집 이 예제는 <pad>/<sos>가 예측되면 그대로 추가
            result.append(word)
    # 단어들을 공백으로 이어 붙여 번역 문자열을 반환
    return " ".join(result)


print("--- Translation Test ---")
# 테스트 문장
test_sentences = [
    "I love you .",
    "He is happy .",
    "She is a student .",
    "Good morning .",
    "Thank you ."
]

# 테스트 문장에 대한 번역 결과 출력
for s in test_sentences:
    print(f"Input : {s}")
    print(f"Output: {translate(s)}\n")

print("--- 실제 학습 데이터셋 내 문장 무작위 테스트 ---")
# 실제 학습 데이터셋 내 문장 무작위 테스트
# Sample five training pairs for a qualitative reference comparison.
for src, tgt in random.sample(pairs, 5):
    print(f"입력 (EN) : {src}")
    print(f"정답 (KO) : {tgt}")
    print(f"예측 (KO) : {translate(src)}\n")

print(f"Using device: {device}")
# This GPU-name query calls CUDA unconditionally after translation.
print(f"Current GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")  # 현재 사용 중인 GPU 이름 확인
end_time = time.time()
print(f"Total Time executed in {end_time - start_time:.2f} seconds")
print("<20261013_assignment_01.py> End Seq2Seq Test...")
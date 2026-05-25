# 항공편 지연 여부 분류 프로젝트

Time Series 데이터를 활용한  
데이터 전처리 · 지도학습 · 성능평가 비교 프로젝트

---

## 프로그램 개요 <div align="right">[< back](https://github.com/ymkil7-max/AI)</div>

본 프로젝트는 항공편 지연 여부(Delay)를 예측하기 위한 머신러닝 분류 실험이다.

동일한 데이터셋에 대해:

- 최소 전처리
- 전체 전처리(sin/cos + One-Hot + 표준화)

를 각각 적용한 뒤,

- Logistic Regression
- RandomForestClassifier

모델의 성능 및 시간 비용을 비교하였다.

---

# 프로젝트 목표

전처리가 머신러닝 성능에 얼마나 영향을 미치는지 비교 분석한다.

특히:

- 선형 모델(Logistic Regression)
- 트리 기반 모델(RandomForest)

에서 전처리 효과 차이를 분석하는 것이 핵심 목표이다.

---

# 데이터셋 정보

## 데이터 출처

- OpenML airlines dataset (ID 1169)
- Data Expo Competition 2009 기반

## 실제 사용 파일

```text
airlines_raw.csv
```

## 데이터 규모

| 항목 | 값 |
|---|---|
| 행 수 | 539,383 |
| 열 수 | 8 |
| 항공사 수 | 18 |
| 출발 공항 수 | 293 |
| 도착 공항 수 | 293 |
| 결측치 | 0 |
| 지연 비율 | 44.54% |

---

# 사용 변수

| 필드 | 의미 |
|---|---|
| Airline | 항공사 코드 |
| Flight | 항공편 번호 |
| AirportFrom | 출발 공항 |
| AirportTo | 도착 공항 |
| DayOfWeek | 요일 |
| Time | 하루 기준 누적 분 |
| Length | 비행 시간 |
| Delay | 지연 여부 (Target) |

---

# Time 변수 해석

Time은 HHMM 형식이 아닌  
"하루 시작부터 지난 분(minute)" 값이다.

예시:

| 값 | 시간 |
|---|---|
| 15 | 00:15 |
| 75 | 01:15 |
| 1439 | 23:59 |

---

# 왜 sin/cos 변환을 사용하는가?

시간 데이터는 순환(circular) 특성을 가진다.

예를 들어:

- 23:59
- 00:01

은 실제로 매우 가까운 시간이다.

하지만 숫자로 표현하면 차이가 매우 크게 나타난다.

이를 해결하기 위해:

```python
sin(Time)
cos(Time)
```

변환을 적용하여 시간을 원형 데이터로 표현하였다.

---

# 전처리 비교 구조

## 1. 최소 전처리

- Ordinal Encoding
- 원본 수치형 유지
- Time 원본 사용

목적:

> 전처리가 거의 없는 baseline 성능 측정

---

## 2. 전체 전처리

- Time → sin/cos 변환
- One-Hot Encoding
- 중앙값 보간
- Standard Scaling

목적:

> 전처리의 성능 향상 효과 확인

---

# 실험 모델 구성

| 모델 | 전처리 |
|---|---|
| Logistic Regression | 최소 전처리 |
| Logistic with sin/cos | 전체 전처리 |
| RandomForest | 최소 전처리 |
| RandomForest with sin/cos | 전체 전처리 |

---

# 평가 지표

사용한 성능 평가 지표:

- Accuracy
- Precision
- Recall
- F1-Score
- Train Time
- Predict Time
- GridSearch Time

---

# 성능 비교 결과

## Accuracy / F1-Score

| 모델 | Accuracy | F1-Score |
|---|---|---|
| Logistic | 57.97% | 55.04% |
| Logistic with sincos | 63.89% | 60.51% |
| RandomForest | 64.28% | 59.26% |
| RandomForest with sincos | 64.16% | 59.09% |

---

# 핵심 결과

## 최고 Accuracy

```text
RandomForest = 64.28%
```

## 최고 F1-Score

```text
Logistic with sincos = 60.51%
```

---

# 시간 비용 비교

| 모델 | Train | GridSearch |
|---|---|---|
| Logistic | 0.40s | - |
| Logistic with sincos | 0.38s | - |
| RandomForest | 1.07s | 29.15s |
| RandomForest with sincos | 4.73s | 156.31s |

---

# 결과 해석

## Logistic Regression

- sin/cos 변환 효과가 매우 큼
- Accuracy +5.93pt
- F1 +5.47pt

즉:

> 선형 모델은 데이터 표현 방식의 영향을 크게 받는다.

---

## RandomForest

- 기본 성능이 가장 높음
- 추가 전처리 효과는 거의 없음
- GridSearch 시간은 크게 증가

즉:

> 트리 모델은 변수 표현 변화에 상대적으로 덜 민감하다.

---

# Feature Importance 분석

## Logistic Regression

중요 변수:

- is_weekend
- DayOfWeek
- Airline
- Airport 정보

특정 공항 및 항공사 영향이 크게 나타났다.

---

## RandomForest

중요 변수:

- Airline
- Time
- Flight
- Length

원본 변수만으로도 충분한 분할 기준이 형성되었다.

---

# 최종 결론

## 핵심 결론

1. 전처리는 모든 모델에 동일하게 효과적이지 않았다.
2. Logistic Regression에서는 전처리 효과가 매우 컸다.
3. RandomForest는 기본 성능이 가장 높았지만 추가 전처리 효과는 제한적이었다.
4. 전처리는 모델 특성을 고려하여 선택해야 한다.

---

# 추천 모델

| 목적 | 추천 모델 |
|---|---|
| Accuracy 우선 | RandomForest |
| F1 균형 우선 | Logistic with sincos |

---

# 후속 개선 아이디어

- 월/계절 정보 추가
- 공항 혼잡도 변수 추가
- 실제 기상 데이터 결합
- 딥러닝 기반 시계열 모델 비교

---

# 사용 기술

- Python
- pandas
- scikit-learn
- matplotlib
- OpenML

---

# GitHub Repository

[GitHub 저장소 바로가기](https://github.com/ymkil7-max/AI)

---
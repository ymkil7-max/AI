# 📄   K-Means 기반 최적 군집 수(K) 탐색 및 분석 보고서

## 프로그램 개요 <div align="right">[< back](https://github.com/ymkil7-max/AI)</div>
   
K-Means 기반 최적 군집 수(K) 탐색 

---

## 1. 연구 목적

본 프로젝트는 **K-Means Clustering**을 활용하여 데이터의 최적 군집 개수 **K**를 자동 탐색하는 것을 목표로 한다.

단순히 사용자가 K를 직접 지정하는 방식의 한계를 보완하기 위해 다음 세 가지 평가 기준을 함께 고려하였다.

- Silhouette Score
- Silhouette Gain
- SSE 변화량 기반 Elbow Score

이를 통해 군집 품질과 군집 수 증가에 따른 개선 효과를 종합적으로 판단하였다.

---

## 2. 연구 환경 및 실행 시간

| 항목 | 내용 |
|---|---|
| CPU | Intel i7-2620H |
| Memory | 32GB |
| OS | Windows 11 Pro |
| GPU 사용 여부 | 미사용 |
| 실행 시간 | 3.0336초 |

---

## 3. 데이터 전처리 및 분석 과정

분석 과정은 다음 순서로 진행하였다.

1. 숫자형 컬럼만 선택
2. `id` 컬럼 제거
3. 결측치 제거 및 평균값 보정
4. `StandardScaler`를 이용한 데이터 정규화
5. K=2부터 K=10까지 K-Means 반복 수행
6. 각 K에 대해 평가 지표 계산

계산한 평가 지표는 다음과 같다.

- Silhouette Score
- SSE(Inertia)
- Silhouette Gain
- Elbow Score

---

## 4. 평가 기준

최종 평가는 세 가지 점수를 정규화한 뒤 가중합 방식으로 계산하였다.

```text
Final Score = (0.5 × Silhouette Score Norm)
            + (0.2 × Silhouette Gain Norm)
            + (0.3 × Elbow Score Norm)
```

### 평가 기준별 의미

| 평가 기준 | 의미 |
|---|---|
| Silhouette Score | 군집 내부 응집도와 군집 간 분리도를 평가 |
| Silhouette Gain | K 증가에 따른 실루엣 점수 개선 정도 평가 |
| Elbow Score | SSE 감소 효율을 기반으로 적절한 K 탐색 |
| Final Score | 세 기준을 종합한 최종 평가 점수 |

---

## 5. 분석 결과

실험 결과, Silhouette Score는 **K=2**에서 가장 높은 값인 **0.3434**를 기록하였다.

하지만 SSE 감소 효율과 Elbow Point를 함께 고려한 종합 평가에서는 **K=3**이 가장 균형 잡힌 군집 구조로 판단되었다.

최종 평가 점수는 **K=3**에서 **0.7299**로 가장 높게 나타났다.

| 항목 | 결과 |
|---|---|
| 최고 Silhouette Score | K=2, 0.3434 |
| 최종 선택 K | K=3 |
| K=3 Final Score | 0.7299 |

---

## 6. 시각화 결과

PCA 기반 2차원 시각화 결과, 데이터는 **3개의 주요 군집**으로 비교적 명확하게 분리되었다.

군집 간 경계가 유지되었으며, 일부 외곽 데이터는 이상치(outlier) 형태로 확인되었다.

이는 **K=3**이 데이터 구조를 안정적으로 설명하는 군집 수임을 의미한다.

### 포함 이미지

<p align="center">
  <img src="images/kmeans_result_01.png" width="700">
</p>

<p align="center"><b>그림 1. K-Means 분석 결과 시각화</b></p>

<p align="center">
  <img src="images/kmeans_result_02.png" width="700">
</p>

<p align="center"><b>그림 2. K-Means 분석 결과 시각화</b></p>

---

## 7. 최종 결론

본 실험에서는 군집 품질, 군집 개선 효과, SSE 감소 효율을 함께 고려하는 개선된 K-Means 평가 방식을 적용하였다.

그 결과 최적 군집 수는 **K=3**으로 결정되었다.

따라서 K=3은 본 데이터 구조를 가장 효율적으로 설명하는 군집 개수라고 판단할 수 있다.

---

## 8. 핵심 요약

| 구분 | 내용 |
|---|---|
| 분석 기법 | K-Means Clustering |
| 최적 K | 3 |
| 주요 평가 지표 | Silhouette Score, Silhouette Gain, Elbow Score |
| 최종 판단 기준 | 정규화된 가중합 Final Score |
| 결론 | K=3이 가장 균형 잡힌 군집 구조 |

---

## 9. 사용 기술

- Python
- pandas
- scikit-learn
- matplotlib
- K-Means Clustering
- PCA Visualization

---

## 10. GitHub 저장소

[GitHub 저장소 바로가기](https://github.com/ymkil7-max/AI)

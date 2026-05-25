'''
12.1 K-means.py
과제 : K_value를 변경하고
실루엣 점수, SSE를 분석하여 최적의 k값 찾기
아래는 실루엣 점수 + 실루엣 증감량 + SSE 변화량(Elbow) 을 모두 고려해서 최적 K를 자동 선택
'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


# ============================================================
# 0. 데이터 준비
# ============================================================

base_dir = Path(__file__).resolve().parent
file_path = base_dir / "11 weeks" / "11_data.csv"

df = pd.read_csv(file_path)


# ============================================================
# 0.  실행 시간 측정 시작
# ============================================================

start_time = time.time()

# ============================================================
# 1. 데이터 전처리
# ============================================================

# 숫자형 컬럼만 사용
X = df.select_dtypes(include=[np.number])

# id 컬럼 제거
if 'id' in X.columns:
    X = X.drop(columns=['id'])

# 전체 결측 컬럼 제거
X = X.dropna(axis=1, how='all')

# 남은 결측치는 평균값으로 대체
X = X.fillna(X.mean())


# ============================================================
# 2. 데이터 정규화
# ============================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ============================================================
# 3. K별 K-Means 평가
# ============================================================

k_list = list(range(2, 11))

silhouette_scores = []
sse_scores = []

for k in k_list:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, labels)
    sse = kmeans.inertia_

    silhouette_scores.append(sil_score)
    sse_scores.append(sse)


silhouette_scores = np.array(silhouette_scores)
sse_scores = np.array(sse_scores)


# ============================================================
# 4. 실루엣 점수 감소량 계산
# 이전 K가 현재 K보다 얼마나 좋았는지 계산
# ============================================================

silhouette_gain = np.zeros(len(k_list))

for i in range(1, len(k_list)):
    silhouette_gain[i-1] = silhouette_scores[i-1] - silhouette_scores[i]

# 감소한 경우는 0 처리
silhouette_gain = np.maximum(silhouette_gain, 0)


# ============================================================
# 5. SSE 감소량 계산
# 현재 K에서 K+1에서  SSE의 감소량 계산
# ============================================================

sse_drop = np.zeros(len(k_list))
sse_drop_ratio = np.zeros(len(k_list))

for i in range(1, len(k_list)):
    sse_drop[i] = sse_scores[i - 1] - sse_scores[i]
    sse_drop_ratio[i] = sse_drop[i] / sse_scores[i - 1]


# ============================================================
# 6. SSE 변화량 기반 Elbow Score 계산
# SSE 감소폭이 급격히 줄어들기 직전 K에 점수 부여
# ============================================================

elbow_scores = np.zeros(len(k_list))

for i in range(2, len(k_list)):
    previous_drop = sse_drop[i - 1]
    current_drop = sse_drop[i]

    if previous_drop != 0:
        reduction_ratio = (previous_drop - current_drop) / previous_drop

        # 감소폭이 급격히 줄어든 경우,
        # 그 직전 K가 Elbow 후보
        elbow_scores[i - 1] = reduction_ratio

elbow_scores = np.maximum(elbow_scores, 0)


# ============================================================
# 7. 정규화 함수
# ============================================================

def normalize(arr):
    arr = np.array(arr)

    if arr.max() == arr.min():
        return np.zeros(len(arr))

    return (arr - arr.min()) / (arr.max() - arr.min())


silhouette_norm = normalize(silhouette_scores)
#print("silhouette_norm")
#print(silhouette_norm)
silhouette_gain_norm = normalize(silhouette_gain)
#print("silhouette_gain")
#print(silhouette_gain)
#print("silhouette_gain_norm")
#print(silhouette_gain_norm)
elbow_norm = normalize(elbow_scores)


# ============================================================
# 8. 최종 평가 점수 계산
# 실루엣 점수 50%
# 실루엣 증가량 20%
# SSE 변화량 30%
# ============================================================

silhouette_weight = 0.5
silhouette_gain_weight = 0.2
elbow_weight = 0.3

final_scores = (
    silhouette_weight * silhouette_norm +
    silhouette_gain_weight * silhouette_gain_norm +
    elbow_weight * elbow_norm
)


# ============================================================
# 9. 최적 K 선택
# ============================================================

best_index = np.argmax(final_scores)

best_k = k_list[best_index]
best_silhouette = silhouette_scores[best_index]
best_sse = sse_scores[best_index]




# ============================================================
# 10. 결과표 출력
# ============================================================

result_df = pd.DataFrame({
    "K": k_list,
    "Silhouette Score": silhouette_scores,
    "Silhouette Gain": silhouette_gain,
    "SSE": sse_scores,
    "SSE Drop": sse_drop,
    "SSE Drop Ratio": sse_drop_ratio,
    "Elbow Score": elbow_scores,
    "Final Score": final_scores
})

print("-" * 100)
print("K-Means 최적 K 탐색 결과")
print("-" * 100)
print(result_df.to_string(index=False))
print("-" * 100)

print(f"최적 K값: {best_k}")
print(f"실루엣 점수: {best_silhouette:.4f}")
print(f"SSE: {best_sse:.4f}")
print(f"최종 평가 점수: {final_scores[best_index]:.4f}")
print("-" * 100)


# ============================================================
# 11. 평가 그래프 1: 실루엣 점수
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(k_list, silhouette_scores, marker='o', linewidth=2)
plt.axvline(x=best_k, linestyle='--', label=f'Best K = {best_k}')

plt.title("Silhouette Score by K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(k_list)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 12. 평가 그래프 2: SSE
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(k_list, sse_scores, marker='o', linewidth=2)
plt.axvline(x=best_k, linestyle='--', label=f'Best K = {best_k}')

plt.title("SSE / Inertia by K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("SSE / Inertia")
plt.xticks(k_list)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 13. 평가 그래프 3: 최종 점수
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(k_list, final_scores, marker='o', linewidth=2)
plt.axvline(x=best_k, linestyle='--', label=f'Best K = {best_k}')

plt.title("Final Score by K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Final Score")
plt.xticks(k_list)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 14. 최적 K로 최종 K-Means 수행
# ============================================================

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

final_labels = final_kmeans.fit_predict(X_scaled)


# ============================================================
# 15. PCA 2차원 시각화
# ============================================================

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=final_labels,
    cmap='viridis',
    s=30,
    edgecolor='k'
)

plt.title(
    f'Optimized K-Means Clustering Result (K={best_k})',
    fontsize=14,
    fontweight='bold'
)

plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')

plt.grid(visible=True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()


# ============================================================
# 16. 최종 요약
# ============================================================

print("\n최종 분석 요약")
print("-" * 100)
print(f"선택된 최적 K값은 {best_k}입니다.")
print("이 값은 다음 세 가지 요소를 함께 고려하여 결정되었습니다.")
print("1. 실루엣 점수 자체가 높은가")
print("2. K값이 증가 했을때 실루엣 점수가 의미있게 감소하는가")
print("3. SSE 감소폭이 급격히 줄어드는 Elbow 지점인가")
print("-" * 100)
# ============================================================
# 17 실행 시간 측정 종료
# ============================================================

end_time = time.time()

execution_time = end_time - start_time

print("\n실행 시간")
print("-" * 100)
print(f"총 실행 시간: {execution_time:.4f}초")
print("-" * 100)
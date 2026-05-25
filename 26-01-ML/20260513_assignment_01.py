"""
11주 assignment_01
형상추출
PCA 누적 설명분산비를 분석해서 자동으로 가장 적절한 차원 수를 선택하고,
선택된 차원으로 차원축소한 결과를 출력합니다.
기준은 실무에서 많이 쓰는 누적 정보 보존율 95% 이상입니다.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathlib import Path

# ============================================================
# 1. 데이터 준비 및 전처리
# ============================================================

#df = pd.read_csv(r"D:\My_project\11 weeks\data.csv")

base_dir = Path(__file__).resolve().parent       # from source file path
file_path = base_dir / "11 weeks"
file_path = file_path / "11_data.csv"
df = pd.read_csv(file_path)

df = df.drop(labels=['id', 'Unnamed: 32'], axis=1, errors='ignore')
df['target'] = df['diagnosis'].map({'B': 0, 'M': 1})
X = df.drop(labels=['diagnosis', 'target'], axis=1, errors='ignore')
y = df['target']


# ============================================================
# 2. 스케일링
# ============================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ============================================================
# 3. 전체 PCA 실행 후 누적 설명분산비 분석
# ============================================================

pca_full = PCA()
pca_full.fit(X_scaled)

variance_ratio = pca_full.explained_variance_ratio_
cumulative_variance = np.cumsum(variance_ratio)


# ============================================================
# 4. 가장 좋은 차원 수 자동 선택
# 기준: 누적 정보 보존율 95% 이상
# ============================================================

target_variance = 0.95

best_n_components = np.argmax(cumulative_variance >= target_variance) + 1

print("\n📌 PCA 차원축소 분석 결과")
print("-" * 60)
print(f"원본 피처 개수: {X.shape[1]}개")
print(f"목표 정보 보존율: {target_variance:.0%}")
print(f"선택된 최적 차원 수: {best_n_components}개")
print(f"선택된 차원의 누적 정보 보존율: {cumulative_variance[best_n_components - 1]:.1%}")
print("-" * 60)


# ============================================================
# 5. 선택된 차원 수로 PCA 재실행
# ============================================================

pca_best = PCA(n_components=best_n_components)
X_pca_best = pca_best.fit_transform(X_scaled)

pca_columns = [f"PC{i+1}" for i in range(best_n_components)]

pca_df = pd.DataFrame(X_pca_best, columns=pca_columns)
pca_df['target'] = y.values

print("\n📋 차원축소된 데이터 미리보기")
print(pca_df.head())


# ============================================================
# 6. Scree Plot 시각화
# ============================================================

plt.figure(figsize=(10, 6))

x_components = range(1, len(variance_ratio) + 1)

plt.bar(
    x_components,
    variance_ratio,
    alpha=0.5,
    color='steelblue',
    label='Individual Variance'
)

plt.plot(
    x_components,
    cumulative_variance,
    marker='o',
    color='indianred',
    linewidth=2,
    label='Cumulative Variance'
)

plt.axhline(
    y=target_variance,
    color='green',
    linestyle='--',
    label='95% Target Variance'
)

plt.axvline(
    x=best_n_components,
    color='purple',
    linestyle='--',
    label=f'Best PC Count = {best_n_components}'
)

plt.title("PCA Scree Plot - Best Dimension Selection")
plt.xlabel("Number of Principal Components")
plt.ylabel("Explained Variance Ratio")

plt.xticks(range(1, X.shape[1] + 1, 2))
plt.legend(loc='center right')
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()


# ============================================================
# 7. 선택된 PCA 결과를 2D로 시각화
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    pca_df[pca_df['target'] == 0]['PC1'],
    pca_df[pca_df['target'] == 0]['PC2'],
    alpha=0.7,
    label='Benign (0)'
)

plt.scatter(
    pca_df[pca_df['target'] == 1]['PC1'],
    pca_df[pca_df['target'] == 1]['PC2'],
    alpha=0.7,
    label='Malignant (1)'
)

plt.title("PCA Result Visualization - PC1 vs PC2")
plt.xlabel(f"PC1 ({pca_best.explained_variance_ratio_[0]:.1%})")
plt.ylabel(f"PC2 ({pca_best.explained_variance_ratio_[1]:.1%})")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# 8. 최종 요약
# ============================================================

print("\n✅ 최종 결론")
print("-" * 60)
print(f"원본 {X.shape[1]}차원 데이터를 {best_n_components}차원으로 축소하는 것이 적절합니다.")
print(f"이때 원본 정보의 약 {cumulative_variance[best_n_components - 1]:.1%}를 보존합니다.")
print("따라서 데이터 손실은 줄이면서 모델 학습 속도와 시각화 효율을 높일 수 있습니다.")
print("-" * 60)
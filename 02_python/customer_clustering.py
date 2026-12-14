import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 1. 构造 150 名电商客户的 4 维行为数据（故意不给 AI 任何分类标签！）
# 特征：[月消费金额(元), 月下单次数, 平均客单价(元), 优惠券依赖度(%)]
np.random.seed(42)
group_a = np.random.normal([4500, 12, 380, 15], [600, 2, 50, 5], size=(50, 4))
group_b = np.random.normal([1200, 10, 120, 45], [250, 2, 25, 10], size=(50, 4))
group_c = np.random.normal([260,  2,  130, 88], [80,  1, 30, 6],  size=(50, 4))

X = np.vstack([group_a, group_b, group_c])
cols = ["月消费金额", "月下单次数", "平均客单价", "优惠券依赖度"]
df = pd.DataFrame(X, columns=cols)

# 2. 标准化（把“几千元”和“几次”拉齐到同一尺度，防止 K-Means 只被大数字带偏）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. K-Means 无监督聚类：只说“分成 3 群”，让 AI 自己找规律！
kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
df["AI自动分群编号"] = kmeans.fit_predict(X_scaled)

print("=== AI 自动发现的 3 类客户群体画像（各群均值）===")
print(df.groupby("AI自动分群编号").mean().round(1))

# 4. PCA 降维：把 4 维客户数据压扁成 2 维，方便人类肉眼直接看图！
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)
retained = pca.explained_variance_ratio_.sum() * 100
print(f"\nPCA 把 4 维压成 2 维后，依然保留了 {retained:.1f}% 的原始信息！")

# 5. 画出高清客户分群散点地图
plt.figure(figsize=(8, 6))
colors = ["#2B6CB0", "#38A169", "#DD6B20"]
for cluster_id in range(3):
    mask = df["AI自动分群编号"] == cluster_id
    plt.scatter(
        X_2d[mask, 0], X_2d[mask, 1],
        c=colors[cluster_id], label=f"AI 发现的群体 {cluster_id}",
        s=55, alpha=0.85, edgecolors="white"
    )

plt.title(f"无监督客户分群地图（K-Means + PCA，信息保留率 {retained:.1f}%）", fontsize=12)
plt.xlabel("主成分 1（综合消费实力方向）")
plt.ylabel("主成分 2（复购与用券特征方向）")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("02_python/customer_clusters.png", dpi=150)
print("分群可视化地图已保存：02_python/customer_clusters.png")
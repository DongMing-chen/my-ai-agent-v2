import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from lightgbm import LGBMClassifier

# 1. 加载真实乳腺癌数据集，严格 80% / 20% 切分
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. 请出三大经典模型同台打擂台！
models = {
    "1. 逻辑回归 (线性直尺 + 标准化)": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "2. 随机森林 (100棵树独立投票)": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    "3. LightGBM (100棵树错题本接力)": LGBMClassifier(
        n_estimators=100, random_state=42, verbose=-1
    ),
}

print("=== 经典机器学习三巨头闭卷高考 PK 榜 ===\n")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    # pos_label=0 专门盯紧“恶性肿瘤”的召回率（防漏诊！）
    malignant_recall = recall_score(y_test, y_pred, pos_label=0)
    print(f"{name}")
    print(f"   总准确率：{acc * 100:.2f}%  |  恶性召回率（防漏诊）：{malignant_recall * 100:.2f}%\n")

# 3. 揭秘 AI 破案线索：随机森林认为最关键的 Top 5 细胞特征
rf_model = models["2. 随机森林 (100棵树独立投票)"]
importances = rf_model.feature_importances_
top5_idx = np.argsort(importances)[::-1][:5]

print("=== AI 认为最关键的 Top 5 诊断特征 ===")
for rank, idx in enumerate(top5_idx, start=1):
    print(f"第 {rank} 名：{data.feature_names[idx]:25s} (贡献权重：{importances[idx] * 100:.1f}%)")
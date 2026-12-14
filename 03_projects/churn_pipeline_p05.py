import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

# ==========================================
# 第 1 步：构造 600 条真实感企业“脏数据”（含数值、中文类别、缺失值）
# ==========================================
np.random.seed(42)
n = 600
tenure = np.random.randint(1, 37, size=n).astype(float)      # 入会月数
monthly_spend = np.random.uniform(30, 500, size=n)
total_spend = monthly_spend * tenure                         # 累计消费
complaints = np.random.poisson(1.2, size=n).astype(float)    # 累计投诉次数
plan_type = np.random.choice(["月卡", "季卡", "年卡"], size=n, p=[0.5, 0.3, 0.2])
city_tier = np.random.choice(["一线", "二线", "三线"], size=n)

# 隐藏真实流失规律：月均投诉高 + 月均消费低 + 月卡用户更容易流失
risk_score = (
    2.8 * (complaints / (tenure + 1))
    - 0.008 * monthly_spend
    + np.where(plan_type == "月卡", 1.1, -0.5)
    + np.random.normal(0, 0.6, size=n)
)
churn = (risk_score > 0.0).astype(int)  # 1=流失, 0=留存

df = pd.DataFrame({
    "入会月数": tenure,
    "累计消费": np.round(total_spend, 1),
    "投诉次数": complaints,
    "会员类型": plan_type,
    "城市级别": city_tier,
})

# 故意埋入 5% 的真实缺失值，考验我们的自动化 Pipeline！
df.loc[np.random.choice(n, 30, replace=False), "入会月数"] = np.nan
df.loc[np.random.choice(n, 30, replace=False), "城市级别"] = None

print(f"样本总数：{len(df)} | 流失客户占比：{churn.mean() * 100:.1f}%")
print("各列缺失值数量：\n", df.isnull().sum(), "\n")

# ==========================================
# 第 2 步：封装防泄漏全自动 Pipeline + 5 折交叉验证评估函数
# ==========================================
def evaluate_models(X_data, y_data, title):
    num_cols = X_data.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_data.select_dtypes(exclude=[np.number]).columns.tolist()

    # 数字列流水线：中位数补缺失 -> 标准化
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    # 文字类别列流水线：众数补缺失 -> 独热编码(变成 0/1 开关)
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

    models = {
        "逻辑回归": LogisticRegression(max_iter=1000),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=42),
        "LightGBM": LGBMClassifier(n_estimators=100, learning_rate=0.05, random_state=42, verbose=-1),
    }

    print(f"=== {title}（5 折交叉验证 ROC-AUC 分数）===")
    for name, clf in models.items():
        full_pipe = Pipeline([
            ("prep", preprocessor),
            ("model", clf),
        ])
        scores = cross_val_score(full_pipe, X_data, y_data, cv=5, scoring="roc_auc")
        print(f"  {name:8s} | 5 折平均 ROC-AUC：{scores.mean():.4f} (± {scores.std():.4f})")
    print()

# 实验 A：只用原始粗糙字段跑一次（基线分数）
evaluate_models(df, churn, "实验 A：仅用原始特征（基线）")

# ==========================================
# 第 3 步：施展「特征工程」魔法，构造高含金量业务新特征！
# ==========================================
df_fe = df.copy()
df_fe["月均消费"] = df_fe["累计消费"] / (df_fe["入会月数"] + 1)
df_fe["月均投诉密度"] = df_fe["投诉次数"] / (df_fe["入会月数"] + 1)

# 实验 B：加入新特征后再上擂台考一次！
evaluate_models(df_fe, churn, "实验 B：加入业务特征工程后（升级版）")
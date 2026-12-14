from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. 加载真实医疗数据集：乳腺癌细胞特征（569 条样本，每条 30 个特征）
data = load_breast_cancer()
X = data.data    # 题目：30 个细胞形态测量数据
y = data.target  # 答案：0=恶性, 1=良性

# 2. 严守防作弊铁律：80% 训练集（刷题），20% 测试集（闭卷高考）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"样本总数：{len(X)} | 训练集：{len(X_train)} | 测试集：{len(X_test)}\n")

# 3. 对比实验：不限深度的树（爱死背题） vs 限制深度=3的树（学核心规律）
for name, depth in [("不限深度（死背题）", None), ("限制深度=3（举一反三）", 3)]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)  # 核心就这一行 .fit()：开始训练！

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    print(f"=== 模型：{name} ===")
    print(f"平时练习得分（训练集准确率）：{train_acc * 100:.2f}%")
    print(f"闭卷高考得分（测试集准确率）：{test_acc * 100:.2f}%\n")

# 4. 打印“限制深度=3”模型的详细体检报告（精确率 / 召回率 / F1）
best_model = DecisionTreeClassifier(max_depth=3, random_state=42)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print("=== 闭卷高考详细体检报告（0=恶性, 1=良性）===")
print(classification_report(y_test, y_pred, target_names=["恶性(0)", "良性(1)"]))
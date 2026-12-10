import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 1. 构造 10 套模拟房源数据：面积(百平米) 与 真实房价(百万元)
np.random.seed(42)
X = np.array([0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3])
y_true = 3.0 * X + 0.5 + np.random.normal(0, 0.15, size=len(X))

# 2. 初始化参数：一开始电脑啥也不懂，盲猜 w=0, b=0
w = 0.0
b = 0.0
lr = 0.05          # 学习率（每次下山迈的步长）
epochs = 300       # 训练轮数（一共走 300 步）
loss_history = []  # 记录每一步的误差，等会儿画曲线

# 3. 核心训练循环：蒙眼下山（梯度下降）！
for epoch in range(epochs):
    # (1) 前向预测：用当前的 w 和 b 猜房价
    y_pred = w * X + b

    # (2) 计算误差（均方误差 MSE Loss）：离真实房价平均差多远
    loss = np.mean((y_pred - y_true) ** 2)
    loss_history.append(loss)

    # (3) 链式法则求偏导（算脚下的坡度 dw 和 db）
    dw = np.mean(2 * (y_pred - y_true) * X)
    db = np.mean(2 * (y_pred - y_true))

    # (4) 往坡度反方向迈一步，更新参数！
    w = w - lr * dw
    b = b - lr * db

    if epoch % 50 == 0 or epoch == epochs - 1:
        print(f"第 {epoch:3d} 轮 | 误差 Loss = {loss:.4f} | 学到的 w = {w:.3f}, b = {b:.3f}")

# 4. 用电脑自己悟出来的公式，预测一套 160 平米（1.6 百平米）的房子值多少钱！
pred_160 = w * 1.6 + b
print(f"\n隐藏真相约为：y = 3.0 * x + 0.5")
print(f"电脑自己悟出：y = {w:.3f} * x + {b:.3f}")
print(f"预测 160 平米房价约：{pred_160:.2f} 百万元")

# 5. 画出双联图：左图看拟合效果，右图看 AI 经典 Loss 下降曲线
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(X, y_true, color="#2B6CB0", label="真实房源数据点", s=60)
axes[0].plot(X, w * X + b, color="#E53E3E", linewidth=2.5, label="AI 自己学会的预测直线")
axes[0].set_title("纯 NumPy 梯度下降房价拟合结果")
axes[0].set_xlabel("房屋面积（百平米）")
axes[0].set_ylabel("房价（百万元）")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].plot(loss_history, color="#38A169", linewidth=2)
axes[1].set_title("训练误差（Loss）随步数下降曲线")
axes[1].set_xlabel("训练轮数（Epoch）")
axes[1].set_ylabel("均方误差（MSE Loss）")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("03_projects/house_gd_report.png", dpi=150)
print("\n图表已保存：03_projects/house_gd_report.png")
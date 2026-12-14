import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
torch.manual_seed(42)

# 1. 生成经典“同心圆”数据：内圈(1) vs 外圈(0) —— 传统直尺根本切不开！
X, y = make_circles(n_samples=400, factor=0.45, noise=0.08, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 把 NumPy 数组转为 PyTorch 的核心数据结构：Tensor（张量）
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

# 2. 用 class 搭建你人生第 1 个 PyTorch 深度神经网络（MLP）！
class CircleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),   # 输入 2 个坐标 -> 16 个神经元
            nn.ReLU(),          # 激活函数：把直线“掰弯”的关键！
            nn.Linear(16, 16),  # 隐藏层：16 -> 16 个神经元
            nn.ReLU(),
            nn.Linear(16, 1),   # 输出 1 个分类打分
        )

    def forward(self, x):
        return self.net(x)

model = CircleNet()
loss_fn = nn.BCEWithLogitsLoss()                           # 二分类交叉熵考官
optimizer = torch.optim.Adam(model.parameters(), lr=0.03)  # 升级版智能下山器 Adam

# 3. 执行全球通用的「PyTorch 黄金 5 步训练循环」
loss_history = []
for epoch in range(300):
    optimizer.zero_grad()              # 第 1 步：清空旧梯度（擦黑板）
    logits = model(X_train_t)          # 第 2 步：前向传播做预测
    loss = loss_fn(logits, y_train_t)  # 第 3 步：计算交叉熵误差
    loss.backward()                    # 第 4 步：自动反向传播求全部梯度！
    optimizer.step()                   # 第 5 步：更新神经网络权重下山！

    loss_history.append(loss.item())
    if epoch % 60 == 0 or epoch == 299:
        print(f"第 {epoch:3d} 轮 | 交叉熵误差 Loss = {loss.item():.4f}")

# 4. 闭卷高考测试
model.eval()
with torch.no_grad():
    test_probs = torch.sigmoid(model(X_test_t))
    test_preds = (test_probs >= 0.5).float()
    test_acc = (test_preds == y_test_t).float().mean().item()
print(f"\n深度神经网络闭卷高考准确率：{test_acc * 100:.2f}%")

# 5. 画出神经网络自己“掰弯”生成的神奇环形边界！
xx, yy = np.meshgrid(np.linspace(-1.4, 1.4, 200), np.linspace(-1.4, 1.4, 200))
grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
with torch.no_grad():
    zz = torch.sigmoid(model(grid)).reshape(xx.shape).numpy()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].contourf(xx, yy, zz, levels=[0, 0.5, 1], colors=["#BEE3F8", "#FED7D7"], alpha=0.75)
axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="white", s=40)
axes[0].set_title(f"PyTorch 神经网络画出的环形边界（准确率 {test_acc * 100:.1f}%）")
axes[0].set_xlabel("坐标 X1")
axes[0].set_ylabel("坐标 X2")

axes[1].plot(loss_history, color="#805AD5", linewidth=2)
axes[1].set_title("PyTorch 神经网络训练 Loss 下降曲线")
axes[1].set_xlabel("训练轮数（Epoch）")
axes[1].set_ylabel("交叉熵误差（Loss）")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("02_python/my_first_nn_result.png", dpi=150)
print("神奇边界图已保存：02_python/my_first_nn_result.png")
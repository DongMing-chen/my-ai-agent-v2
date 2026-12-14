import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
torch.manual_seed(42)

# 1. 加载 1797 张真实手写数字图像（每张 8x8 像素，像素值 0~16 -> 归一化到 0~1）
digits = load_digits()
X = digits.images / 16.0
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 图片进 CNN 必须带“通道维”：(样本数, 1个灰度通道, 高8, 宽8)
X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# 用 DataLoader 分批端菜喂给神经网络（每批 32 张图，打乱顺序防背题）
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)

# 2. 亲手搭建完整现代 CNN 卷积神经网络（带 BatchNorm + Dropout 炼丹标配！）
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # 第 1 层视觉放大镜：1通道 -> 16张特征图 (8x8 -> 池化后 4x4)
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 第 2 层视觉放大镜：16通道 -> 32张高级笔画图 (4x4 -> 池化后 2x2)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),         # 把 32x2x2=128 拉平为一排向量
            nn.Dropout(0.25),     # 训练时随机让 25% 神经元请假，防过拟合！
            nn.Linear(128, 10),   # 输出 0~9 共 10 个数字的打分
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

model = DigitCNN()
loss_fn = nn.CrossEntropyLoss()  # 多分类交叉熵考官（1F 的 -ln(p) 再立大功！）
optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-2)

# 3. 执行 PyTorch 黄金 5 步训练循环（分批训练 20 轮）
for epoch in range(20):
    model.train()  # 开启训练模式（启用 Dropout 和 BatchNorm 更新）
    total_loss = 0.0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"第 {epoch + 1:2d} 轮 | 平均交叉熵 Loss = {total_loss / len(train_loader):.4f}")

# 4. 闭卷高考测试（切到 eval 模式，关闭 Dropout 让 100% 神经元全员上阵！）
model.eval()
with torch.no_grad():
    test_logits = model(X_test_t)
    test_preds = test_logits.argmax(dim=1)
    test_acc = (test_preds == y_test_t).float().mean().item()
print(f"\nCNN 视觉模型闭卷高考准确率（360 张未见过的新手写图）：{test_acc * 100:.2f}%")

# 5. 随机抽取 10 张测试集真图，生成 AI 看图识字展览墙！
fig, axes = plt.subplots(2, 5, figsize=(11, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test[i], cmap="gray_r")
    true_label = y_test[i]
    pred_label = test_preds[i].item()
    color = "#2F855A" if true_label == pred_label else "#C53030"
    mark = "✔" if true_label == pred_label else "✘"
    ax.set_title(f"真:{true_label} | AI:{pred_label} {mark}", color=color, fontsize=11, fontweight="bold")
    ax.axis("off")

plt.suptitle(f"PyTorch CNN 手写数字识别展览墙（测试集准确率：{test_acc * 100:.2f}%）", fontsize=13)
plt.tight_layout()
plt.savefig("03_projects/cnn_digits_gallery.png", dpi=150)
print("展览墙图片已保存：03_projects/cnn_digits_gallery.png")
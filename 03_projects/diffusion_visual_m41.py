import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
torch.manual_seed(42)

# 1. 加载 1797 张真实灰度图像并归一化到 [0, 1]
digits = load_digits()
X = digits.images / 16.0
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
loader = DataLoader(TensorDataset(X_train_t), batch_size=64, shuffle=True)

def add_noise(imgs, noise_level=0.35):
    """模拟扩散模型的前向加噪过程：往清晰图里撒高斯雪花噪点"""
    return torch.clamp(imgs + noise_level * torch.randn_like(imgs), 0.0, 1.0)

# 2. 搭建一个极简 PyTorch「图像去噪神经网络」（Diffusion 去噪器核心思想！）
class MiniDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),  # 输出还原后的清晰像素 [0, 1]
        )

    def forward(self, noisy_x):
        return self.net(noisy_x)

model = MiniDenoiser()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

print("=== 开始训练 AI 去噪网络（教它从满屏雪花里把清晰图像擦出来！）===")
for epoch in range(25):
    total_loss = 0.0
    for (clean_batch,) in loader:
        noisy_batch = add_noise(clean_batch, noise_level=0.35)
        optimizer.zero_grad()
        restored = model(noisy_batch)
        loss = loss_fn(restored, clean_batch)  # 考官：还原图离原图越像，扣分越少！
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"第 {epoch + 1:2d} 轮 | 去噪重建 MSE Loss = {total_loss / len(loader):.4f}")

# 3. 绘制压轴对比图：上排展示「前向逐步加噪成雪花」，下两排展示「AI 反向去噪显影奇迹」
model.eval()
fig, axes = plt.subplots(3, 5, figsize=(11, 6.8))

# 第 1 行：同一张图的前向扩散加噪演进（t=0 -> t=100% 雪花）
sample_clean = X_test_t[0:1]
noise_steps = [0.0, 0.15, 0.35, 0.65, 1.0]
for col, nl in enumerate(noise_steps):
    img_show = add_noise(sample_clean, nl)[0, 0].numpy()
    axes[0, col].imshow(img_show, cmap="gray_r")
    axes[0, col].set_title(f"前向加噪 {int(nl * 100)}%", fontsize=10)
    axes[0, col].axis("off")

# 第 2、3 行：挑 5 张没见过的新测试图，重度撒雪花 -> AI 神经网络一键擦干净！
test_samples = X_test_t[1:6]
noisy_tests = add_noise(test_samples, noise_level=0.38)
with torch.no_grad():
    denoised_tests = model(noisy_tests)

for col in range(5):
    axes[1, col].imshow(noisy_tests[col, 0].numpy(), cmap="gray_r")
    axes[1, col].set_title("输入：重度雪花脏图", fontsize=9, color="#C53030")
    axes[1, col].axis("off")

    axes[2, col].imshow(denoised_tests[col, 0].numpy(), cmap="gray_r")
    axes[2, col].set_title("输出：AI 去噪还原图", fontsize=9, color="#2F855A", fontweight="bold")
    axes[2, col].axis("off")

plt.suptitle("AIGC 扩散模型核心原理实测：前向加噪演进 vs 神经网络去噪显影", fontsize=13)
plt.tight_layout()
plt.savefig("03_projects/diffusion_demo_m41.png", dpi=150)
print("\n扩散去噪对比图已保存：03_projects/diffusion_demo_m41.png")
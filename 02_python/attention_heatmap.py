import math
import torch
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 1. 句子拆成 7 个词（Token）
tokens = ["小猫", "追着", "皮球", "跑", "因为", "它", "太饿了"]

# 2. 用 4 维语义特征模拟每个词的“名牌 K”和“提问 Q”：[活物属性, 物体属性, 动作属性, 饥饿状态]
K = torch.tensor([
    [2.5, 0.0, 0.5, 1.5],  # 小猫：活物 + 会饿
    [0.2, 0.2, 2.0, 0.0],  # 追着：动作
    [0.0, 2.5, 0.5, 0.0],  # 皮球：纯物体
    [0.2, 0.2, 2.2, 0.0],  # 跑：动作
    [0.0, 0.0, 0.2, 0.5],  # 因为：连接词
    [1.8, 0.2, 0.2, 1.2],  # 它：代词
    [1.2, 0.0, 0.0, 2.5],  # 太饿了：强烈饥饿状态
], dtype=torch.float32)

Q = K.clone()
# 关键：当读到“它”(第 5 号词)时，它发出的提问 Q 是“找会饿的活物！”
Q[5] = torch.tensor([2.6, 0.2, 0.3, 1.8])
V = K.clone()  # 简化演示：用同一组向量代表每个词的内容 V

# 3. 这就是 ChatGPT / DeepSeek 内部最核心的 3 行注意力代码！
d_k = Q.shape[-1]
scores = (Q @ K.T) / math.sqrt(d_k)          # 第 1 步：点积算匹配分并缩放
attn_weights = torch.softmax(scores, dim=-1) # 第 2 步：Softmax 变成百分比权重
output = attn_weights @ V                    # 第 3 步：按权重融合上下文信息

print("=== 当 AI 读到「它」时，把注意力分配给了谁？===")
for word, weight in zip(tokens, attn_weights[5]):
    print(f"  关注「{word:3s}」的权重：{weight.item() * 100:5.1f}%")

# 4. 画出震撼的 7x7 大模型注意力热力图（颜色越亮 = 注意力越集中！）
plt.figure(figsize=(7, 6))
weights_np = attn_weights.numpy()
plt.imshow(weights_np, cmap="YlOrRd")
plt.colorbar(label="注意力权重 (0~1)")

plt.xticks(range(len(tokens)), tokens, fontsize=11)
plt.yticks(range(len(tokens)), tokens, fontsize=11)
plt.xlabel("被关注的词（Key）", fontsize=11)
plt.ylabel("当前正在读的词（Query）", fontsize=11)
plt.title("Self-Attention 自注意力权重热力图", fontsize=13)

# 在每个格子里标出具体百分比数字
for i in range(len(tokens)):
    for j in range(len(tokens)):
        val = weights_np[i, j]
        text_color = "white" if val > 0.35 else "black"
        plt.text(j, i, f"{val * 100:.0f}%", ha="center", va="center", color=text_color, fontsize=9)

plt.tight_layout()
plt.savefig("02_python/attention_heatmap.png", dpi=150)
print("\n注意力热力图已保存：02_python/attention_heatmap.png")
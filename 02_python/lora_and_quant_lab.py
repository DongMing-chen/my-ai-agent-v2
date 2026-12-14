import torch
import torch.nn as nn

# ==========================================
# 实验 1：用 PyTorch 亲手实现真正的 LoRA 低秩微调补丁层！
# ==========================================
class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank=8):
        super().__init__()
        # 1. 原大模型的巨大权重层：彻底冻结，不参与训练更新！
        self.base_layer = nn.Linear(in_features, out_features, bias=False)
        self.base_layer.weight.requires_grad = False

        # 2. 外挂的两块超轻便 LoRA 补丁矩阵 A 和 B（训练时只更新它俩！）
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x):
        return self.base_layer(x) + (x @ self.lora_A @ self.lora_B)

# 模拟真实 7B 大模型里常见的一层 4096 x 4096 线性层，外挂 rank=8 的 LoRA
layer = LoRALinear(4096, 4096, rank=8)

total_params = sum(p.numel() for p in layer.parameters())
trainable_params = sum(p.numel() for p in layer.parameters() if p.requires_grad)

print("=== 实验 1：LoRA 参数量暴降奇迹验证 ===")
print(f"原模型冻结参数量：{total_params - trainable_params:,} 个")
print(f"LoRA 可训练参数量：{trainable_params:,} 个")
print(f"仅需微调总参数占比：{trainable_params / total_params * 100:.2f}% （省下超 99.6% 算力！）")

fake_input = torch.randn(1, 4096)
output = layer(fake_input)
print(f"前向输出形状验证成功：{tuple(output.shape)}\n")

# ==========================================
# 实验 2：常见开源大模型「量化压缩」显存速算表（含 20% 上下文预留）
# ==========================================
print("=== 实验 2：主流开源大模型量化显存速算表 ===")
print(f"{'模型规模':<8} | {'FP16原版(2字节)':<15} | {'INT8量化(1字节)':<15} | {'INT4/GGUF(0.5字节)':<18}")
print("-" * 68)
for size_b in [3, 7, 14, 32, 70]:
    fp16_gb = size_b * 2.0 * 1.2
    int8_gb = size_b * 1.0 * 1.2
    int4_gb = size_b * 0.5 * 1.2
    print(f"{size_b:>2d}B 模型  | {fp16_gb:>6.1f} GB       | {int8_gb:>6.1f} GB       | {int4_gb:>6.1f} GB")
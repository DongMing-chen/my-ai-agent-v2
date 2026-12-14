import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# ==========================================
# 1. 准备训练语料 & 极简字符级分词器（Tokenizer）
# ==========================================
text = (
    "床前明月光，疑是地上霜。举头望明月，低头思故乡。\n"
    "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。\n"
    "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。\n"
    "千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。\n"
    "两个黄鹂鸣翠柳，一行白鹭上青天。窗含西岭千秋雪，门泊东吴万里船。\n"
    "日照香炉生紫烟，遥看瀑布挂前川。飞流直下三千尺，疑是银河落九天。\n"
)

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}  # 字 -> 编号
itos = {i: ch for i, ch in enumerate(chars)}  # 编号 -> 字
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join([itos[i] for i in ids])

data = torch.tensor(encode(text), dtype=torch.long)
block_size = 24  # 上下文窗口长度：模型一次最多回头看 24 个字

# ==========================================
# 2. 核心零件：因果掩码多头自注意力（GPT / DeepSeek 心脏！）
# ==========================================
class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 点积算匹配分 + 缩放
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 因果遮眼罩：把右上角“未来的字”全部填成负无穷，禁止偷看答案！
        mask = torch.tril(torch.ones(T, T))
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

# ==========================================
# 3. 拼装标准 Transformer Block（注意力 + 残差 + FFN 思考层）
# ==========================================
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # 残差连接 1
        x = x + self.ffn(self.ln2(x))   # 残差连接 2
        return x

# ==========================================
# 4. 完整的 Decoder-only 迷你 GPT 模型！
# ==========================================
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, num_heads=4, num_layers=2):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.Sequential(*[TransformerBlock(embed_dim, num_heads) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)  # 预测下一个字的概率分布

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb(torch.arange(T))
        x = self.ln_f(self.blocks(x))
        return self.lm_head(x)

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=22, temperature=0.7):
        self.eval()
        idx = torch.tensor([encode(prompt)], dtype=torch.long)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]              # 截取最近窗口
            logits = self(idx_cond)[:, -1, :]            # 取最后一个字的预测打分
            probs = torch.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # 按概率抽样下一个字
            idx = torch.cat([idx, next_id], dim=1)       # 拼到尾巴继续文字接龙！
        return decode(idx[0].tolist())

model = MiniGPT(vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
print(f"迷你 GPT 创建完成！词表大小：{vocab_size} 个字 | 总参数量：{sum(p.numel() for p in model.parameters()):,} 个")
print("\n【训练前（第 0 步）瞎猜续写】：", model.generate("床前", max_new_tokens=20))

# ==========================================
# 5. 开始预训练（疯狂做“预测下一个字”的文字接龙！）
# ==========================================
print("\n=== 开始预训练 MiniGPT ===")
for step in range(400):
    model.train()
    # 随机切出 16 段长度为 block_size 的输入 X 和右移 1 格的答案 Y
    ix = torch.randint(0, len(data) - block_size, (16,))
    X_batch = torch.stack([data[i : i + block_size] for i in ix])
    Y_batch = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

    optimizer.zero_grad()
    logits = model(X_batch)
    loss = F.cross_entropy(logits.view(-1, vocab_size), Y_batch.view(-1))
    loss.backward()
    optimizer.step()

    if step % 100 == 0 or step == 399:
        print(f"第 {step:3d} 步 | Next-Token 交叉熵 Loss = {loss.item():.4f}")

print("\n=== 训练完成后，让你的迷你 GPT 现场续写唐诗！===")
for p in ["床前", "春眠", "白日", "日照"]:
    print(f"提示词「{p}」--> {model.generate(p, max_new_tokens=22, temperature=0.5)}")
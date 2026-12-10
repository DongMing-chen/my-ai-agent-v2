import numpy as np

def cosine_similarity(vec_a, vec_b):
    """计算两个向量的余弦相似度（范围 -1 到 1，越接近 1 越相似）"""
    dot_product = vec_a @ vec_b
    norm_a = np.linalg.norm(vec_a)  # 计算向量 A 的长度（模长）
    norm_b = np.linalg.norm(vec_b)  # 计算向量 B 的长度（模长）
    return dot_product / (norm_a * norm_b)

# 假设 AI 用 4 个维度给每句话打分：[宠物可爱度, 科技AI度, 美食吃货度, 职场副业度]
docs = {
    "句子1：今天领养了一只毛茸茸的小橘猫":     np.array([9.5, 0.0, 1.0, 0.0]),
    "句子2：用 Python 接入 DeepSeek 提升效率": np.array([0.0, 9.5, 0.0, 8.5]),
    "句子3：中午吃了一碗超香的红烧牛肉面":     np.array([0.5, 0.0, 9.8, 0.0]),
}

# 用户的提问：“怎么靠学大模型做副业赚钱？”
query_vec = np.array([0.0, 9.0, 0.0, 9.5])

print("用户提问向量：", query_vec)
print("\n--- AI 语义相似度打分结果 ---")
for text, vec in docs.items():
    sim = cosine_similarity(query_vec, vec)
    print(f"相似度 {sim:.4f}  |  {text}")
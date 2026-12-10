import numpy as np

# 1. 创建二维矩阵：3 名学生的【数学、英语】成绩（3 行 2 列）
scores = np.array([
    [80, 90],
    [60, 70],
    [100, 85]
])
print("原始成绩矩阵：\n", scores)
print("矩阵形状 (行, 列)：", scores.shape)

# 2. 广播运算：全班所有成绩统一加 5 分（不需要写 for 循环！）
bonus_scores = scores + 5
print("\n全员加 5 分后：\n", bonus_scores)

# 3. 数据归一化（AI 训练前必做步骤！把所有数字压缩到 0 ~ 1 之间）
normalized = (scores - scores.min()) / (scores.max() - scores.min())
print("\n归一化到 0~1 之间：\n", np.round(normalized, 2))

# 4. 矩阵乘法（@）：假设最终总评 = 数学占 60% + 英语占 40%
weights = np.array([0.6, 0.4])
final_scores = scores @ weights
print("\n加权总评成绩（矩阵乘法结果）：", final_scores)
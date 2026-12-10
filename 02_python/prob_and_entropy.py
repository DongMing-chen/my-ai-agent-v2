import numpy as np

# ==========================================
# 实验 1：用 10000 人模拟验证「贝叶斯体检悖论」
# ==========================================
total_people = 10000
disease_rate = 0.01   # 真实患病率 1%
test_accuracy = 0.99  # 试纸准确率 99%

sick = total_people * disease_rate
healthy = total_people * (1 - disease_rate)

true_positive = sick * test_accuracy              # 真病人测出阳性
false_positive = healthy * (1 - test_accuracy)    # 健康人误报假阳性

real_prob = true_positive / (true_positive + false_positive)
print("=== 实验 1：贝叶斯定理验证 ===")
print(f"真阳性：{true_positive:.0f} 人，假阳性误报：{false_positive:.0f} 人")
print(f"测出阳性后，真正患病的概率仅为：{real_prob * 100:.1f}%\n")

# ==========================================
# 实验 2：大模型考官——交叉熵（Cross-Entropy）打分
# 假设标准答案是“猫”，看看 AI 给出不同概率时被扣多少分！
# ==========================================
print("=== 实验 2：交叉熵 Loss 考官打分（-ln(p)）===")
probs = [0.99, 0.80, 0.50, 0.10, 0.01]
for p in probs:
    ce_loss = -np.log(p)
    print(f"AI 给正确答案打出的概率 = {p * 100:5.1f}%  -->  交叉熵扣分 Loss = {ce_loss:.4f}")
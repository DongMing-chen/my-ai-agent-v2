import pandas as pd
import matplotlib.pyplot as plt

# 解决 Windows 下画图中文显示为方块的问题
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ==========================================
# 第 1 步：生成一份“真实脏数据” CSV（故意埋了重复订单和缺失单价）
# ==========================================
raw_data = """日期,品类,单价,销量
2026-12-01,AI工具,99,12
2026-12-01,办公效率,59,20
2026-12-02,AI工具,99,15
2026-12-02,副业课程,199,8
2026-12-02,副业课程,199,8
2026-12-03,办公效率,,25
2026-12-03,AI工具,99,18
2026-12-04,副业课程,199,11
2026-12-04,办公效率,59,22
2026-12-05,AI工具,,24
2026-12-05,副业课程,199,14
"""
with open("03_projects/sales_raw.csv", "w", encoding="utf-8") as f:
    f.write(raw_data)

# ==========================================
# 第 2 步：用 Pandas 读取并自动清洗数据
# ==========================================
df = pd.read_csv("03_projects/sales_raw.csv")
print("=== 1. 原始脏数据概览 ===")
print(df)
print("\n各列缺失值数量：\n", df.isnull().sum())

# 2.1 一键剔除完全重复的订单行
df = df.drop_duplicates()

# 2.2 智能补全：按各自“品类”的平均单价，自动填补缺失的单价
df["单价"] = df["单价"].fillna(df.groupby("品类")["单价"].transform("mean"))

# 2.3 自动算出每一行的销售额
df["销售额"] = df["单价"] * df["销量"]

print("\n=== 2. 清洗并算完销售额后的干净数据 ===")
print(df)

# 导出可直接用 Excel 打开不乱码的干净表格
df.to_csv("03_projects/sales_clean.csv", index=False, encoding="utf-8-sig")

# ==========================================
# 第 3 步：按品类 & 按日期分组统计核心规律
# ==========================================
category_sales = df.groupby("品类")["销售额"].sum().sort_values(ascending=False)
daily_sales = df.groupby("日期")["销售额"].sum()

print("\n=== 3. 各品类总销售额排行 ===")
print(category_sales)

# ==========================================
# 第 4 步：用 Matplotlib 一键生成高清双图分析报告
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图：各品类总销售额柱状图
category_sales.plot(kind="bar", ax=axes[0], color=["#2B6CB0", "#38A169", "#DD6B20"])
axes[0].set_title("各品类总销售额排行（元）", fontsize=13)
axes[0].set_xlabel("产品品类")
axes[0].set_ylabel("销售额（元）")
axes[0].tick_params(axis="x", rotation=0)

# 右图：每日销售额增长趋势折线图
daily_sales.plot(kind="line", marker="o", ax=axes[1], color="#E53E3E", linewidth=2)
axes[1].set_title("每日总销售额增长趋势（元）", fontsize=13)
axes[1].set_xlabel("日期")
axes[1].set_ylabel("销售额（元）")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("03_projects/sales_report.png", dpi=150)
print("\n分析报告图表已生成：03_projects/sales_report.png")
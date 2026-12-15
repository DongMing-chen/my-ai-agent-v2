import io
import os
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

st.set_page_config(page_title="多平台门店经营 AI 诊断中心", page_icon="📊", layout="wide")
load_dotenv()

client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
model_name = os.getenv("MODEL_NAME")

# ==========================================
# 1. 多平台杂乱列名自动归一化映射表（可根据你真实导出的表头随时扩充！）
# ==========================================
COLUMN_ALIASES = {
    "门店名称": ["门店名称", "店铺名称", "商户名称", "门店", "店铺"],
    "平台":     ["平台", "渠道", "来源平台"],
    "订单数":   ["订单数", "有效订单数", "订单量", "成交单数", "单量"],
    "营收":     ["营收", "营业额", "实付金额", "GMV", "销售额", "订单总额"],
    "总成本":   ["总成本", "商品成本", "成本", "扣点及成本", "平台扣点与成本"],
}

def standardize_dataframe(df_raw, fallback_platform="未知平台"):
    """把不同平台五花八门的列名自动对齐为统一标准表"""
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename_map = {}
    for std_col, aliases in COLUMN_ALIASES.items():
        for col in df.columns:
            if col in aliases and std_col not in rename_map.values():
                rename_map[col] = std_col
                break
    df = df.rename(columns=rename_map)

    if "平台" not in df.columns:
        df["平台"] = fallback_platform
    for needed in ["门店名称", "订单数", "营收", "总成本"]:
        if needed not in df.columns:
            return None, f"缺少必要字段「{needed}」，当前表头为：{list(df_raw.columns)}"

    df = df[["平台", "门店名称", "订单数", "营收", "总成本"]].copy()
    for num_col in ["订单数", "营收", "总成本"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0)
    df["门店名称"] = df["门店名称"].astype(str).str.strip()
    return df, None

def build_demo_data():
    """模拟从美团闪购、淘宝闪购、京东秒送导出的 3 份格式不同的原始表"""
    df_mt = pd.DataFrame([
        {"店铺名称": "朝阳大悦城店", "有效订单数": 320, "实付金额": 18500, "商品成本": 13200},
        {"店铺名称": "西单旗舰店",   "有效订单数": 260, "实付金额": 14200, "商品成本": 10800},
        {"店铺名称": "五道口校园店", "有效订单数": 195, "实付金额": 7800,  "商品成本": 6950},
        {"店铺名称": "望京SOHO店",   "有效订单数": 280, "实付金额": 16900, "商品成本": 11500},
    ])
    df_tb = pd.DataFrame([
        {"商户名称": "朝阳大悦城店", "成交单数": 140, "GMV": 8100, "扣点及成本": 6100},
        {"商户名称": "西单旗舰店",   "成交单数": 115, "GMV": 6300, "扣点及成本": 5050},
        {"商户名称": "五道口校园店", "成交单数": 90,  "GMV": 3600, "扣点及成本": 3280},
        {"商户名称": "望京SOHO店",   "成交单数": 130, "GMV": 7900, "扣点及成本": 5600},
    ])
    df_jd = pd.DataFrame([
        {"门店": "朝阳大悦城店", "订单量": 95,  "营业额": 5900, "总成本": 4200},
        {"门店": "西单旗舰店",   "订单量": 82,  "营业额": 4800, "总成本": 3950},
        {"门店": "五道口校园店", "订单量": 60,  "营业额": 2500, "总成本": 2300},
        {"门店": "望京SOHO店",   "订单量": 110, "营业额": 6700, "总成本": 4700},
    ])
    parts = []
    for raw, plat in [(df_mt, "美团闪购"), (df_tb, "淘宝闪购"), (df_jd, "京东秒送")]:
        std, _ = standardize_dataframe(raw, fallback_platform=plat)
        parts.append(std)
    return pd.concat(parts, ignore_index=True)

def export_multi_sheet_excel(df_all, df_store, df_plat):
    """生成可直接发给老板的多 Sheet 标准汇总 Excel"""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_store.to_excel(writer, sheet_name="按门店经营汇总", index=False)
        df_plat.to_excel(writer, sheet_name="按平台渠道汇总", index=False)
        df_all.to_excel(writer, sheet_name="全平台清洗明细", index=False)
    return buf.getvalue()

# ==========================================
# 2. 侧边栏：多平台文件上传 / 一键演示 + 预警红线调节
# ==========================================
with st.sidebar:
    st.header("📥 1. 导入多平台经营报表")
    uploaded_files = st.file_uploader(
        "支持一次拖入多份 Excel / CSV（文件名建议含平台名）",
        type=["xlsx", "csv"],
        accept_multiple_files=True,
    )
    use_demo = st.checkbox("使用 3 平台模拟数据快速体验（美团/淘宝/京东）", value=(not uploaded_files))

    st.divider()
    st.header("🚨 2. 异常经营预警红线")
    margin_threshold = st.slider("毛利率低于多少 % 触发红灯预警？", 5, 40, 18)

# 加载并合并数据
df_merged = None
if uploaded_files and not use_demo:
    frames = []
    for uf in uploaded_files:
        raw = pd.read_csv(uf) if uf.name.lower().endswith(".csv") else pd.read_excel(uf, engine="openpyxl")
        plat_guess = os.path.splitext(uf.name)[0]
        std, err = standardize_dataframe(raw, fallback_platform=plat_guess)
        if err:
            st.error(f"文件 `{uf.name}` 解析失败：{err}")
        else:
            frames.append(std)
    if frames:
        df_merged = pd.concat(frames, ignore_index=True)
elif use_demo:
    df_merged = build_demo_data()

# ==========================================
# 3. 主界面：KPI 看板 + 异常预警 + 可视化 + AI 经营总监日报
# ==========================================
st.title("📊 多平台门店经营数据自动化诊断中心")
st.caption("Python 100% 精准合并算账 + 异常低毛利预警 + DeepSeek 自动生成老板级经营日报与标准 Excel")

if df_merged is None or df_merged.empty:
    st.info("请在左侧上传你的 Excel / CSV 报表，或勾选「使用 3 平台模拟数据快速体验」。")
    st.stop()

# 精准计算核心经营指标
df_merged["净毛利"] = df_merged["营收"] - df_merged["总成本"]
df_merged["毛利率(%)"] = np.where(df_merged["营收"] > 0, df_merged["净毛利"] / df_merged["营收"] * 100, 0).round(2)
df_merged["客单价"] = np.where(df_merged["订单数"] > 0, df_merged["营收"] / df_merged["订单数"], 0).round(2)

# 按门店汇总 & 按平台汇总
df_store = df_merged.groupby("门店名称", as_index=False)[["订单数", "营收", "总成本", "净毛利"]].sum()
df_store["毛利率(%)"] = np.where(df_store["营收"] > 0, df_store["净毛利"] / df_store["营收"] * 100, 0).round(2)
df_store["客单价"] = np.where(df_store["订单数"] > 0, df_store["营收"] / df_store["订单数"], 0).round(2)
df_store["健康状态"] = np.where(df_store["毛利率(%)"] < margin_threshold, "🔴红灯预警", "🟢经营健康")
df_store = df_store.sort_values("净毛利", ascending=False)

df_plat = df_merged.groupby("平台", as_index=False)[["订单数", "营收", "总成本", "净毛利"]].sum()
df_plat["毛利率(%)"] = np.where(df_plat["营收"] > 0, df_plat["净毛利"] / df_plat["营收"] * 100, 0).round(2)

# 顶部 4 大核心 KPI 卡片
tot_rev = df_store["营收"].sum()
tot_profit = df_store["净毛利"].sum()
tot_orders = int(df_store["订单数"].sum())
avg_margin = (tot_profit / tot_rev * 100) if tot_rev > 0 else 0
alert_stores = df_store[df_store["毛利率(%)"] < margin_threshold]

k1, k2, k3, k4 = st.columns(4)
k1.metric("全渠道总营收", f"¥ {tot_rev:,.0f}")
k2.metric("全渠道总净毛利", f"¥ {tot_profit:,.0f}")
k3.metric("综合毛利率", f"{avg_margin:.2f}%")
k4.metric("红灯预警门店数", f"{len(alert_stores)} 家", delta=f"红线 < {margin_threshold}%", delta_color="inverse")

# 双栏图表展示
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("🏪 各门店营收 vs 净毛利对比")
    st.bar_chart(df_store.set_index("门店名称")[["营收", "净毛利"]])
with col_right:
    st.subheader("📱 各平台渠道净毛利贡献")
    st.bar_chart(df_plat.set_index("平台")[["营收", "净毛利"]])

st.subheader("📋 门店经营体检总表（自动标记低毛利预警）")
st.dataframe(df_store, use_container_width=True)

# 一键下载标准汇总 Excel
excel_bytes = export_multi_sheet_excel(df_merged, df_store, df_plat)
st.download_button(
    label="⬇️ 一键下载清洗汇总后的多 Sheet 商业 Excel 报表",
    data=excel_bytes,
    file_name="多平台门店经营汇总报告.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

# AI 经营总监自动撰写老板级日报
st.divider()
st.subheader("🤖 AI 经营总监：一键生成老板级诊断日报")
if st.button("🚀 生成今日经营诊断与提利行动方案", type="primary"):
    summary_text = (
        f"预警红线：毛利率 < {margin_threshold}%\n"
        f"全渠道总计：订单 {tot_orders} 单，总营收 {tot_rev:.0f} 元，总净毛利 {tot_profit:.0f} 元，综合毛利率 {avg_margin:.2f}%\n\n"
        f"【各门店汇总】\n{df_store.to_string(index=False)}\n\n"
        f"【各平台汇总】\n{df_plat.to_string(index=False)}"
    )
    prompt = f"""你是一位拥有 15 年连锁即时零售经验的首席运营官（COO）。
请严格基于以下 Python 精准核算出的经营数据，撰写一份简洁、犀利、可直接发在管理层群里的《门店经营诊断日报》，包含：
1. 核心经营总览与标杆门店表扬（用具体数字说话）
2. 红灯预警门店深度诊断（指出具体亏损/低毛利门店及可能根因：如低客单价、高补贴、平台扣点过高等）
3. 明日可立即落地的 3 条提利动作清单（具体到动作）

【精准核算数据】
{summary_text}
"""
    with st.spinner("AI 经营总监正在分析全渠道数据并撰写诊断日报..."):
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
    st.markdown(resp.choices[0].message.content)
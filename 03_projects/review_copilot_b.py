import io
import os
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

st.set_page_config(page_title="AI 差评诊断与高情商回复神器", page_icon="💬", layout="wide")
load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    timeout=60.0,    # 最多耐心等待 60 秒
    max_retries=3,   # 遇到网络抖动自动静默重试 3 次！
)
model_name = os.getenv("MODEL_NAME")

DEFAULT_POLICY = """1. 漏发/错发/破损：第一时间诚恳致歉，承诺立刻安排补发或按实付金额原路退款，并额外赠送 5 元无门槛关怀券。
2. 配送超时：先安抚情绪，说明已第一时间向配送站点反馈核查，绝不甩锅，赠送 3 元优惠券表歉意，不随意承诺全额免单。
3. 商品品质/临期质疑：高度重视，承诺立即下架核查同批次商品，支持无条件退换并由店长亲自跟进。
4. 语气要求：温暖、真诚、像真人店长说话，严禁机械套话，每条回复控制在 60-110 字。"""

def build_demo_reviews():
    return pd.DataFrame([
        {"门店名称": "五道口校园店", "平台": "美团闪购", "星级": 1, "评价内容": "买了一箱牛奶和两包纸巾，结果只送了纸巾，牛奶压根没放进袋子里！打门店电话还占线，太离谱了！"},
        {"门店名称": "五道口校园店", "平台": "淘宝闪购", "星级": 2, "评价内容": "冰红茶瓶子压瘪漏了一袋子，连带旁边买的饼干盒子都浸湿了，包装能不能走点心？"},
        {"门店名称": "西单旗舰店",   "平台": "美团闪购", "星级": 2, "评价内容": "显示 30 分钟送达，足足等了 1 小时 10 分钟才到，冰棍都化了一半！"},
        {"门店名称": "朝阳大悦城店", "平台": "京东秒送", "星级": 5, "评价内容": "包装特别严实，还放了冰袋，送来冰冰凉凉的，下次还买！"},
        {"门店名称": "西单旗舰店",   "平台": "京东秒送", "星级": 1, "评价内容": "看了一下生产日期，这盒酸奶还有 4 天就过期了，临期品也不提前写清楚，差评！"},
        {"门店名称": "五道口校园店", "平台": "美团闪购", "星级": 1, "评价内容": "下单两瓶洗发水少发了一瓶，核对小票也是少拿了，急着要用真是无语。"},
    ])

def analyze_batch_reviews(df_in, policy):
    """1 次请求批量打包分析全部评价（速度提 5 倍 + 省 60% 费用！）"""
    items = [
        {
            "id": int(idx),
            "门店名称": str(row.get("门店名称", "默认门店")),
            "星级": int(row.get("星级", 3)),
            "评价内容": str(row.get("评价内容", "")),
        }
        for idx, row in df_in.iterrows()
    ]
    sys_prompt = f"""你是资深连锁零售客服总监。请严格遵守【商家售后底线规则】，批量分析输入列表中的每一条顾客评价，
并严格输出合法 JSON 对象：{{"results": [ ... ]}}。
results 数组每一项按原顺序包含：
- "id": 原整数编号
- "情感倾向": "差评 / 中评 / 好评"（三选一）
- "核心痛点分类": "漏发少件 / 包装破损 / 配送超时 / 品质临期 / 服务态度 / 正面表扬"（六选一）
- "紧急程度": "高 / 中 / 低"（三选一）
- "内部整改建议": "给店长的一句话动作（不超过 20 字）"
- "高情商回复话术": "直接可发给顾客的真诚回复（严守底线，60-110 字）"

【商家售后底线规则】
{policy}
"""
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)["results"]

def export_review_excel(df_res, df_pain):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_res.to_excel(writer, sheet_name="AI高情商回复与归因明细", index=False)
        df_pain.to_excel(writer, sheet_name="差评痛点分类统计", index=False)
    return buf.getvalue()

# ==========================================
# 侧边栏：导入评价表 + 可随时修改的商家售后底线规则
# ==========================================
with st.sidebar:
    st.header("📥 1. 导入顾客评价表")
    uf = st.file_uploader("上传 Excel / CSV（需含：门店名称、星级、评价内容）", type=["xlsx", "csv"])
    use_demo = st.checkbox("使用 6 条真实感即时零售评价体验", value=(uf is None))

    st.divider()
    st.header("📜 2. 商家售后补偿底线（防 AI 乱赔钱）")
    policy_text = st.text_area("随时修改你们店的真实赔付规则：", value=DEFAULT_POLICY, height=220)

df_input = None
if uf and not use_demo:
    df_input = pd.read_csv(uf) if uf.name.lower().endswith(".csv") else pd.read_excel(uf, engine="openpyxl")
elif use_demo:
    df_input = build_demo_reviews()

# ==========================================
# 主界面：原始评价预览 + 一键批量 AI 归因与写回复
# ==========================================
st.title("💬 AI 客户差评批量归因诊断 & 高情商回复神器")
st.caption("严守商家赔付底线 + 拒绝冷冰冰机器人模板 + 自动揪出差评重灾区门店与高频痛点")

if df_input is None or df_input.empty:
    st.info("请在左侧上传评价表，或勾选使用模拟数据体验。")
    st.stop()

st.subheader(f"📋 待处理顾客评价预览（共 {len(df_input)} 条）")
st.dataframe(df_input, use_container_width=True)

if st.button("🚀 一键批量诊断痛点 + 生成高情商回复话术", type="primary"):
    try:
        with st.spinner("AI 客服总监正在 1 次打包精读全部评价（约 5-10 秒）..."):
            batch_out = analyze_batch_reviews(df_input, policy_text)
        res_map = {item["id"]: item for item in batch_out}
        enriched = []
        for idx, row in df_input.iterrows():
            merged = dict(row)
            merged.update(res_map.get(int(idx), {}))
            enriched.append(merged)
        st.session_state["review_results"] = pd.DataFrame(enriched)
    except Exception as e:
        st.error(f"网络连接 DeepSeek 失败：{e}\n\n💡 排查建议：请检查是否开启了全局海外代理导致国内接口绕路超时，切换规则模式或稍后重试。")

if "review_results" in st.session_state:
    df_res = st.session_state["review_results"]
    bad_df = df_res[df_res["情感倾向"] != "好评"]

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("已分析评价总数", len(df_res))
    c2.metric("需重点处理中差评", len(bad_df))
    top_pain = bad_df["核心痛点分类"].mode()[0] if not bad_df.empty else "无"
    c3.metric("头号差评元凶", top_pain)

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("🔍 中差评核心痛点分布")
        pain_counts = bad_df["核心痛点分类"].value_counts().reset_index()
        pain_counts.columns = ["痛点分类", "发生次数"]
        st.bar_chart(pain_counts.set_index("痛点分类"))
    with col_r:
        st.subheader("🏪 中差评重灾区门店排行")
        store_bad = bad_df["门店名称"].value_counts().reset_index()
        store_bad.columns = ["门店名称", "中差评数"]
        st.bar_chart(store_bad.set_index("门店名称"))

    st.subheader("✨ AI 生成的高情商回复话术（可直接复制粘贴或导出 Excel）")
    st.dataframe(
        df_res[["门店名称", "星级", "核心痛点分类", "紧急程度", "内部整改建议", "高情商回复话术"]],
        use_container_width=True,
    )

    excel_data = export_review_excel(df_res, pain_counts)
    st.download_button(
        label="⬇️ 一键下载《AI高情商回复与差评归因报告.xlsx》",
        data=excel_data,
        file_name="AI高情商回复与差评归因报告.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
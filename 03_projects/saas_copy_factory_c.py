import os
import json
import uuid
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

st.set_page_config(page_title="爆款营销 AI 工厂（商业卡密版 SaaS）", page_icon="💰", layout="wide")
load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    timeout=60.0,
    max_retries=3,
)
model_name = os.getenv("MODEL_NAME")
LICENSE_FILE = "03_projects/license_db.json"
ADMIN_SECRET = "admin888"  # 站长发卡后台密码（上公网前记得改掉！）

# ==========================================
# 1. 卡密授权与计次扣费数据库（本地 JSON，后续可无缝升级 Supabase）
# ==========================================
def load_licenses():
    if not os.path.exists(LICENSE_FILE):
        init_db = {
            "VIP-DEMO-2026": {"owner": "体验演示客户", "credits": 10, "used": 0},
            "PRO-STORE-888": {"owner": "付费商家月卡", "credits": 100, "used": 0},
        }
        save_licenses(init_db)
        return init_db
    with open(LICENSE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_licenses(db):
    with open(LICENSE_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)

# ==========================================
# 2. 侧边栏：买家卡密登录区 + 站长隐藏发卡后台
# ==========================================
db = load_licenses()

with st.sidebar:
    st.header("🔑 会员卡密激活入口")
    user_key = st.text_input("请输入您的授权卡密：", value="VIP-DEMO-2026").strip()

    key_info = db.get(user_key)
    if key_info:
        st.success(f"欢迎尊贵会员：{key_info['owner']}")
        c1, c2 = st.columns(2)
        c1.metric("剩余可用次数", f"{key_info['credits']} 次")
        c2.metric("累计已使用", f"{key_info['used']} 次")
        if key_info["credits"] <= 0:
            st.error("您的卡密次数已用完，请联系站长微信续费充值！")
    else:
        st.warning("卡密无效！请联系站长购买体验卡（默认测试卡：`VIP-DEMO-2026`）。")

    st.divider()
    with st.expander("🔐 站长发卡后台（仅老板可见）"):
        admin_pwd = st.text_input("输入站长密码：", type="password", placeholder="默认 admin888")
        if admin_pwd == ADMIN_SECRET:
            st.caption("已进入发卡模式 —— 成交一单立刻生成一张新卡密！")
            buyer_name = st.text_input("买家备注（如：微信-王老板）", value="新付费商家")
            grant_credits = st.number_input("充值生成次数", min_value=5, max_value=5000, value=50, step=10)
            if st.button("✨ 立即生成一张新卡密", use_container_width=True):
                new_code = "AI-" + uuid.uuid4().hex[:8].upper()
                db[new_code] = {"owner": buyer_name, "credits": int(grant_credits), "used": 0}
                save_licenses(db)
                st.success(f"发卡成功！请复制发给买家：`{new_code}`（含 {int(grant_credits)} 次额度）")
            st.write("当前全部发卡台账：")
            st.json(db)

# ==========================================
# 3. 主界面：4 合 1 全渠道爆款营销文案工厂
# ==========================================
st.title("💰 爆款商品卖点 & 全渠道营销文案 AI 工厂")
st.caption("商业微 SaaS 样板：1 次输入同时生成「平台高点击标题 + 核心卖点 + 朋友圈私域文案 + 15 秒短视频带货脚本」")

col1, col2 = st.columns(2)
with col1:
    product_name = st.text_input("商品名称", value="零蔗糖冷萃生椰拿铁（整箱 6 瓶装）")
    target_users = st.text_input("目标消费人群", value="25-35 岁怕胖又困的都市上班族 / 熬夜党")
with col2:
    selling_points = st.text_input("核心优势与价格钩子", value="0 蔗糖低卡、海南厚椰乳、闪购 30 分钟冰镇送达、限时买一箱省 12 元")
    promo_scene = st.selectbox("当前营销场景", ["工作日午后提神", "周末宅家囤货", "换季/降温刚需", "新店开业引流"])

can_run = bool(key_info and key_info["credits"] > 0)

if st.button("🚀 消耗 1 次额度，一键生成 4 合 1 全渠道爆款营销包", type="primary", disabled=not can_run):
    sys_prompt = """你是顶级电商与即时零售操盘手，深谙爆款转化心理学。
请根据用户提供的商品信息，严格输出合法 JSON 对象，包含以下 4 个字段：
{
  "平台高点击标题": ["提供 3 个适合美团闪购/淘宝/京东的高搜索高点击标题（每个 20-30 字）"],
  "详情页三大卖点": ["3 条直击痛点的短平快卖点（每条带【四字标签】开头）"],
  "朋友圈私域种草文案": "适合店长发微信群/朋友圈的高转化短文案（80-130 字，带 Emoji 和紧迫感行动指令）",
  "15秒短视频带货脚本": "包含【0-3秒黄金钩子】【4-10秒卖点画面】【11-15秒逼单指令】的口播脚本"
}"""
    user_payload = (
        f"商品：{product_name}\n目标人群：{target_users}\n"
        f"优势与价格：{selling_points}\n场景：{promo_scene}"
    )
    try:
        with st.spinner("顶级营销 AI 正在为您定制 4 合 1 爆款素材包..."):
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_payload},
                ],
                temperature=0.85,  # 创意文案提高温度，出金句！
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)

        # 只有真正生成成功才扣减 1 次额度（公平计费！）
        db[user_key]["credits"] -= 1
        db[user_key]["used"] += 1
        save_licenses(db)
        st.session_state["copy_result"] = data
        st.rerun()
    except Exception as e:
        st.error(f"生成失败（本次未扣减您的额度）：{e}")

if "copy_result" in st.session_state:
    res = st.session_state["copy_result"]
    st.divider()
    t1, t2, t3, t4 = st.tabs(["🏷️ 平台高点击标题", "⚡ 详情页三大卖点", "📱 朋友圈/社群文案", "🎬 15 秒短视频脚本"])

    with t1:
        for idx, title in enumerate(res.get("平台高点击标题", []), start=1):
            st.info(f"**方案 {idx}：** {title}")
    with t2:
        for pt in res.get("详情页三大卖点", []):
            st.success(pt)
    with t3:
        st.text_area("直接复制发微信群 / 朋友圈：", value=res.get("朋友圈私域种草文案", ""), height=160)
    with t4:
        st.markdown(res.get("15秒短视频带货脚本", ""))

    # 支持客户一键导出整套营销包文档
    md_export = (
        f"# {product_name} — 全渠道爆款营销包\n\n"
        f"## 1. 平台高点击标题\n" + "\n".join(f"- {x}" for x in res.get("平台高点击标题", [])) + "\n\n"
        f"## 2. 详情页三大卖点\n" + "\n".join(f"- {x}" for x in res.get("详情页三大卖点", [])) + "\n\n"
        f"## 3. 朋友圈 / 社群种草文案\n{res.get('朋友圈私域种草文案', '')}\n\n"
        f"## 4. 15 秒短视频带货脚本\n{res.get('15秒短视频带货脚本', '')}\n"
    )
    st.download_button(
        label="⬇️ 一键下载整套 4 合 1 营销文案包 (.md)",
        data=md_export.encode("utf-8"),
        file_name=f"{product_name}_营销包.md",
        mime="text/markdown",
    )
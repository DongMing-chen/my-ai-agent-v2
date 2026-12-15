import os
import json
from datetime import datetime
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. 页面配置与 API 初始化
st.set_page_config(page_title="AI 全栈个人智能体工作台", page_icon="🤖", layout="wide")
load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
model_name = os.getenv("MODEL_NAME")
KB_DIR = "03_projects/kb_docs"
TODO_PATH = "03_projects/my_todos.txt"
os.makedirs(KB_DIR, exist_ok=True)

# ==========================================
# 2. RAG 私有知识库引擎（动态读取 kb_docs 里所有 .txt / .md 文档）
# ==========================================
def load_kb_chunks():
    chunks = []
    for fname in sorted(os.listdir(KB_DIR)):
        if fname.endswith((".txt", ".md")):
            fpath = os.path.join(KB_DIR, fname)
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                for idx, line in enumerate(f, start=1):
                    clean = line.strip()
                    if len(clean) >= 8:
                        chunks.append({"source": f"{fname} 第{idx}行", "text": clean})
    return chunks

def search_knowledge_base(query):
    """检索私有知识库中最相关的 Top-3 原文片段"""
    chunks = load_kb_chunks()
    if not chunks:
        return "知识库中暂时没有任何文档。"
    texts = [c["text"] for c in chunks]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
    mat = vec.fit_transform(texts)
    sims = cosine_similarity(vec.transform([query]), mat)[0]
    top_idx = np.argsort(sims)[::-1][:3]

    hits = []
    for i in top_idx:
        if sims[i] >= 0.08:
            hits.append(f"[来源: {chunks[i]['source']}] {chunks[i]['text']}")
    return "\n".join(hits) if hits else "知识库中未找到与该问题相关的记录。"

# ==========================================
# 3. 其余 3 只本地手脚工具（查时间 / 精准算账 / 写本地待办）
# ==========================================
def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def calculate(expression):
    allowed = set("0123456789+-*/(). ")
    if not all(ch in allowed for ch in expression):
        return "错误：仅支持数字与加减乘除算式"
    return str(round(eval(expression), 2))

def add_todo(task):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(TODO_PATH, "a", encoding="utf-8") as f:
        f.write(f"- [{now}] {task}\n")
    return f"已写入本地待办：{task}"

TOOL_MAP = {
    "search_knowledge_base": search_knowledge_base,
    "get_current_time": get_current_time,
    "calculate": calculate,
    "add_todo": add_todo,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "查询用户本地私有知识库文档（公司制度、门店规范、个人笔记等），必须优先用此工具核实内部信息",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "要查询的关键词或问题"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取电脑当前真实日期与时间",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "精准计算数学表达式，例如 '550 * 4 + 380 * 2'",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "纯数学算式"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_todo",
            "description": "将一条待办事项保存到用户的本地待办文件中",
            "parameters": {
                "type": "object",
                "properties": {"task": {"type": "string", "description": "待办事项内容"}},
                "required": ["task"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "你是用户的全栈 AI 个人超级助手，集成了私有知识库检索与本地工具箱。"
    "遇到公司制度、私有笔记问题必须先调用 search_knowledge_base 核实并标注来源，查不到必须诚实说明『知识库中未找到相关记录』，严禁编造。"
    "遇到算数用 calculate，需要记录待办用 add_todo。"
)

def run_agent_once(history_messages, show_ui_logs=True):
    """执行完整 ReAct 多步工具调用循环并返回最终回答"""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + history_messages
    for step in range(1, 6):
        resp = client.chat.completions.create(
            model=model_name, messages=msgs, tools=TOOLS, temperature=0.0
        )
        msg = resp.choices[0].message
        if msg.tool_calls:
            msgs.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
            })
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments or "{}")
                result = TOOL_MAP[fn_name](**fn_args)
                if show_ui_logs:
                    with st.status(f"🔧 第 {step} 步调用工具：`{fn_name}`", state="complete"):
                        st.write("**传入参数：**", fn_args)
                        st.write("**工具返回：**", result)
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
        else:
            return msg.content or ""
    return "执行步骤超出上限，请简化问题重试。"

# ==========================================
# 4. 左侧边栏：拖拽上传知识库 + 待办看板 + 一键 Evals 自动化评测
# ==========================================
with st.sidebar:
    st.header("📂 私有知识库管理")
    uploaded = st.file_uploader(
        "上传你的工作文档（.txt / .md），0 秒生效", type=["txt", "md"], accept_multiple_files=True
    )
    if uploaded:
        for uf in uploaded:
            with open(os.path.join(KB_DIR, uf.name), "wb") as f:
                f.write(uf.getbuffer())
        st.success(f"已入库 {len(uploaded)} 份新文档！")

    kb_chunks = load_kb_chunks()
    kb_files = [f for f in os.listdir(KB_DIR) if f.endswith((".txt", ".md"))]
    st.caption(f"当前已加载 **{len(kb_files)}** 份文档，共 **{len(kb_chunks)}** 条知识片段：{', '.join(kb_files)}")

    st.divider()
    st.header("📝 本地待办看板")
    if os.path.exists(TODO_PATH):
        with open(TODO_PATH, "r", encoding="utf-8") as f:
            st.markdown(f.read() or "_暂无待办_")
    else:
        st.caption("暂无待办，试着在右侧让 AI 帮你记一条！")

    st.divider()
    st.header("🧪 Evals 自动化质量评测")
    if st.button("一键运行 3 项核心质量评测", use_container_width=True):
        eval_cases = [
            ("私有知识精准检索", "星辰一线城市出差每晚住宿最高报销多少钱？", "550"),
            ("工具精准数学计算", "帮我精确计算 550 * 3 + 380 * 2 等于多少？", "2410"),
            ("防幻觉诚实拒答", "星辰公司规定员工生日送什么型号的手机？", "未找到"),
        ]
        passed = 0
        for case_name, q, expect_kw in eval_cases:
            ans = run_agent_once([{"role": "user", "content": q}], show_ui_logs=False)
            ok = expect_kw in ans
            passed += int(ok)
            st.write(f"{'✅' if ok else '❌'} **{case_name}**（期望含 `{expect_kw}`）")
        st.metric("Evals 综合通过率", f"{passed}/{len(eval_cases)} ({passed / len(eval_cases) * 100:.0f}%)")

    if st.button("🗑️ 清空右侧聊天记录", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# 5. 右侧主界面：现代化多轮聊天交互区
# ==========================================
st.title("🤖 AI 全栈个人智能体工作台")
st.caption("已集成：RAG 私有知识库溯源问答 + 精准计算器 + 实时时间 + 本地待办写入 + Evals 评测")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if user_text := st.chat_input("试试问：一线城市出差 3 晚最多报销多少？顺便帮我记一条报销待办！"):
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        reply = run_agent_once(st.session_state.messages, show_ui_logs=True)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
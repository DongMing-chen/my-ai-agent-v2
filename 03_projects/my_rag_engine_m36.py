import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
model_name = os.getenv("MODEL_NAME")

# ==========================================
# 第 1 步：自动生成两份“DeepSeek 没学过”的企业内部私有文档
# ==========================================
os.makedirs("03_projects/kb_docs", exist_ok=True)

doc1 = """【星辰门店运营手册】
1. 门店营业时间：工作日 08:30-21:30，周末及法定节假日 09:30-22:30。
2. 迟到扣款规则：每月允许 2 次 10 分钟内弹性打卡；单次迟到超过 15 分钟扣 50 元，超过 30 分钟按半天事假处理。
3. 会员退换货政策：星辰黑金会员享受 30 天无理由退换，普通会员为 7 天无理由退换；生鲜饮品开封后非质量问题不予退换。
"""

doc2 = """【星辰内部差旅与副业激励制度】
1. 差旅住宿报销上限：一线城市每晚最高报销 550 元，二三线城市每晚最高报销 380 元，需凭电子发票在 7 个工作日内提交财务。
2. AI 提效创新奖：员工凡用 Python 或 AI 工具帮团队每周节省 5 小时以上重复劳动，经核实一次性奖励 2000 元现金并记年度加分。
"""

with open("03_projects/kb_docs/门店运营手册.txt", "w", encoding="utf-8") as f:
    f.write(doc1)
with open("03_projects/kb_docs/差旅与激励制度.txt", "w", encoding="utf-8") as f:
    f.write(doc2)

# ==========================================
# 第 2 步：文档加载与切片（Chunking）—— 每段贴上“出处身份证”
# ==========================================
chunks = []
for filename in os.listdir("03_projects/kb_docs"):
    if filename.endswith(".txt") or filename.endswith(".md"):
        path = os.path.join("03_projects/kb_docs", filename)
        with open(path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                clean = line.strip()
                if len(clean) >= 10:
                    chunks.append({"source": f"{filename} 第{line_idx}行", "text": clean})

print(f"知识库构建完成！共切分出 {len(chunks)} 条带溯源标签的知识片段。\n")

# ==========================================
# 第 3 步：建立向量索引 + 1F 余弦相似度 Top-K 召回引擎
# ==========================================
corpus_texts = [c["text"] for c in chunks]
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
chunk_vectors = vectorizer.fit_transform(corpus_texts)

def retrieve_top_k(query, top_k=2, min_score=0.08):
    """计算提问与所有知识片段的余弦相似度，捞出最相关的 Top-K 原文"""
    query_vec = vectorizer.transform([query])
    sims = cosine_similarity(query_vec, chunk_vectors)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]

    hits = []
    for idx in top_indices:
        if sims[idx] >= min_score:
            hits.append({
                "source": chunks[idx]["source"],
                "text": chunks[idx]["text"],
                "score": float(sims[idx]),
            })
    return hits

# ==========================================
# 第 4 步：RAG 开卷问答引擎（检索 -> 拼装资料 -> 严令溯源与防幻觉）
# ==========================================
def ask_rag(question):
    print(f"用户提问：{question}")
    hits = retrieve_top_k(question, top_k=2)

    if not hits:
        print("检索结果：未匹配到相关内部文档。")
        print("RAG 回答：知识库中未找到相关记录。\n")
        return

    print("检索到的参考片段：")
    context_lines = []
    for h in hits:
        print(f"   - [相似度 {h['score']:.2f}] ({h['source']}) {h['text']}")
        context_lines.append(f"[来源: {h['source']}] {h['text']}")
    context_block = "\n".join(context_lines)

    rag_prompt = f"""你是一位严谨的企业知识库问答助手。请严格遵循以下规则：
1. 只能根据下方【参考资料】中的事实回答问题，严禁猜测或编造资料里没写的内容。
2. 回答结尾必须用括号标明引用来源，例如（来源：xxx）。
3. 如果【参考资料】中没有回答该问题所需的信息，必须直接回复：“知识库中未找到相关记录。”

【参考资料】
{context_block}

【用户问题】
{question}
"""
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": rag_prompt}],
        temperature=0.0,
    )
    print(f"RAG 回答：{resp.choices[0].message.content.strip()}\n")

# ==========================================
# 第 5 步：3 道严苛考题验收（2 道内部制度题 + 1 道防幻觉陷阱题！）
# ==========================================
ask_rag("星辰黑金会员可以多少天无理由退换？如果迟到 20 分钟扣多少钱？")
ask_rag("员工用 AI 帮团队每周省 6 小时，能拿多少奖金？")
ask_rag("星辰公司员工每年有多少天带薪年假？")
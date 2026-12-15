import os
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. 企业级滑动窗口重叠切片（防止关键条款被拦腰斩断！）
# ==========================================
def sliding_window_chunks(text, source_name, chunk_size=220, overlap=40):
    clean_text = re.sub(r"\s+", " ", text).strip()
    if not clean_text:
        return []
    if len(clean_text) <= chunk_size:
        return [{"source": source_name, "text": clean_text}]

    chunks = []
    step = max(1, chunk_size - overlap)
    for idx, start in enumerate(range(0, len(clean_text), step), start=1):
        piece = clean_text[start : start + chunk_size]
        if len(piece) >= 15:
            chunks.append({"source": f"{source_name} [切片#{idx}]", "text": piece})
        if start + chunk_size >= len(clean_text):
            break
    return chunks

# ==========================================
# 2. 全格式办公文档解析器（PDF / Word / Excel / TXT / MD）
# ==========================================
def parse_any_file(filepath):
    fname = os.path.basename(filepath)
    ext = os.path.splitext(fname)[1].lower()
    chunks = []

    if ext == ".pdf":
        # PDF 按页解析，保留精确页码溯源！
        reader = PdfReader(filepath)
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            chunks.extend(sliding_window_chunks(page_text, f"{fname} 第{page_num}页"))

    elif ext == ".docx":
        # Word 同时提取正文段落 + 文档内嵌表格！
        doc = Document(filepath)
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for tbl in doc.tables:
            for row in tbl.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    parts.append(row_txt)
        chunks.extend(sliding_window_chunks("\n".join(parts), fname))

    elif ext in (".xlsx", ".xls"):
        # Excel 读取所有工作表，生成业务摘要 + 逐行结构化数据
        sheets = pd.read_excel(filepath, sheet_name=None, engine="openpyxl")
        for sheet_name, df in sheets.items():
            if df.empty:
                continue
            cols = ", ".join(map(str, df.columns))
            rows_text = [f"工作表【{sheet_name}】共 {len(df)} 行，字段：{cols}"]
            for _, row in df.iterrows():
                row_str = "，".join(f"{col}={row[col]}" for col in df.columns)
                rows_text.append(row_str)
            chunks.extend(sliding_window_chunks("；".join(rows_text), f"{fname} [{sheet_name}]", chunk_size=300, overlap=50))

    elif ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            chunks.extend(sliding_window_chunks(f.read(), fname))

    return chunks

# ==========================================
# 3. 双路混合检索引擎（Hybrid Search：字符向量 + 关键词命中加权）
# ==========================================
class HybridKnowledgeBase:
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.chunks = []
        self.vectorizer = None
        self.matrix = None
        self.refresh()

    def refresh(self):
        self.chunks = []
        os.makedirs(self.folder_path, exist_ok=True)
        for fname in sorted(os.listdir(self.folder_path)):
            fpath = os.path.join(self.folder_path, fname)
            if os.path.isfile(fpath) and not fname.startswith("~$"):
                self.chunks.extend(parse_any_file(fpath))
        if self.chunks:
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
            self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])

    def search(self, query, top_k=4, min_score=0.06):
        if not self.chunks or self.matrix is None:
            return []
        vec_sims = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        # 关键词精确命中加分（提取查询里的中文词块与数字）
        keywords = re.findall(r"[\u4e00-\u9fa5]{2,}|\d+", query)
        hybrid_scores = []
        for idx, base_sim in enumerate(vec_sims):
            txt = self.chunks[idx]["text"]
            kw_bonus = sum(1 for kw in keywords if kw in txt) / max(len(keywords), 1)
            score = 0.65 * float(base_sim) + 0.35 * kw_bonus
            hybrid_scores.append((score, idx))

        hybrid_scores.sort(reverse=True)
        results = []
        for score, idx in hybrid_scores[:top_k]:
            if score >= min_score:
                results.append({
                    "source": self.chunks[idx]["source"],
                    "text": self.chunks[idx]["text"],
                    "score": round(score, 3),
                })
        return results

# ==========================================
# 4. 商业实战自测：跨 Word 合同 + Excel 经营表联动推理！
# ==========================================
if __name__ == "__main__":
    KB_V2_DIR = "03_projects/kb_v2"
    os.makedirs(KB_V2_DIR, exist_ok=True)

    # (1) 自动生成 1 份真实 Word 合同 (.docx)
    doc = Document()
    doc.add_heading("星辰品牌 2026 加盟商阶梯返点协议", level=1)
    doc.add_paragraph("第一条：单店月度总营收达到 10 万元（含）至 20 万元，总部按当月营收的 5% 给予现金返点激励。")
    doc.add_paragraph("第二条：单店月度总营收超过 20 万元，总部按当月营收的 8% 给予顶级阶梯返点，并免除次月品牌管理费。")
    doc.add_paragraph("第三条：所有返点均在次月 10 日前由财务部复核并打入加盟商对公账户。")
    doc.save(os.path.join(KB_V2_DIR, "加盟商返点协议.docx"))

    # (2) 自动生成 1 份真实 Excel 门店营收表 (.xlsx)
    df_sales = pd.DataFrame([
        {"门店名称": "朝阳大悦城店", "12月营收(万元)": 24.5, "门店店长": "王强"},
        {"门店名称": "西单旗舰店",   "12月营收(万元)": 15.0, "门店店长": "李敏"},
        {"门店名称": "五道口校园店", "12月营收(万元)": 8.2,  "门店店长": "赵磊"},
    ])
    df_sales.to_excel(os.path.join(KB_V2_DIR, "12月门店营收表.xlsx"), index=False)

    # (3) 启动商业级全格式混合检索引擎！
    kb = HybridKnowledgeBase(KB_V2_DIR)
    print(f"全格式知识库解析完成！共入库 {len(kb.chunks)} 条重叠知识切片：\n")
    for c in kb.chunks:
        print(f"  - [{c['source']}] {c['text'][:65]}...")

    # (4) 让 DeepSeek 跨 Word 合同 + Excel 报表做精准财务核算！
    load_dotenv()
    client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
    question = "结合加盟商返点协议和 12 月门店营收表，列出每家门店的返点比例以及应发放的具体返点金额（万元），并注明数据来源。"
    hits = kb.search(question, top_k=4)
    context = "\n".join(f"[来源: {h['source']}] {h['text']}" for h in hits)

    resp = client.chat.completions.create(
        model=os.getenv("MODEL_NAME"),
        messages=[{"role": "user", "content": f"请严格依据下方多格式企业资料作答：\n{context}\n\n问题：{question}"}],
        temperature=0.0,
    )
    print("\n=== 跨 Word + Excel 商业联动核算结果 ===")
    print(resp.choices[0].message.content)
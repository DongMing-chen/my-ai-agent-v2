import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
model_name = os.getenv("MODEL_NAME")

prompt = "用一句不超过 15 个字的话，给一家教普通人用 AI 做副业提效的工作室起个品牌口号。"

for temp, desc in [
    (0.0, "极度冷静学霸模式 (Temperature=0.0)"),
    (1.3, "微醺创意诗人模式 (Temperature=1.3)"),
]:
    print(f"\n=== {desc}（连问 3 次看稳定性 vs 脑洞）===")
    for i in range(1, 4):
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
        )
        print(f"  第 {i} 次：{resp.choices[0].message.content.strip()}")
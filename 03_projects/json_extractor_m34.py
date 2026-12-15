import os
import json
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
model_name = os.getenv("MODEL_NAME")

# 1. 系统级 Prompt：角色 + 字段规范 + 防幻觉红线 + Few-shot 示范样板
SYSTEM_PROMPT = """你是一位严谨的企业工单信息提取引擎。
请从杂乱的客户反馈中提取以下字段，并严格只输出合法的 JSON 对象（不要输出任何多余解释）：
{
  "客户姓名": "字符串，若未提及填 null",
  "门店或产品": "字符串，若未提及填 null",
  "情绪倾向": "正面 / 中性 / 负面（三选一）",
  "核心诉求": "不超过 15 字的精炼总结",
  "紧急程度": "高 / 中 / 低（三选一）"
}

参考示范输入：“我是张伟，昨天在朝阳店买的咖啡洒了半杯，客服半天不理人，赶紧给我退款！”
参考示范输出：{"客户姓名": "张伟", "门店或产品": "朝阳店-咖啡", "情绪倾向": "负面", "核心诉求": "咖啡洒漏且客服响应慢，要求退款", "紧急程度": "高"}
"""

# 2. 模拟 3 条真实工作里乱七八糟的微信/工单留言
raw_messages = [
    "你好，我是李敏，上周在西单旗舰店体验了你们新出的 AI 办公课，老师讲得超清楚，效率翻倍，点赞！",
    "气死我了！昨晚下单的会员年卡到现在还没到账，单号也查不到，马上就要用，急急急！",
    "请问一下你们周末营业时间是几点到几点呀？想带朋友过来看看。",
]

results = []
total_prompt_tokens = 0
total_completion_tokens = 0

print("=== 开始批量结构化提取（JSON Mode + Temperature=0.0）===\n")
for idx, text in enumerate(raw_messages, start=1):
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        temperature=0.0,                         # 数据提取必设 0.0，稳如磐石！
        response_format={"type": "json_object"}, # 强制锁死输出纯 JSON！
    )
    parsed = json.loads(resp.choices[0].message.content)  # 直接秒变 Python 字典！
    results.append(parsed)

    # 精准记录 Token 消耗
    usage = resp.usage
    total_prompt_tokens += usage.prompt_tokens
    total_completion_tokens += usage.completion_tokens
    print(f"第 {idx} 条提取成功：{parsed}")

# 3. 一键导出为可直接用 Excel 打开的整齐报表！
df = pd.DataFrame(results)
df.to_csv("03_projects/customer_tickets_clean.csv", index=False, encoding="utf-8-sig")

# 4. 实时成本账本（按常规参考价估算）
est_cost_yuan = (total_prompt_tokens * 2 + total_completion_tokens * 8) / 1_000_000
print("\n=== 批量汇总报表预览 ===")
print(df)
print("\n报表已导出：03_projects/customer_tickets_clean.csv")
print(f"本次消耗 Token：输入 {total_prompt_tokens} + 输出 {total_completion_tokens} = {total_prompt_tokens + total_completion_tokens}")
print(f"估算总成本仅约：{est_cost_yuan:.5f} 元人民币（几厘钱搞定 3 条杂乱工单！）")
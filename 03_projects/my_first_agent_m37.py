import os
import json
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
model_name = os.getenv("MODEL_NAME")

# ==========================================
# 第 1 步：给 AI 打造 3 只真实的本地“手脚”（Python 工具函数）
# ==========================================
def get_current_time():
    """获取电脑当前的真实日期与时间"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def calculate(expression):
    """精准数学计算器，彻底根治大模型算数犯迷糊"""
    allowed = set("0123456789+-*/(). ")
    if not all(ch in allowed for ch in expression):
        return "错误：仅支持数字与加减乘除运算"
    return str(round(eval(expression), 2))

def add_todo(task):
    """把一条待办事项真正写入本地硬盘文件 my_todos.txt"""
    path = "03_projects/my_todos.txt"
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"- [{now}] {task}\n")
    return f"已成功写入本地文件 {path}：{task}"

TOOL_MAP = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "add_todo": add_todo,
}

# ==========================================
# 第 2 步：写一份“工具说明书”（JSON Schema），告诉大模型有哪些手脚可用
# ==========================================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取电脑当前的真实日期和时间",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "精准计算数学算式，例如 '4800 * (1 - 0.125)'",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "纯数学算式字符串"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_todo",
            "description": "将一条待办事项永久写入用户的本地待办文件 my_todos.txt 中",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "要记录的待办事项内容"}
                },
                "required": ["task"],
            },
        },
    },
]

# ==========================================
# 第 3 步：AI Agent 核心引擎 —— ReAct 自主思考与多步工具调用循环！
# ==========================================
def run_agent(user_goal):
    print(f"用户下达复合任务：{user_goal}\n")
    messages = [
        {"role": "system", "content": "你是一位高效可靠的个人 AI 智能体，请善用工具帮用户一步步彻底完成复合任务。"},
        {"role": "user", "content": user_goal},
    ]

    for step in range(1, 6):  # 最多自主连续行动 5 步，防止死循环
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=TOOLS,
            temperature=0.0,
        )
        msg = resp.choices[0].message

        if msg.tool_calls:
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
            })
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)
                print(f"[第 {step} 步行动] AI 自主决定调用工具：{fn_name}({fn_args})")

                tool_result = TOOL_MAP[fn_name](**fn_args)
                print(f"[观察结果] 工具返回：{tool_result}\n")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(tool_result),
                })
        else:
            print(f"[Agent 最终汇报]：\n{msg.content}")
            break

# 给你的智能体下达一个必须连用 3 个工具的复合业务任务！
run_agent(
    "我这个月接了个 AI 提效私单报价 4800 元，扣除 12.5% 税费和成本后还剩多少净利润？"
    "请先帮我精准算出来，顺便查一下今天日期，再帮我把『跟进私单尾款，预计净赚 XX 元』记到我的本地待办文件里！"
)
import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 从 .env 安全读取你的密钥和平台配置
load_dotenv()
client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
model_name = os.getenv("MODEL_NAME")

# 2. 用“列表装字典”保存多轮聊天记忆，并设定 AI 人设！
messages = [
    {"role": "system", "content": "你是一位幽默、耐心的 AI 私人学习助理，擅长用大白话解答问题。"}
]

print("你的专属 AI 机器人已上线！（输入 quit 退出对话）\n")

# 3. 用 while True 开启连续多轮对话
while True:
    user_input = input("你：").strip()
    if not user_input:
        continue
    if user_input.lower() == "quit":
        print("AI：下次见，继续加油盖楼！")
        break

    messages.append({"role": "user", "content": user_input})

    try:
        # stream=True 开启打字机流式输出效果！
        stream = client.chat.completions.create(
            model=model_name,
            messages=messages,
            stream=True,
        )
        print("AI：", end="", flush=True)
        ai_reply = ""
        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                print(content, end="", flush=True)
                ai_reply += content
        print("\n")

        # 把 AI 的回复也存进记忆，实现真正的连续上下文对话
        messages.append({"role": "assistant", "content": ai_reply})

    except Exception as e:
        print(f"\n调用出错啦：{e}\n")
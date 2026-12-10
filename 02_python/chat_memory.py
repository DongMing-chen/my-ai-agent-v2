# 用“列表装字典”模拟大模型的多轮对话记忆
chat_history = [
    {"role": "AI导师", "content": "你好！今天想学什么 AI 知识？"}
]

# 用 for 循环和 AI 聊 2 轮，每轮都把对话存进记忆列表里
for i in range(2):
    user_msg = input(f"第 {i + 1} 轮，你想对 AI 说：")
    chat_history.append({"role": "明", "content": user_msg})
    chat_history.append({"role": "AI导师", "content": f"收到！你提到了「{user_msg}」，已记入上下文！"})

print("\n--- 完整聊天记忆回放 ---")
print(f"记忆库里一共保存了 {len(chat_history)} 条消息：")

for msg in chat_history:
    print(f"[{msg['role']}]：{msg['content']}")
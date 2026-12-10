name = input("请输入你的昵称：")
hours = float(input("你今天计划学习几小时 AI？（输入纯数字，例如 4）："))
print(f"\n你好，{name}！系统正在评估你的今日学习计划")

if hours >= 4:
    print("高能学霸模式！按这个节奏，3–4 个月就能打通 AI 全栈主干！")
elif hours >= 2:
    print("稳步进阶模式！每天保持这个投入非常扎实！")
elif hours > 0:
    print("轻启动模式！每天不断档就是最大的胜利！")
else:
    print("今天先好好休息，明天满血复活再来盖楼！")
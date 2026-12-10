import random

# 1. 电脑秘密生成一个 1 到 100 之间的随机整数
secret = random.randint(1, 100)
tries = 0  # 记录你一共猜了几次

print("欢迎来到猜数字小游戏！我已经想好了一个 1 到 100 之间的整数。")

# 2. 用 while True 开启循环，直到猜中后用 break 跳出
while True:
    guess = int(input("请输入你猜的数字："))
    tries = tries + 1  # 每猜一次，计数器加 1

    if guess < secret:
        print("猜小了，往大一点猜！")
    elif guess > secret:
        print("猜大了，往小一点猜！")
    else:
        print(f"恭喜猜中！答案就是 {secret}，你一共猜了 {tries} 次！")
        break
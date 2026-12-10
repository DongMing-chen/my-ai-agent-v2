# 用列表保存所有账单，每一笔账单都是一个字典
records = []

def add_record(category, amount, note):
    """添加一笔新消费记录"""
    records.append({"category": category, "amount": amount, "note": note})
    print(f"已记账：[{category}] {amount} 元（{note}）")

def get_total():
    """汇总所有消费金额并返回"""
    total = 0
    for item in records:
        total = total + item["amount"]
    return total

def query_by_category(target_category):
    """按分类查询消费明细并返回该分类小计"""
    print(f"\n--- 分类【{target_category}】消费明细 ---")
    subtotal = 0
    for item in records:
        if item["category"] == target_category:
            print(f"- {item['note']}：{item['amount']} 元")
            subtotal = subtotal + item["amount"]
    return subtotal

# ====== 开始使用我们造好的 3 个函数按钮！======
add_record("餐饮", 28.5, "午饭盖浇饭")
add_record("学习", 49.0, "买 AI 电子书")
add_record("餐饮", 16.0, "冰美式咖啡")
add_record("交通", 6.0, "地铁通勤")
add_record("交通", 777.0, "玩")

all_money = get_total()
print(f"\n目前累计总消费：{all_money} 元")

food_money = query_by_category("餐饮")
print(f"餐饮分类合计：{food_money} 元")
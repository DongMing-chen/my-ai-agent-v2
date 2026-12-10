import json

class ScoreManager:
    """学生成绩管理类（设计图纸）"""

    def __init__(self, filename):
        # 出厂初始化：给“我自己(self)”准备好文件名和空白成绩字典
        self.filename = filename
        self.scores = {}

    def add_score(self, name, score):
        """录入一名学生的成绩"""
        self.scores[name] = score
        print(f"已录入：{name} -> {score} 分")

    def save_to_file(self):
        """把成绩永久存进硬盘的 JSON 文件"""
        with open(self.filename, "w", encoding="utf-8") as f:
            json.dump(self.scores, f, ensure_ascii=False, indent=2)
        print(f"存档成功！文件已保存到：{self.filename}")

    def load_from_file(self):
        """从硬盘重新读档（穿上 try/except 防崩溃护盾）"""
        try:
            with open(self.filename, "r", encoding="utf-8") as f:
                self.scores = json.load(f)
            print("读档成功！当前全部成绩：", self.scores)
        except FileNotFoundError:
            print("提示：还没找到存档文件，将从空白记录开始。")

# ====== 按图纸造出一台真实的成绩管理器 ======
manager = ScoreManager("02_python/scores.json")

manager.add_score("小明", 95)
manager.add_score("小红", 88)
manager.add_score("小刚", 92)

# 1. 永久存档到硬盘
manager.save_to_file()

# 2. 故意清空内存里的数据，模拟关机重启
manager.scores = {}
print("模拟重启清空内存后：", manager.scores)

# 3. 从硬盘重新读档复活！
manager.load_from_file()
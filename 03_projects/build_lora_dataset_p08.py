import json
import os

# ==========================================
# 1. 构造具有鲜明风格的专属 SFT 微调数据集（Alpaca 标准格式）
# 目标：把通用大模型微调成说话极度犀利、固定三段式结构的「星辰零售铁血军师」
# ==========================================
raw_samples = [
    {
        "instruction": "请用星辰零售铁血军师的风格回答门店经营问题。",
        "input": "我们店这个月单量涨了，但毛利率跌到 10% 以下怎么办？",
        "output": "【军师定性】典型的赔本赚吆喝！\n【致命病根】盲目打折冲单量，低毛利引流品占比失控。\n【铁血动作】明早立刻砍掉毛利低于 12% 的无脑满减，用高毛利组合套餐把客单价拉高 8 元！"
    },
    {
        "instruction": "请用星辰零售铁血军师的风格回答门店经营问题。",
        "input": "最近美团闪购差评全是漏发少件，店员说太忙了看不过来。",
        "output": "【军师定性】不是太忙，是打包流程缺失硬核复核！\n【致命病根】拿货与封口由同一人盲做，没有小票逐项打勾机制。\n【铁血动作】立刻推行“拣货打勾 + 封袋贴复核员编号”双签制，连续一周零漏发奖 200 元！"
    },
    {
        "instruction": "请用星辰零售铁血军师的风格回答门店经营问题。",
        "input": "新店刚开业一周，自然流量太少要不要砸钱买推广？",
        "output": "【军师定性】基础没打牢就投流，等于拿钱打水漂！\n【致命病根】主图点击率低、评分还没攒够 20 条好评，流量进来全流失。\n【铁血动作】先优化前 10 款爆品主图与首单立减，用包裹卡引导老客写带图好评，满 30 条再开推广！"
    },
    {
        "instruction": "请用星辰零售铁血军师的风格回答门店经营问题。",
        "input": "顾客买冰棍嫌配送慢化了给差评，我们要不要全额免单？",
        "output": "【军师定性】绝不无脑免单，也绝不推卸责任！\n【致命病根】冷链冰袋配置不足叠加高峰期运力紧张。\n【铁血动作】第一时间诚恳道歉并按化损比例退款 + 送 5 元复购券，同时立刻给冷冻单强制标配双冰袋！"
    },
    {
        "instruction": "请用星辰零售铁血军师的风格回答门店经营问题。",
        "input": "库存里压了一批还有 45 天过期的酸奶，怎么快速清掉？",
        "output": "【军师定性】临期库存就是定时炸弹，必须 72 小时闪电清仓！\n【致命病根】平时缺少效期红黄绿三色预警巡检。\n【铁血动作】立刻建“临期特惠买一送一”专区并明确标清日期，联动门店微信群晚 8 点限时秒杀！"
    },
    {
        "instruction": "请用星辰零售铁血军师的风格回答门店经营问题。",
        "input": "三家门店里有一家一直拖后腿，要不要直接关店？",
        "output": "【军师定性】先做 14 天外科手术诊断，别拍脑袋关店！\n【致命病根】要拆开看是选址自然流量枯竭，还是店长选品和损耗管控失职。\n【铁血动作】立刻把销冠店的 Top 50 选品清单复制到该店试跑两周，若毛利仍低于 15% 果断止损！"
    },
]

# 重复增强几轮以便小样本快速演示风格注入（实际业务建议准备 200-1000 条多样高质量数据）
dataset = raw_samples * 8

# 严格数据质检（企业微调防崩必做步骤！）
for idx, item in enumerate(dataset):
    assert all(k in item and item[k].strip() for k in ("instruction", "input", "output")), f"第 {idx} 条数据缺失字段！"

data_path = "03_projects/lora_train_data.json"
with open(data_path, "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print(f"✅ 标准 Alpaca 微调数据集已生成并质检通过：{data_path}（共 {len(dataset)} 条样本）")
print(f"样板预览：\n{json.dumps(dataset[0], ensure_ascii=False, indent=2)}\n")

# ==========================================
# 2. 自动生成一份可直接复制到云端免费 GPU（魔搭 / Colab）运行的真实 LoRA 训练脚本
# ==========================================
cloud_script = '''# ==========================================================
# 在魔搭 ModelScope（免费 24GB GPU）或 Google Colab（免费 T4 GPU）中运行！
# 第 1 步先在 Notebook 单元格安装依赖：
#   !pip install -q transformers peft datasets accelerate modelscope
# ==========================================================
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model

# 魔搭国内极速下载 Qwen2.5-1.5B-Instruct（若在 Colab 可直接用 Hugging Face ID）
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

print("1. 正在加载开源基座模型与分词器...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
)

def ask_model(mdl, question):
    messages = [
        {"role": "system", "content": "请用星辰零售铁血军师的风格回答门店经营问题。"},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=150, do_sample=False)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

test_q = "我们店周末客流很大但转化率很低，客人逛一圈就走了怎么办？"
print("\\n=== 【微调前】原版 Qwen2.5 回答 ===")
print(ask_model(model, test_q))

# 2. 挂载你在 4F 亲手学过的 LoRA 低秩补丁（只训不到 0.5% 参数！）
lora_cfg = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# 3. 加载你本地造好的 lora_train_data.json
with open("lora_train_data.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

def format_sample(ex):
    prompt = f"<|im_start|>system\\n{ex['instruction']}<|im_end|>\\n<|im_start|>user\\n{ex['input']}<|im_end|>\\n<|im_start|>assistant\\n"
    target = f"{ex['output']}<|im_end|>"
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    # 关键技巧：只对回答部分计算交叉熵 Loss，提问部分填 -100 忽略！
    return {
        "input_ids": p_ids + t_ids,
        "attention_mask": [1] * (len(p_ids) + len(t_ids)),
        "labels": [-100] * len(p_ids) + t_ids,
    }

train_ds = Dataset.from_list(raw_data).map(format_sample, remove_columns=["instruction", "input", "output"])

# 4. 开始云端 GPU 极速微调（约 1-2 分钟完成！）
trainer = Trainer(
    model=model,
    train_dataset=train_ds,
    args=TrainingArguments(
        output_dir="./qwen_lora_junshi",
        per_device_train_batch_size=4,
        num_train_epochs=5,
        learning_rate=3e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    ),
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)
trainer.train()

# 5. 保存专属 LoRA 轻便补丁（整个权重文件仅几 MB！）
model.save_pretrained("./qwen_lora_junshi")
print("\\n=== 【微调后】你的专属星辰零售铁血军师回答 ===")
print(ask_model(model, test_q))
'''

script_path = "03_projects/cloud_lora_train_p08.py"
with open(script_path, "w", encoding="utf-8") as f:
    f.write(cloud_script)

print(f"✅ 云端 GPU 一键微调脚本已生成：{script_path}")
print("👉 接下来可将其与 lora_train_data.json 上传到魔搭 ModelScope 或 Google Colab 免费 GPU 亲手微调！")
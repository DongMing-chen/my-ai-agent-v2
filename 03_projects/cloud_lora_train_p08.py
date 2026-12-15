# ==========================================================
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
print("\n=== 【微调前】原版 Qwen2.5 回答 ===")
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
    prompt = f"<|im_start|>system\n{ex['instruction']}<|im_end|>\n<|im_start|>user\n{ex['input']}<|im_end|>\n<|im_start|>assistant\n"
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
print("\n=== 【微调后】你的专属星辰零售铁血军师回答 ===")
print(ask_model(model, test_q))

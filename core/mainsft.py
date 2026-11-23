from peft import LoraConfig
import argparse
import os
from typing import Optional
import json
from accelerate import logging
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

from trl import (
    DatasetMixtureConfig,
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    SFTTrainer,
    TrlParser,
    get_dataset,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"

model_id = "/mnt/home/user29/model/Llama-2-7b-chat-hf"
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
)

model = AutoModelForCausalLM.from_pretrained(model_id,device_map="auto")
# Create tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)

traindata = load_dataset("json", data_files="/mnt/home/user29/ms1_workspace/trl/data_v0/sft/sft_train.json",split="train")

def formatting_func(example):
    # 使用tokenizer的聊天模板将消息列表格式化为文本
    formatted_text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,  # 这里只格式化，不进行tokenize
        add_generation_prompt=False
    )
    return formatted_text



training_args = SFTConfig(
    max_length=1024,
    output_dir="./ckpt/llama2-main_speedtest/mainsft",
    dataset_text_field="messages",
    num_train_epochs=2,
    gradient_accumulation_steps=4,
    per_device_train_batch_size=8,
    learning_rate=5e-4,
    logging_steps=16,
    save_steps=2000,
    bf16=True, 
    logging_dir="./ckpt/llama2-main_speedtest/mainsft/train.log"
)

# Initialize the SFT trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=traindata,
    eval_dataset= None,
    processing_class=tokenizer,
    peft_config=lora_config,
    formatting_func=formatting_func
)

# Train the model
trainer.train()

# Save and push to Hub
trainer.save_model("./ckpt/llama2-main_speedtest/mainsft/final")

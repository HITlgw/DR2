from peft import LoraConfig
import argparse
import os
from typing import Optional
import json
from accelerate import logging
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
from peft import PeftModel
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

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
model = AutoModelForCausalLM.from_pretrained(model_id,device_map="auto")
peft_adapter_path = "/mnt/home/user29/ms1_workspace/trl/ckpt/llama2-main_v0/maindpo-distingushable-inv/final/policy"
model = PeftModel.from_pretrained(model, peft_adapter_path, is_trainable=True, adapter_name="policy")
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.add_special_tokens = False
ref_model = None

traindata = load_dataset("json", data_files="/mnt/home/user29/ms1_workspace/trl/data_v0/postsft/post_sft_data_noadd.json",split="train")

def formatting_func(example):
    formatted_text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,  # 这里只格式化，不进行tokenize
        add_generation_prompt=False
    )
    return formatted_text


training_args = SFTConfig(
    max_length=1024,
    output_dir="./ckpt/llama2-main_speedtest/postsft-distinguishable-inv-dpo_3e-4",
    dataset_text_field="messages",
    num_train_epochs=5,
    gradient_accumulation_steps=4,
    per_device_train_batch_size=8,
    learning_rate=3e-4,
    logging_steps=16,
    save_steps=1000,
    bf16=True, 
    
)


# Initialize the SFT trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=traindata,
    eval_dataset= None,
    processing_class=tokenizer,
    formatting_func=formatting_func,
)


# Train the model
trainer.train()

# Save and push to Hub
trainer.save_model("./ckpt/llama2-main_speedtest/postsft-distinguishable-inv-dpo_3e-4/final")

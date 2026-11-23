# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# dependencies = [
#     "trl",
#     "peft",
#     "trackio",
#     "kernels",
# ]
# ///

"""
# Full training
```bash
python trl/scripts/dpo.py \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --learning_rate 5.0e-7 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --max_steps 1000 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --eval_strategy steps \
    --eval_steps 50 \
    --output_dir Qwen2-0.5B-DPO \
    --no_remove_unused_columns
```

# LoRA:
```bash
python trl/scripts/dpo.py \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --learning_rate 5.0e-6 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --max_steps 1000 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --eval_strategy steps \
    --eval_steps 50 \
    --output_dir Qwen2-0.5B-DPO \
    --no_remove_unused_columns \
    --use_peft \
    --lora_r 32 \
    --lora_alpha 16
```
"""

import argparse
import os
from typing import Optional

import torch
from accelerate import logging
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from peft import PeftModel
from trl import (
    DatasetMixtureConfig,
    DPOConfig,
    DPOTrainer,
    ModelConfig,
    ScriptArguments,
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

# 少量pre SFT
peft_adapter_path = "/mnt/home/user29/ms1_workspace/trl/ckpt/llama2-main_v0/mainsft/final"

# 先全量SFT
# peft_adapter_path = "/mnt/home/user29/ms1_workspace/trl/ckpt/llama2-main_v0/postsft-inv-ipo_0/final/policy"
model = PeftModel.from_pretrained(model, peft_adapter_path, is_trainable=True, adapter_name="policy")

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.add_special_tokens = False
ref_model = None


model.load_adapter(peft_adapter_path, is_trainable=False, adapter_name="reference")

# Load the dataset
# traindata = load_dataset("json", data_files="/mnt/home/user29/ms1_workspace/trl/data/dpo/maindpo_train.json",split="train")
# traindata = load_dataset("json",data_files="/mnt/home/user29/ms1_workspace/trl/data_v0/dpo/inv_dpo.json", split="train")
traindata = load_dataset("json",data_files="/mnt/home/user29/ms1_workspace/trl/data_v0/dpo/distinguishable_inv_dpo.json", split="train")
training_args = DPOConfig(
    # DPO 核心参数
    beta=0.8,
    max_length =1024,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=5,
    learning_rate=1e-5,
    logging_steps=4,
    save_steps=200,
    output_dir="./ckpt/llama2-main_speedtest/maindpo-distingushable-inv",
    bf16=True, 
    model_adapter_name="policy",
    ref_adapter_name="reference",
    loss_type=["sigmoid","sft"],
    loss_weights=[0.2, 1.0]
)
# Initialize the DPO trainer
trainer = DPOTrainer(
    model,
    ref_model,
    args=training_args,
    train_dataset=traindata,
    processing_class=tokenizer,
)

# Train the model
trainer.train()


trainer.save_model("./ckpt/llama2-main_speedtest/maindpo-distingushable-inv/final")

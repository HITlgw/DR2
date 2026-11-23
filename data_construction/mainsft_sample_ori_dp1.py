import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import numpy as np
import json
from tqdm import tqdm

def calculate_sequence_probability(model, tokenizer, prompt, tar_seq, isprint=False):
    """计算给定prompt下生成tar_seq的条件概率"""
    # 编码整个文本（prompt + tar_seq）
    formatted_input1 = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": tar_seq}], 
        tokenize=True,  # 返回字符串而不是token IDs
        add_generation_prompt=True,  # 不添加生成提示
        return_tensors="pt"
    )
    formatted_input2 = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], 
        tokenize=True,  # 返回字符串而不是token IDs
        add_generation_prompt=True,  # 不添加生成提示
        return_tensors="pt"
    )
    formatted_input1 = formatted_input1.to("cuda")
    # 获取模型输出的logits
    with torch.no_grad():
        outputs = model(formatted_input1)
        logits = outputs.logits[0]  # 形状: (seq_len, vocab_size)
    
    # 计算softmax概率分布
    softmax = torch.nn.Softmax(dim=-1)
    probs = softmax(logits)
    # 计算每个目标token的条件概率
    start_position = len(formatted_input2[0]) -1
    tar_len = len(formatted_input1[0]) - len(formatted_input2[0])
    token_probs = []
    for i in range(tar_len):
        # 模型在位置start_index-1+i预测token start_index+i
        pred_position = start_position + i 
        true_token_id = formatted_input1[0][pred_position+1].item()
        # print(true_token_id)
        if pred_position >= 0:  # 避免负索引
            token_prob = probs[pred_position][true_token_id].item()
            top_prob, top_token_id = torch.max(probs[pred_position], dim=-1)
            if isprint and token_prob < 0.95:
                print("true:" ,true_token_id,tokenizer.decode([true_token_id]), token_prob)
                print("top:", top_token_id.item(),tokenizer.decode([top_token_id.item()]), top_prob.item())
                print("====")
            token_probs.append(token_prob)
        else:
            token_probs.append(0.0)  # 如果索引无效（如prompt为空）
    
    # 计算整个序列的联合概率（乘积）
    joint_prob = np.prod(token_probs) if token_probs else 0.0
    # 计算平均对数概率（困惑度相关）
    # avg_log_prob = np.log(joint_prob) / len(token_probs) if token_probs else -np.inf
    
    return joint_prob

def load_model_and_tokenizer(base_model_name, lora_weights_path=None):
    """加载基础模型和分词器，可选加载LoRA适配器"""
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # 设置填充token
    
    # 加载基础模型（使用float16节省显存）
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=torch.float16,
        device_map="auto",  # 自动选择GPU/CPU
        low_cpu_mem_usage=True
    )
    
    # 如果提供了LoRA权重，加载适配器
    if lora_weights_path:
        model = PeftModel.from_pretrained(model, lora_weights_path)
        # print("LoRA适配器加载成功")
    
    model.eval()  # 设置为评估模式
    return model, tokenizer

with open("/mnt/home/user29/ms1_workspace/memq/output/All_cached_mid_names.json","r") as f:
    mid_names = json.load(f)

def get_name(mid):
    if mid in mid_names:
        return mid_names[mid]
    else:
        raise Exception("no name error")


INPUT_TEMPLATE = """You are given a problem to solve step by step. Each step should begin with either "Find", "Make sure" or "Rank". Finally, you need to output which one is the final answer. The steps should logically follow from one another, where each step builds on the outcome of the previous steps. 
Each step should be simple, clear, and directly related to achieving the overall goal. Some topic entities you can use to start the plan are provided below.

Question:
{question}

Topic Entity:
{topic_entity}

Plan:
"""


# with open("/mnt/home/user29/ms1_workspace/edge_memq/output/midtypedata/merge_train_prompt.json","r") as f:
#     traindata = json.load(f)[15500:]
with open("/mnt/home/user29/ms1_workspace/edge_memq/output/merge_explain_data.json","r") as f:
    traindata = json.load(f)[15500:]

BASE_MODEL = "/mnt/home/user29/model/Llama-2-7b-chat-hf"  # 替换为实际模型路径
# LORA_WEIGHTS = "/mnt/home/user29/ms1_workspace/trl/ckpt/llama2-main_v1/mainsft/checkpoint-1910"  # 可选：指定LoRA权重路径（如"./lora_weights"）
LORA_WEIGHTS = "/mnt/home/user29/ms1_workspace/trl/ckpt/llama2-main_v0/mainsft/final"
model, tokenizer = load_model_and_tokenizer(BASE_MODEL, LORA_WEIGHTS)


# --------------------------原始----------------------------------
for idx, d in enumerate(tqdm(traindata)):
    prompt = INPUT_TEMPLATE.format(question=d['question'], topic_entity="*"+get_name(d['nodeorder'][0])+"*")
    # prompt = d['prompt']
    formatted_input = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], 
        tokenize=True,  # 返回字符串而不是token IDs
        add_generation_prompt=True,  # 不添加生成提示
        return_tensors="pt"
    ).to(model.device)

    samples = []

    with torch.no_grad():
        # greedy
        # outputs = model.generate(
        #     input_ids=formatted_input,
        #     max_new_tokens=1024,
        #     do_sample=False, 
        #     pad_token_id=tokenizer.eos_token_id,
        #     eos_token_id=tokenizer.eos_token_id,
        #     return_dict_in_generate=True,
        # )
        # 
        # outputs = model.generate(
        #     input_ids=formatted_input,
        #     max_new_tokens=1024,
        #     do_sample=False,          # Beam Search 必须关闭采样
        #     num_beams=4,              # Beam 数量
        #     num_return_sequences=4,  # 返回 4 个候选答案
        #     output_scores=True,       # 返回每一步的 logits
        #     return_dict_in_generate=True,  # 返回字典格式的结果
        #     early_stopping=True,
        #     pad_token_id=tokenizer.eos_token_id,
        #     eos_token_id=tokenizer.eos_token_id,
        # )
        # temperature=1 sample
        outputs = model.generate(
            input_ids=formatted_input,
            max_new_tokens=1024,
            do_sample=True,
            temperature = 1,
            num_return_sequences=8,
            output_scores=True,
            return_dict_in_generate=True,
            early_stopping=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    # -------------------------------------------------------------------------------------
    # beam search score
    # sequences = outputs.sequences
    # scores = outputs.scores
    # beam_indices = outputs.beam_indices

    # # 1. 获取输入长度
    # input_len = formatted_input.shape[1]

    # # 2. 将每个步骤的 logits 转换为概率分布（应用 softmax）
    # # scores 是一个元组，长度等于生成步骤数（即序列长度 - 输入长度）
    # probs_per_step = [torch.softmax(step_logits, dim=-1) for step_logits in scores]

    # # 3. 计算每个序列的概率
    # # sequences_probs = []
    # # token_probs_per_sequence = []
    # for seq_idx in range(sequences.shape[0]):
    #     seq = sequences[seq_idx]
    #     gen_tokens = seq[input_len:]
    #     # 找到 EOS token 的位置（如果存在）
    #     eos_positions = (gen_tokens == tokenizer.eos_token_id).nonzero()
    #     if len(eos_positions) > 0:
    #         first_eos_pos = eos_positions[0].item()
    #         gen_tokens = gen_tokens[:first_eos_pos + 1]
    #     # 计算每个 token 的概率和序列总概率
    #     token_probs = []
    #     for step_idx, token_id in enumerate(gen_tokens): 
    #         step_probs = probs_per_step[step_idx][beam_indices[seq_idx][step_idx]] 
    #         token_prob = step_probs[token_id].item()
    #         token_probs.append(token_prob)
    #         token_text = tokenizer.decode(token_id)

        
    #     # 序列的总概率：每个 token 条件概率的乘积
    #     total_seq_prob = torch.prod(torch.tensor(token_probs)).item()
    #     # sequences_probs.append(total_seq_prob)
    #     # token_probs_per_sequence.append(token_probs)
    #     seq_text = tokenizer.decode(gen_tokens)
    #     gen_tokens = gen_tokens.cpu().tolist()

    #     # print(gen_tokens)
    #     # print(type(gen_tokens))
    #     samples.append([seq_text, gen_tokens, total_seq_prob])
    #     # print([seq_text, gen_tokens, total_seq_prob])
    #     # print(seq_text, total_seq_prob)
    # -------------------------------------------------------------------------------------
    # temperature score
    sequences = outputs.sequences
    scores = outputs.scores
    input_len = formatted_input.shape[1]
    seenseq = set()
    total_sample_prob = 0
    samples = []
    for seqid in range(8):
        sequence = sequences[seqid]
        if str(sequence) in seenseq:
            continue
        else:
            seenseq.add(str(sequence))
        sequence = sequence[input_len:]  # 去掉输入部分
        log_prob = 0.0
        seen2 = False
        for i, token_id in enumerate(sequence):
            if token_id == 2:
                if seen2:
                    continue
                else:
                    seen2 = True
            if i < len(scores):
                # 获取当前时间步所有token的logits
                logits = scores[i][seqid]  # 取batch中的第一个序列
                # 计算softmax概率
                probs = torch.softmax(logits, dim=-1)
                # 获取当前token的概率
                token_prob = probs[token_id].item()
                # 累加log概率
                log_prob += np.log(token_prob)
        seq_text = tokenizer.decode(sequence).replace("</s>","")
        total_seq_prob = np.exp(log_prob)
        gen_tokens = sequence.cpu().tolist()
        samples.append([seq_text, gen_tokens, total_seq_prob])
    
    d['samples'] = samples
    d['golden_p'] = calculate_sequence_probability(model,tokenizer, prompt, d['sparql_explain'])
    if idx % 400 == 0:
        with open("output/mainsft/train_tp1_samples_tmp_dp1.json","w") as f:
            json.dump(traindata, f)

with open("output/mainsft/train_tp1_samples_dp1.json","w") as f:
    json.dump(traindata, f)


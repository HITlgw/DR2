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
    formatted_input1.to(model.device)
    # 获取模型输出的logits
    with torch.no_grad():
        outputs = model(formatted_input1)
        logits = outputs.logits[0]  # 形状: (seq_len, vocab_size)
    
    # 计算softmax概率分布
    softmax = torch.nn.Softmax(dim=-1)
    probs = softmax(logits)
    # print(len(formatted_input1[0]))
    # print(probs.size())
    
    # return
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
        torch_dtype=torch.float16,
        device_map="auto",  # 自动选择GPU/CPU
        low_cpu_mem_usage=True
    )
    
    # 如果提供了LoRA权重，加载适配器
    if lora_weights_path:
        model = PeftModel.from_pretrained(model, lora_weights_path)
        print("LoRA适配器加载成功")
    
    model.eval()  # 设置为评估模式
    return model, tokenizer

with open("/mnt/home/user29/ms1_workspace/edge_memq/output/merge_explain_data.json","r") as f:
    traindata = json.load(f)[:300]


with open("/mnt/home/user29/ms1_workspace/memq/output/All_cached_mid_names.json","r") as f:
    mid_names = json.load(f)


BASE_MODEL = "/mnt/home/user29/model/Llama-2-7b-chat-hf"  # 替换为实际模型路径
LORA_WEIGHTS = "/mnt/home/user29/ms1_workspace/trl/ckpt/llama2-main0/mainsft/final"  # 可选：指定LoRA权重路径（如"./lora_weights"）
# model, tokenizer = load_model_and_tokenizer(BASE_MODEL, LORA_WEIGHTS)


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


# --------------------------原始----------------------------------
# for d in tqdm(traindata):
#     prompt = INPUT_TEMPLATE.format(question=d['question'], topic_entity="*"+get_name(d['nodeorder'][0])+"*")

#     formatted_input = tokenizer.apply_chat_template(
#         [{"role": "user", "content": prompt}], 
#         tokenize=True,  # 返回字符串而不是token IDs
#         add_generation_prompt=True,  # 不添加生成提示
#         return_tensors="pt"
#     ).to(model.device)

#     samples = []

#     with torch.no_grad():
#         # greedy
#         # outputs = model.generate(
#         #     input_ids=formatted_input,
#         #     max_new_tokens=1024,
#         #     do_sample=False, 
#         #     pad_token_id=tokenizer.eos_token_id,
#         #     eos_token_id=tokenizer.eos_token_id,
#         #     return_dict_in_generate=True,
#         # )
#         # 
#         outputs = model.generate(
#             input_ids=formatted_input,
#             max_new_tokens=1024,
#             do_sample=False,          # Beam Search 必须关闭采样
#             num_beams=4,              # Beam 数量
#             num_return_sequences=4,  # 返回 4 个候选答案
#             output_scores=True,       # 返回每一步的 logits
#             return_dict_in_generate=True,  # 返回字典格式的结果
#             early_stopping=True,
#             pad_token_id=tokenizer.eos_token_id,
#             eos_token_id=tokenizer.eos_token_id,
#         )

#     sequences = outputs.sequences
#     scores = outputs.scores
#     beam_indices = outputs.beam_indices

#     # 1. 获取输入长度
#     input_len = formatted_input.shape[1]

#     # 2. 将每个步骤的 logits 转换为概率分布（应用 softmax）
#     # scores 是一个元组，长度等于生成步骤数（即序列长度 - 输入长度）
#     probs_per_step = [torch.softmax(step_logits, dim=-1) for step_logits in scores]

#     # 3. 计算每个序列的概率
#     # sequences_probs = []
#     # token_probs_per_sequence = []
#     for seq_idx in range(sequences.shape[0]):
#         seq = sequences[seq_idx]
#         gen_tokens = seq[input_len:]
#         # 找到 EOS token 的位置（如果存在）
#         eos_positions = (gen_tokens == tokenizer.eos_token_id).nonzero()
#         if len(eos_positions) > 0:
#             first_eos_pos = eos_positions[0].item()
#             gen_tokens = gen_tokens[:first_eos_pos + 1]
#         # 计算每个 token 的概率和序列总概率
#         token_probs = []
#         for step_idx, token_id in enumerate(gen_tokens): 
#             step_probs = probs_per_step[step_idx][beam_indices[seq_idx][step_idx]] 
#             token_prob = step_probs[token_id].item()
#             token_probs.append(token_prob)
#             token_text = tokenizer.decode(token_id)

        
#         # 序列的总概率：每个 token 条件概率的乘积
#         total_seq_prob = torch.prod(torch.tensor(token_probs)).item()
#         # sequences_probs.append(total_seq_prob)
#         # token_probs_per_sequence.append(token_probs)

#         seq_text = tokenizer.decode(gen_tokens)
#         samples.append([seq_text, total_seq_prob])
#         # print(seq_text, total_seq_prob)

#     d['samples'] = samples
#     d['golden_p'] = calculate_sequence_probability(model,tokenizer, prompt, d['sparql_explain'])
#     # print(d['golden_p'])
# with open("output/mainsft/train_samples.json","w") as f:
#     json.dump(traindata, f)


# ----------------------------vLLM-----------------------------
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.sampling_params import BeamSearchParams


# 初始化vLLM引擎。指定模型路径并启用张量并行（如果多GPU）
llm = LLM(
    model=BASE_MODEL, 
    tensor_parallel_size=1,
    enable_lora=True,
    max_loras=1,               # 同时加载的LoRA适配器数量
    max_lora_rank=16,          # LoRA的最大秩
    max_model_len=1024,  # 限制上下文窗口
    dtype="float16",        # 使用FP16混合精度
    gpu_memory_utilization=0.6,
    swap_space=32,
    max_num_seqs=128,
    # enable_chunked_prefill=True,      # 启用分块优化
    # enforce_eager=True,              # 优先解决图捕获OOM
)

# 创建LoRA请求
lora_request = LoRARequest(
    "my_lora_adapter",
    1,
    LORA_WEIGHTS
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # 设置填充token


# 配置采样参数，对应您之前的beam search设置
# sampling_params = SamplingParams(
#     n=4,                    # 对应 num_return_sequences
#     best_of=4,              # 对应 beam search 的 beam 数量
#     # temperature=0,          # 束搜索通常设为0
#     max_tokens=1024,
# )

sampling_params = BeamSearchParams(
    beam_width=4,
    max_tokens=640,
    include_stop_str_in_output = True,
)

# 在循环开始前，准备所有prompt
for d in traindata:
    prompt = INPUT_TEMPLATE.format(question=d['question'], topic_entity="*"+get_name(d['nodeorder'][0])+"*")
    # 应用聊天模板（如果您的模型需要）
    formatted_input = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    d['prompt'] = formatted_input[3:]

print("begin generate")

outputs = llm.beam_search(
    traindata,
    sampling_params,
    lora_request=lora_request,  # 关键：指定使用哪个LoRA适配器
    use_tqdm=True
)
# 处理结果
for i, d in enumerate(traindata):
    request_output = outputs[i]  # 获取对应第i个请求的输出
    samples = []
    # 每个请求输出中包含多个候选序列（这里为4个）
    # print(f"--------------{i}---------------")
    # print(d['question'])
    # print(request_output.text)
    for seq_idx, candidate in enumerate(request_output.sequences):
        generated_text = candidate.text
        total_seq_prob = np.exp(outputs[0].sequences[0].cum_logprob)
        samples.append([generated_text, total_seq_prob, candidate.tokens])
    
    d['samples'] = samples


with open("/mnt/home/user29/ms1_workspace/trl/output/mainsft/train_sample_result.json", "w") as f:
    json.dump(traindata, f)
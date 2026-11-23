# preference_example = {"prompt": [{"role": "user", "content": "What color is the sky?"}],
#                       "chosen": [{"role": "assistant", "content": "It is blue."}],
#                       "rejected": [{"role": "assistant", "content": "It is green."}]}

import json
INPUT_TEMPLATE = """You are given a problem to solve step by step. Each step should begin with either "Find", "Make sure" or "Rank". Finally, you need to output which one is the final answer. The steps should logically follow from one another, where each step builds on the outcome of the previous steps. 
Each step should be simple, clear, and directly related to achieving the overall goal. Some topic entities you can use to start the plan are provided below.

Question:
{question}

Topic Entity:
{topic_entity}

Plan:
"""

with open("/mnt/home/user29/ms1_workspace/memq/output/All_cached_mid_names.json","r") as f:
    mid_names = json.load(f)


def get_name(mid):
    if mid in mid_names:
        return mid_names[mid]
    else:
        raise Exception

with open("/mnt/home/user29/ms1_workspace/trl/output/mainsft/train_samples_all.json") as f:
    traindata = json.load(f)


hitcnt = 0
preference_dataset = []
for idx, d in enumerate(traindata):
    prompt = INPUT_TEMPLATE.format(question=d['question'], topic_entity="*"+get_name(d['nodeorder'][0])+"*")
    chosen = d['sparql_explain'].strip()
    # print(chosen)
    # print("="*20)
    for sample in d['samples']:
        reject = sample[0][:-4].strip()
        # print(reject)
        # print("="*20)
        if reject == chosen:
            hitcnt += 1
            # print(f"{idx}: ######hit!!!")
            continue
        else:
            preference_dataset.append({
                    "prompt":[{"role":"user", "content":prompt}],
                    "chosen": [{"role":"assistant", "content":chosen}],
                    "rejected":[{"role":"assistant", "content":reject}]
                }
            )
with open("data/dpo/dpo_train.json","w") as f:
    json.dump(preference_dataset, f)
print(f"total {len(preference_dataset)} data from {len(traindata)} train data")
print(f"hit cnt = {hitcnt}")
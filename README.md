# DR2

Source code for **Diagnosing and Remedying Representation Deficiencies for Deterministic Reasoning in KGQA** ([paper](DR2-Final.pdf)).

DR2 addresses non-deterministic reasoning in knowledge graph question answering (KGQA), where a model assigns competing probabilities to semantically related KG edges. It diagnoses these failures as semantic representation deficiencies and remedies them with preference learning.

## Pipeline

```text
Training data
  → reasoning-structure grouping
  → inducing subset D_induce
  → induced model M_induce
  → temperature sampling and confusion collection
  → semantic distinguishability diagnosis
  → forward and inverse preferences
  → DPO
  → final SFT
  → SPARQL reconstruction and evaluation
```

### 1. Train the induced model

Run [`grouping.ipynb`](data_construction/grouping.ipynb) to group questions by reasoning structure and sample a subset from each group. Then use [`mainsft_gen_data.ipynb`](data_construction/mainsft_gen_data.ipynb) to convert the selected examples into chat-formatted SFT data.

```bash
python core/mainsft.py
```

[`core/mainsft.py`](core/mainsft.py) fine-tunes the base model with LoRA to obtain `M_induce`.

The released `mainsft_gen_data.ipynb` defaults to a full input file. When reproducing the paper pipeline, point it to the sampled `D_induce` produced by `grouping.ipynb`.

### 2. Collect confusion errors

Temperature-sample reasoning paths from `M_induce`:

```bash
python data_construction/mainsft_sample_ori_dp0.py
python data_construction/mainsft_sample_ori_dp1.py
```

The two scripts process separate training shards. Their output contains sampled reasoning paths, path probabilities, and the golden-path probability `golden_p`.

[`mainsft_sample.py`](data_construction/mainsft_sample.py) provides a batched vLLM alternative; its released configuration uses beam search.

### 3. Diagnose deficiencies and build preferences

Run [`distinguishability.ipynb`](data_construction/distinguishability.ipynb). It:

1. summarizes generated-path errors into reasoning-structure confusion pairs;
2. evaluates whether the corresponding questions are semantically distinguishable;
3. selects the confusion pairs used for remediation;
4. generates inverse questions;
5. writes forward/inverse DPO preferences and post-SFT data.

The inverse-question stage can also be run separately with:

```text
data_construction/inverse_dpo_data.ipynb
data_construction/gen_question.ipynb
```

[`maindpo_gen_preference_data.py`](data_construction/maindpo_gen_preference_data.py) is a utility for constructing basic forward preference pairs from sampled paths.

### 4. Train with DPO and run final SFT

Configure the induced-model adapter and `distinguishable_inv_dpo.json` in [`maindpo.py`](core/maindpo.py), then run:

```bash
python core/maindpo.py
```

Configure the resulting DPO adapter and `post_sft_data_noadd.json` in [`postsft.py`](core/postsft.py), then run:

```bash
python core/postsft.py
```

This produces the final model.

### 5. Reconstruct SPARQL and evaluate

Generate test reasoning plans with the final model, then configure the plan, entity-cache, endpoint, and output paths in [`reconstruct.py`](core/reconstruct.py):

```bash
python core/reconstruct.py
```

Each input example should contain `test_plan`, `ori_sparql`, and `BegE` or `main_path`. [`reconstruct_func.py`](core/reconstruct_func.py) contains shared plan parsing and reconstruction utilities; [`sparql_util.py`](core/sparql_util.py) executes queries against Freebase/Virtuoso.

The evaluation reports answer-level Precision, Recall, F1, Hits, and Hits@1.

## Setup

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/core:$PYTHONPATH"
export ZHIPU_API_KEY="your-key"
```

Additional packages are needed by specific components:

- `trl` and `datasets` for training;
- `zai` for LLM-based data construction;
- `vllm` for `mainsft_sample.py`.

The full pipeline also requires WebQSP/CWQ data, a Freebase/Virtuoso endpoint, model checkpoints, and data files such as `All_cached_mid_names.json` and `key_explain.json`. These resources are not included.

The scripts contain machine-specific paths from the original experiments. 
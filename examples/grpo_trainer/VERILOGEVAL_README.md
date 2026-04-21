# VerilogEval GRPO Training Guide

This guide explains how to train a language model for Verilog code generation using GRPO (Group Relative Policy Optimization) with the VerilogEval dataset.

## Overview

This implementation provides:
1. **Data Preprocessing**: Convert VerilogEval JSONL to verl-compatible Parquet format
2. **Reward Function**: Simulation-based validation using Icarus Verilog (iverilog)
3. **Training Script**: GRPO training configuration for Verilog code generation

## Prerequisites

### 1. Install Icarus Verilog

The reward function uses Icarus Verilog for simulation-based validation.

```bash
# Ubuntu/Debian
sudo apt-get install iverilog

# macOS
brew install icarus-verilog

# Conda
conda install -c conda-forge iverilog
```

Verify installation:
```bash
iverilog -V
vvp -V
```

### 2. Prepare the Dataset

Download or locate the VerilogEval dataset. The dataset should be in JSONL format with the following fields:
- `task_id`: Unique task identifier
- `prompt`: Module interface (to be completed)
- `canonical_solution`: Reference implementation
- `test`: Testbench code for validation

## Data Preprocessing

Convert the JSONL dataset to Parquet format required by verl:

### Basic Conversion

```bash
python examples/data_preprocess/convert_verilogeval_to_parquet.py \
    --input /path/to/VerilogEval_Human_buggy_18_30.jsonl \
    --output ./data/verilogeval.parquet \
    --prompt-template default
```

### Train/Validation Split

```bash
python examples/data_preprocess/convert_verilogeval_to_parquet.py \
    --input /path/to/VerilogEval_Human_buggy_18_30.jsonl \
    --output-train ./data/verilogeval_train.parquet \
    --output-val ./data/verilogeval_val.parquet \
    --val-ratio 0.1 \
    --prompt-template default
```

### Options

- `--prompt-template`: Choose between `default` (detailed instructions) or `simple` (minimal prompt)
- `--tokenizer`: Optional tokenizer path for prompt length checking
- `--max-prompt-length`: Maximum allowed prompt length (default: 2048)

## Training

### Quick Start

```bash
# Set environment variables
export MODEL_PATH="Qwen/Qwen2.5-Coder-1.5B-Instruct"
export TRAIN_FILE="./data/verilogeval_train.parquet"
export VAL_FILE="./data/verilogeval_val.parquet"

# Run training
bash examples/grpo_trainer/run_verilogeval_qwen.sh
```

### Custom Configuration

```bash
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="[./data/verilogeval_train.parquet]" \
    data.val_files="[./data/verilogeval_val.parquet]" \
    data.train_batch_size=128 \
    data.max_prompt_length=2048 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Coder-1.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    trainer.n_gpus_per_node=4 \
    trainer.save_freq=10 \
    trainer.total_epochs=10
```

### Key Hyperparameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `actor_rollout_ref.rollout.n` | Group size for GRPO (number of samples per prompt) | 8 |
| `actor_rollout_ref.actor.kl_loss_coef` | KL penalty coefficient | 0.001 |
| `data.max_prompt_length` | Maximum prompt length | 2048 |
| `data.max_response_length` | Maximum response length | 2048 |

## Reward Function

The reward function (`verl/utils/reward_score/verilog_eval.py`) performs:

1. **Code Extraction**: Extracts Verilog code from model output (handles markdown blocks)
2. **Syntax Checking**: Basic syntax validation before compilation
3. **Compilation**: Uses iverilog to compile the generated code with testbench
4. **Simulation**: Runs vvp to execute tests and check correctness

### Reward Values

| Score | Condition |
|-------|-----------|
| 1.0 | All tests passed |
| 0.0 | Compilation success but tests failed |
| -0.3 | Compilation failed |
| -0.5 | Syntax error |
| -1.0 | No valid code found |

## Testing the Reward Function

Test the reward function independently:

```python
import json
from verl.utils.reward_score.verilog_eval import compute_score_with_details

# Example solution
solution = """
```verilog
module top_module (
    input [3:0] in,
    output [2:0] out_both,
    output [3:1] out_any,
    output [3:0] out_different
);
    assign out_both = in[2:0] & in[3:1];
    assign out_any = in[2:0] | in[3:1];
    assign out_different = in^{in[0], in[3:1]};
endmodule
```
"""

# Load ground truth from dataset
with open('/path/to/VerilogEval_Human_buggy_18_30.jsonl') as f:
    import json
    item = json.loads(f.readline())
    ground_truth = json.dumps({
        "task_id": item['task_id'],
        "test": item['test'],
        "prompt": item['prompt'],
        "canonical_solution": item['canonical_solution'],
    })

result = compute_score_with_details(
    data_source="verilog_eval",
    solution_str=solution,
    ground_truth=ground_truth,
)

print(f"Score: {result['score']}")
print(f"Success: {result['success']}")
print(f"Compilation: {result['compilation_success']}")
print(f"Error: {result['error_message']}")
```

## Troubleshooting

### iverilog not found

```bash
# Check if iverilog is in PATH
which iverilog

# If not found, install or add to PATH
export PATH="/path/to/iverilog/bin:$PATH"
```

### Compilation errors

Check the simulation output in the reward function result:
```python
result = compute_score_with_details(...)
print(result['simulation_output'])
```

### Out of memory

Reduce batch sizes:
```bash
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
```

## Data Format

The processed Parquet file contains:

```python
{
    "prompt": [{"role": "user", "content": "..."}],  # Chat format
    "reward_model": {"ground_truth": "..."},  # JSON with test code
    "data_source": "verilog_eval",  # Routes to verilog reward function
    "extra_info": {"task_id": "...", "index": 0},
}
```

## Citation

If you use this implementation, please cite:

```bibtex
@article{verl2025,
  title={verl: Volcano Engine Reinforcement Learning for LLMs},
  author={verl Team},
  year={2025}
}

@article{verilogeval2023,
  title={VerilogEval: Evaluating Large Language Models for Verilog Code Generation},
  author={...
}
```

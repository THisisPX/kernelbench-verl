# verl: Volcano Engine Reinforcement Learning for LLMs

This document provides essential information for AI coding agents working on the verl project.

## Project Overview

verl is a flexible, efficient and production-ready Reinforcement Learning (RL) training library for Large Language Models (LLMs), initiated by ByteDance Seed team. It is the open-source implementation of the **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256v2)** paper (EuroSys 2025).

The key innovation is a **hybrid-controller programming model** that enables flexible representation and efficient execution of complex post-training dataflows, supporting algorithms like PPO, GRPO, ReMax, REINFORCE++, RLOO, and more.

**Version**: 0.4.0  
**License**: Apache 2.0  
**Python Requirements**: >= 3.9  
**CUDA Requirements**: >= 12.1

## Technology Stack

### Core Dependencies
- **PyTorch**: Deep learning framework
- **Ray (>=2.41.0)**: Distributed computing and actor model
- **TensorDict (<=0.6.2)**: Dictionary-like data structure for tensors
- **Hydra**: Configuration management
- **Transformers**: HuggingFace model support
- **Accelerate**: Training acceleration utilities

### Training Backends
- **FSDP/FSDP2**: PyTorch Fully Sharded Data Parallel (recommended for research/prototyping)
- **Megatron-LM v0.11**: NVIDIA's large model training framework (recommended for scalability)

### Inference/Rollout Engines
- **vLLM (<=0.8.5)**: High-throughput inference engine
- **SGLang (0.4.6.post5)**: Structured generation language (better throughput, under active development)
- **HF Transformers**: For debugging and single-GPU exploration

### Optional Dependencies
- **Flash Attention 2**: Efficient attention computation
- **Liger Kernel**: Memory-efficient kernels
- **LoRA/PEFT**: Parameter-efficient fine-tuning
- **wandb, mlflow, tensorboard**: Experiment tracking

## Project Structure

```
verl/
├── __init__.py                 # Package entry, DataProto import
├── protocol.py                 # DataProto - core data exchange protocol
├── version/version             # Version file (0.4.0)
│
├── models/                     # Model implementations
│   ├── llama/                  # Llama models with Megatron support
│   ├── qwen2/                  # Qwen2 models with Megatron support
│   ├── mcore/                  # Megatron core utilities
│   └── transformers/           # HF Transformers model patches
│
├── single_controller/          # Ray-based distributed controller
│   ├── base/                   # Base worker and worker group classes
│   │   ├── decorator.py        # Function decorators for remote execution
│   │   ├── worker.py           # Base Worker class
│   │   └── worker_group.py     # WorkerGroup management
│   └── ray/                    # Ray-specific implementations
│       ├── base.py             # RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
│       └── megatron.py         # Megatron-specific Ray integration
│
├── trainer/                    # Training algorithms
│   ├── ppo/                    # PPO trainer components
│   │   ├── ray_trainer.py      # Main PPO trainer with Ray
│   │   ├── core_algos.py       # PPO core algorithms
│   │   ├── metric_utils.py     # Metric computation
│   │   └── reward.py           # Reward computation
│   ├── fsdp_sft_trainer.py     # SFT trainer with FSDP
│   ├── main_ppo.py             # PPO entry point
│   ├── main_generation.py      # Generation entry point
│   └── config/                 # YAML configuration files
│       └── ppo_trainer.yaml    # Default PPO config
│
├── workers/                    # Worker implementations
│   ├── actor/                  # Actor workers (policy)
│   │   ├── dp_actor.py         # DataParallel actor (FSDP)
│   │   └── megatron_actor.py   # Megatron actor
│   ├── critic/                 # Critic workers (value function)
│   ├── reward_manager/         # Reward computation managers
│   ├── reward_model/           # Reward model workers
│   ├── rollout/                # Rollout/generation workers
│   │   ├── vllm_rollout/       # vLLM-based rollout
│   │   ├── sglang_rollout/     # SGLang-based rollout
│   │   └── hf_rollout.py       # HF Transformers rollout
│   ├── sharding_manager/       # Model sharding for inference
│   ├── fsdp_workers.py         # FSDP worker factory
│   └── megatron_workers.py     # Megatron worker factory
│
├── utils/                      # Utilities
│   ├── dataset/                # Dataset loaders (RL, SFT, RM)
│   ├── checkpoint/             # Checkpoint management
│   ├── reward_score/           # Reward scoring functions
│   │   ├── gsm8k.py            # GSM8K math reward
│   │   ├── math.py             # Math reward
│   │   ├── code_io_reward.py   # Code execution reward
│   │   └── livecodebench/      # LiveCodeBench evaluation
│   ├── megatron/               # Megatron utilities
│   ├── debug/                  # Debugging and profiling
│   └── ...
│
└── third_party/                # Third-party integrations
    ├── vllm/                   # vLLM version-specific patches
    └── sglang/                 # SGLang integration

examples/                       # Example scripts
├── ppo_trainer/                # PPO training examples
├── grpo_trainer/               # GRPO training examples
├── sft/                        # Supervised fine-tuning
├── sglang_multiturn/           # Multi-turn tool use examples
├── data_preprocess/            # Data preprocessing scripts
└── ...

tests/                          # Test suite
├── e2e/                        # End-to-end tests
│   ├── ppo_trainer/            # PPO E2E tests
│   ├── run_*.sh                # Test runner scripts
│   └── ...
├── ray_cpu/                    # Ray CPU tests
├── ray_gpu/                    # Ray GPU tests
├── utils/                      # Utility tests
└── ...

recipe/                         # Extended RL algorithms
├── dapo/                       # DAPO algorithm (SOTA RL)
├── prime/                      # PRIME algorithm
├── sppo/                       # Self-play preference optimization
├── spin/                       # SPIN algorithm
└── r1/                         # R1-style training

docs/                           # Documentation (reStructuredText)
docker/                         # Dockerfiles for various configurations
scripts/                        # Utility scripts (model_merger, etc.)
```

## Core Concepts

### DataProto
`DataProto` (in `verl/protocol.py`) is the **core data exchange protocol** between all components. It wraps a `TensorDict` for tensor data and a dictionary for non-tensor data.

```python
from verl import DataProto

# Creating a DataProto
data = DataProto.from_dict(
    tensors={'input_ids': tensor, 'attention_mask': mask},
    non_tensors={'prompt': np.array(['text1', 'text2'], dtype=object)}
)

# Operations
batch = data[:10]           # Slicing returns DataProto
item = data[0]              # Single index returns DataProtoItem
chunked = data.chunk(4)     # Split into chunks
concat = DataProto.concat([data1, data2])
```

### Worker Architecture
- **Worker**: Base class for distributed workers, decorated with `@register` for remote methods
- **WorkerGroup**: Manages a group of workers across GPUs/nodes
- **ResourcePool**: Defines GPU resource allocation for worker groups
- **Roles**: Actor, Critic, Rollout, RewardModel, RefPolicy, etc.

### Training Flow (PPO Example)
1. **Data Loading**: Load prompts from parquet files
2. **Rollout**: Generate responses using vLLM/SGLang
3. **Reward Computation**: Compute rewards using function-based or model-based rewards
4. **Advantage Estimation**: GAE, GRPO, or other estimators
5. **Policy Update**: Update actor with PPO clipped objective
6. **Critic Update**: Update value function

## Build and Installation

### Development Installation
```bash
# Install with vLLM backend
pip install -e .[vllm]

# Install with SGLang backend  
pip install -e .[sglang]

# Install with all optional dependencies
pip install -e .[test,vllm,gpu]

# For Megatron support
pip install -e .[test,vllm,gpu] --no-deps
# Then install Megatron-LM separately
```

### Pre-commit Setup
```bash
pip install pre-commit
pre-commit install
```

## Testing

### Running Tests

**Unit/CPU Tests:**
```bash
# Ray CPU tests
python -m pytest tests/ray_cpu/ -v

# Utility tests
python -m pytest tests/utils/cpu_tests/ -v
```

**GPU Tests (requires CUDA):**
```bash
# Ray GPU tests
python -m pytest tests/ray_gpu/ -v

# Model tests
python -m pytest tests/models/ -v
```

**End-to-End Tests:**
```bash
# PPO E2E tests
bash tests/e2e/run_ray_trainer.sh

# GRPO E2E tests
ADV_ESTIMATOR=grpo bash tests/e2e/ppo_trainer/run_function_reward.sh
```

### CI/CD
GitHub Actions workflows in `.github/workflows/`:
- `pre-commit.yml` - Linting and formatting
- `e2e_ppo_trainer.yml` - PPO E2E tests on L20 GPUs
- `e2e_sft.yml` - SFT E2E tests
- `ray_cpu_test.yml` - Ray CPU tests
- `ray_gpu_test.yml` - Ray GPU tests
- Various other specialized tests

## Code Style Guidelines

### Linting and Formatting
- **Tool**: Ruff (configured in `pyproject.toml`)
- **Line Length**: 300 characters (TODO: reduce to reasonable value)
- **Import Sorting**: isort with verl as first-party

### Key Ruff Rules
```toml
select = ["E", "F", "UP", "B", "I", "G"]  # pycodestyle, Pyflakes, pyupgrade, flake8-bugbear, isort
ignore = ["F405", "F403", "E731", "B007", "UP032", "UP007", "G004"]
```

### Running Linting
```bash
# Check only
ruff check .

# Check and fix
ruff check . --fix

# Format
ruff format .

# Pre-commit (runs all checks)
pre-commit run
```

### Code Conventions
1. **Copyright Header**: All Python files must include the Apache 2.0 license header:
```python
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# ...
```

2. **Type Hints**: Encouraged but not strictly enforced
3. **Docstrings**: Google-style docstrings preferred
4. **Naming**: 
   - `snake_case` for functions and variables
   - `PascalCase` for classes
   - `UPPER_CASE` for constants

## Configuration

### Hydra Configuration
Configuration files use Hydra YAML format in `verl/trainer/config/`:
- `ppo_trainer.yaml` - PPO configuration
- Override via command line: `trainer.n_gpus_per_node=8 actor_rollout_ref.actor.ppo_mini_batch_size=256`

### Key Configuration Sections
```yaml
data:                          # Dataset configuration
  train_files: path/to/train.parquet
  val_files: path/to/val.parquet
  max_prompt_length: 512
  max_response_length: 512
  train_batch_size: 1024

actor_rollout_ref:             # Actor, rollout, and reference policy
  model:
    path: ~/models/model-name
  actor:
    strategy: fsdp             # or fsdp2
    ppo_mini_batch_size: 256
    clip_ratio: 0.2
  rollout:
    name: vllm                 # or sglang
    tensor_model_parallel_size: 2

critic:                        # Critic/value function
  model:
    path: ~/models/model-name
  
algorithm:                     # Algorithm configuration
  adv_estimator: gae           # or grpo, reinforce_plus_plus, etc.
  gamma: 1.0
  lam: 0.95
```

## Working with Models

### Supported Models
- Llama 2/3, Llama 3.1
- Qwen 2, Qwen 2.5, Qwen 3
- Qwen2-VL, Qwen2.5-VL (vision-language)
- DeepSeek LLM, DeepSeek-V2/V3
- Gemma 2
- Kimi-VL

### Adding New Models
1. For FSDP: Usually works with HF Transformers directly
2. For Megatron: Add model-specific layers in `verl/models/<model_name>/megatron/`
3. Register in `verl/models/registry.py`

## Common Development Tasks

### Adding a New RL Algorithm
1. Create algorithm file in `verl/trainer/` or `recipe/<algorithm>/`
2. Implement core algorithms (refer to `verl/trainer/ppo/core_algos.py`)
3. Create trainer class extending `RayPPOTrainer` or base trainer
4. Add config YAML in `verl/trainer/config/` or `recipe/<algorithm>/config/`
5. Add entry point script (e.g., `main_<algorithm>.py`)
6. Add example scripts in `examples/<algorithm>_trainer/`

### Adding a New Reward Function
1. Add scoring function in `verl/utils/reward_score/`
2. Register in reward manager or use function-based reward
3. Add tests in `tests/e2e/`

### Adding Tests for New Features
1. Add unit tests in appropriate `tests/` subdirectory
2. Add E2E test in `tests/e2e/` if applicable
3. Update relevant workflow file in `.github/workflows/`

## Debugging Tips

### Ray Debugging
```bash
# Enable Ray debug mode
RAY_DEBUG=1 python your_script.py

# Check Ray dashboard
ray start --head --dashboard-host=0.0.0.0
# Then open http://localhost:8265
```

### Memory Profiling
```python
from verl.utils.debug.performance import log_gpu_memory_usage
from verl.utils.debug.profile import profile_context

# Log GPU memory
log_gpu_memory_usage(prefix="after_forward")

# Profile code section
with profile_context("compute_advantage"):
    advantages = compute_advantages(...)
```

### Common Issues
- **OOM**: Reduce `ppo_micro_batch_size_per_gpu`, enable gradient checkpointing, or use LoRA
- **Ray Connection**: Ensure `ray stop --force` before starting new runs
- **vLLM Compatibility**: Avoid vLLM 0.7.x, use 0.6.3 or >=0.8.2
- **NCCL Errors**: Check GPU visibility and network settings

## Resources

- **Documentation**: https://verl.readthedocs.io/
- **GitHub**: https://github.com/volcengine/verl
- **Paper**: [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256v2)
- **Slack**: https://join.slack.com/t/verlgroup/

## Contributing

1. Check [good first issues](https://github.com/volcengine/verl/issues?q=is%3Aissue+state%3Aopen+label%3A%22good+first+issue%22)
2. Follow the code style guidelines
3. Add tests for new features
4. Run pre-commit before submitting PR
5. Update documentation if needed

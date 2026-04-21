# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Prepare Verilog Code Fix Dataset for verl GRPO training.

This script:
1. Loads three VerilogEval datasets:
   - VerilogEval_Human_buggy.jsonl (bug types 1-17)
   - VerilogEval_Human_buggy_18_30.jsonl (bug types 18-30)
   - VerilogEval_Machine.jsonl (machine-generated, needs buggy version)

2. Generates buggy versions for Machine dataset if needed
3. Merges all datasets
4. Converts to parquet format for verl training

Usage:
    # Just merge existing buggy datasets (skip Machine buggy generation)
    python prepare_verilog_codefix_dataset.py --skip-machine-buggy
    
    # Generate buggy for Machine and merge all
    python prepare_verilog_codefix_dataset.py \
        --machine-input /path/to/VerilogEval_Machine.jsonl \
        --openai-api-key your_key \
        --openai-base-url http://your-api-endpoint/v1
    
    # Generate buggy for Machine using local vLLM
    python prepare_verilog_codefix_dataset.py \
        --machine-input /path/to/VerilogEval_Machine.jsonl \
        --openai-api-key token-abc123 \
        --openai-base-url http://localhost:8000/v1
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Bug types definition (1-30)
BUG_TYPES = {
    # Types 1-17
    1: "缺少 genvar（generate 循环变量未声明为 genvar）",
    2: "隐式 Net（使用了未声明的信号，自动隐式定义为 wire）",
    3: "非法位置的 specparam（例如在 generate 内部）",
    4: "UDP 表格语法错误（如冒号多余/缺失）",
    5: "原语端口错误（如 buf 缺少输入、端口宽度不匹配）",
    6: "非法常量（宽度为 0 或负数，非法复制次数）",
    7: "端口与类型冲突（如 inout 又声明为 reg）",
    8: "任务调用参数数量不符",
    9: "函数返回类型错误",
    10: "非 ANSI 端口声明冲突（向量/标量或宽度不一致）",
    11: "always 过程缺少延迟（无限循环，覆盖绝大多数样本）",
    12: "语法错误（缺少分号、非法运算符、timescale 在模块内等）",
    13: "常量表达式非法（需常量的地方用了变量或未定义参数）",
    14: "数组/位选索引或宽度不是常量",
    15: "参数递归引用（自引用，无法求值）",
    16: "defparam 非法覆盖（覆盖不存在或 localparam）",
    17: "宏重复定义（警告）",
    # Types 18-30
    18: "对命名 event 使用 posedge/negedge（不支持）",
    19: "在表达式中调用任务（任务不是函数）",
    20: "复制宽度未定义或为 x",
    21: "uwire 多驱动冲突 / force/release 非法用法",
    22: "实数拼接或实数用于向量操作",
    23: "模块/文件错误（实例化未知模块、include 文件丢失等）",
    24: "预处理指令错误",
    25: "事件数组不被支持",
    26: "$signed 使用非法参数",
    27: "UDP 延迟参数超过允许数量",
    28: "位选宽度为零（非法）",
    29: "重复的模块/实例名称",
    30: "always 无延迟（特别强调的核心类别）",
}

PROMPT_TEMPLATE = """你是一个Verilog代码错误注入专家。你的任务是在给定的正确Verilog代码中注入特定的bug，使其包含指定的错误。

要求：
1. 只修改canonical_solution部分，不要修改prompt
2. 注入的bug必须是指定的错误类型
3. 保持代码的其他部分正确
4. 只返回修改后的canonical_solution，不要包含任何解释

需要注入的错误类型：{bug_type_id}. {bug_type_desc}

原始正确代码：
```verilog
{canonical_solution}
```

请返回注入错误后的代码（只返回verilog代码，不要有任何解释和markdown格式）："""


def load_jsonl(filepath: str) -> List[Dict]:
    """Load jsonl file into list of dicts."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict], filepath: str):
    """Save list of dicts to jsonl file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"Saved {len(data)} items to {filepath}")


def generate_buggy_solution(
    canonical_solution: str,
    bug_type_id: int,
    api_key: str,
    base_url: str,
    model_name: str = "oss",
    max_retries: int = 3
) -> Optional[str]:
    """Generate buggy version using OpenAI API."""
    try:
        import openai
        import time
        
        client = openai.OpenAI(api_key=api_key, base_url=base_url)
        
        prompt = PROMPT_TEMPLATE.format(
            bug_type_id=bug_type_id,
            bug_type_desc=BUG_TYPES[bug_type_id],
            canonical_solution=canonical_solution
        )
        
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "你是一个Verilog代码错误注入专家，擅长在Verilog代码中注入特定的语法错误或语义错误。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=4096
                )
                buggy_solution = response.choices[0].message.content
                # Clean up the response
                buggy_solution = buggy_solution.strip()
                if buggy_solution.startswith("```verilog"):
                    buggy_solution = buggy_solution[10:]
                if buggy_solution.startswith("```"):
                    buggy_solution = buggy_solution[3:]
                if buggy_solution.endswith("```"):
                    buggy_solution = buggy_solution[:-3]
                return buggy_solution.strip()
            except Exception as e:
                print(f"API call failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return None
    except ImportError:
        print("Error: openai package not installed. Run: pip install openai")
        return None


def process_machine_dataset(
    input_file: str,
    output_file: str,
    api_key: str,
    base_url: str,
    model_name: str = "oss"
) -> List[Dict]:
    """Generate buggy versions for Machine dataset."""
    print(f"\nProcessing Machine dataset: {input_file}")
    data = load_jsonl(input_file)
    print(f"Loaded {len(data)} items")
    
    results = []
    for i, item in enumerate(data):
        task_id = item.get("task_id", f"unknown_{i}")
        canonical_solution = item.get("canonical_solution", "")
        
        # Assign bug type based on index (cycle through 1-30)
        bug_type_id = (i % 30) + 1
        bug_type_desc = BUG_TYPES[bug_type_id]
        
        print(f"[{i+1}/{len(data)}] task_id={task_id}, bug_type={bug_type_id}")
        
        # Generate buggy solution
        buggy_solution = generate_buggy_solution(
            canonical_solution=canonical_solution,
            bug_type_id=bug_type_id,
            api_key=api_key,
            base_url=base_url,
            model_name=model_name
        )
        
        if buggy_solution:
            item["buggy_solution"] = buggy_solution
            item["bug_type_id"] = bug_type_id
            item["bug_type_desc"] = bug_type_desc
            print(f"  ✓ Successfully injected bug")
        else:
            # Fallback: use canonical as buggy (not ideal but keeps data)
            item["buggy_solution"] = canonical_solution
            item["bug_type_id"] = bug_type_id
            item["bug_type_desc"] = bug_type_desc + " (fallback)"
            print(f"  ✗ Failed to inject bug, using fallback")
        
        results.append(item)
    
    save_jsonl(results, output_file)
    return results


def merge_datasets(
    human_buggy_1_17: List[Dict],
    human_buggy_18_30: List[Dict],
    machine_buggy: Optional[List[Dict]] = None
) -> List[Dict]:
    """Merge all datasets and add unique identifiers."""
    print("\nMerging datasets...")
    
    merged = []
    
    # Add source tag to each dataset
    for item in human_buggy_1_17:
        item["source"] = "human_buggy_1_17"
        item["task_id_unique"] = f"h1_{item['task_id']}"
        merged.append(item)
    
    for item in human_buggy_18_30:
        item["source"] = "human_buggy_18_30"
        item["task_id_unique"] = f"h2_{item['task_id']}"
        merged.append(item)
    
    if machine_buggy:
        for item in machine_buggy:
            item["source"] = "machine_buggy"
            item["task_id_unique"] = f"m_{item['task_id']}"
            merged.append(item)
    
    print(f"Total merged items: {len(merged)}")
    print(f"  - Human buggy 1-17: {len(human_buggy_1_17)}")
    print(f"  - Human buggy 18-30: {len(human_buggy_18_30)}")
    print(f"  - Machine buggy: {len(machine_buggy) if machine_buggy else 0}")
    
    return merged


def convert_to_codefix_format(
    data: List[Dict],
    output_file: str,
    prompt_template: str = "default",
    tokenizer_path: Optional[str] = None,
    max_prompt_length: int = 2048,
):
    """
    Convert merged dataset to verl code-fix format.
    
    For code fix task:
    - prompt: includes the buggy code that needs to be fixed
    - reward_model.ground_truth: includes test and correct solution
    """
    import pandas as pd
    from transformers import AutoTokenizer
    
    if prompt_template == "default":
        template = """You are a Verilog debugging expert. Your task is to fix the buggy Verilog code.

The following Verilog module has a bug (Error Type: {bug_type_desc}):

```verilog
{interface_prompt}
{buggy_solution}
```

Please provide the corrected implementation. The fixed code should:
1. Correct the identified bug
2. Maintain the original module interface
3. Pass all functional tests

Output the complete fixed module between triple backticks:
```verilog
// your fixed code here
```
"""
    elif prompt_template == "simple":
        template = """Fix the following buggy Verilog code:

Bug Type: {bug_type_desc}

```verilog
{buggy_solution}
```

Provide the corrected implementation:
"""
    else:
        raise ValueError(f"Unknown prompt template: {prompt_template}")
    
    # Load tokenizer if provided
    tokenizer = None
    if tokenizer_path:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    processed_data = []
    skipped_count = 0
    
    for item in data:
        task_id = item['task_id_unique']
        prompt_code = item['prompt']
        buggy_solution = item.get('buggy_solution', item.get('canonical_solution', ''))
        canonical_solution = item['canonical_solution']
        test_code = item['test']
        bug_type_desc = item.get('bug_type_desc', 'Unknown bug')
        source = item.get('source', 'unknown')
        
        # Build the user prompt
        user_content = template.format(
            interface_prompt=prompt_code,
            buggy_solution=buggy_solution,
            bug_type_desc=bug_type_desc
        )
        
        # Format as chat messages for verl
        messages = [
            {"role": "user", "content": user_content}
        ]
        
        # Check prompt length if tokenizer is available
        if tokenizer:
            prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            prompt_length = len(tokenizer.encode(prompt_text))
            if prompt_length > max_prompt_length:
                print(f"Warning: Prompt for {task_id} is too long ({prompt_length} > {max_prompt_length}), skipping")
                skipped_count += 1
                continue
        
        # Build reward_model ground_truth
        # Store test code, correct solution, and metadata for reward computation
        ground_truth = json.dumps({
            "task_id": task_id,
            "test": test_code,
            "prompt": prompt_code,
            "canonical_solution": canonical_solution,
            "buggy_solution": buggy_solution,
            "bug_type_desc": bug_type_desc,
            "source": source,
        })
        
        # Build row for parquet
        row = {
            "prompt": messages,
            "reward_model": {"ground_truth": ground_truth},
            "data_source": "verilog_codefix",
            "extra_info": {
                "task_id": task_id,
                "original_task_id": item['task_id'],
                "source": source,
                "bug_type_id": item.get('bug_type_id', 0),
                "bug_type_desc": bug_type_desc,
                "index": len(processed_data),
            },
        }
        
        processed_data.append(row)
    
    print(f"Processed {len(processed_data)} examples, skipped {skipped_count}")
    
    # Create DataFrame and save to parquet
    df = pd.DataFrame(processed_data)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    df.to_parquet(output_file, index=False)
    print(f"Saved to {output_file}")
    
    # Print sample
    if processed_data:
        print("\nSample data:")
        sample = processed_data[0]
        print(f"Task ID: {sample['extra_info']['task_id']}")
        print(f"Source: {sample['extra_info']['source']}")
        print(f"Bug Type: {sample['extra_info']['bug_type_desc']}")
        print(f"Prompt preview: {sample['prompt'][0]['content'][:500]}...")
    
    return output_file


def split_train_val(
    parquet_file: str,
    output_train: str,
    output_val: str,
    val_ratio: float = 0.1,
    seed: int = 42,
    augment_factor: int = 1,
):
    """Split parquet into train and validation sets with optional augmentation."""
    import pandas as pd
    
    df = pd.read_parquet(parquet_file)
    
    # Shuffle
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    # Split
    val_size = int(len(df) * val_ratio)
    val_df = df[:val_size].reset_index(drop=True)
    train_df = df[val_size:].reset_index(drop=True)
    
    # Augment training data if requested
    if augment_factor > 1:
        print(f"\nAugmenting training data by factor of {augment_factor}...")
        augmented_train = []
        for aug_idx in range(augment_factor):
            aug_copy = train_df.copy()
            # Update extra_info to indicate augmentation
            for i, row in aug_copy.iterrows():
                row['extra_info']['augmented'] = True
                row['extra_info']['augment_idx'] = aug_idx
            augmented_train.append(aug_copy)
        train_df = pd.concat(augmented_train, ignore_index=True)
        # Reshuffle
        train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    # Update indices
    for i, row in train_df.iterrows():
        row['extra_info']['index'] = i
    for i, row in val_df.iterrows():
        row['extra_info']['index'] = i
    
    # Save
    os.makedirs(os.path.dirname(os.path.abspath(output_train)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_val)), exist_ok=True)
    
    train_df.to_parquet(output_train, index=False)
    val_df.to_parquet(output_val, index=False)
    
    print(f"\nSplit dataset:")
    print(f"  Train: {len(train_df)} examples -> {output_train}")
    print(f"  Val:   {len(val_df)} examples -> {output_val}")
    if augment_factor > 1:
        print(f"  (Augmented {len(train_df)//augment_factor} -> {len(train_df)} training samples)")


def main():
    parser = argparse.ArgumentParser(description="Prepare Verilog Code Fix Dataset")
    
    # Input files
    parser.add_argument("--human-buggy-1-17", type=str,
                        default="/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/VerilogBenchmark/verilog-eval/data/VerilogEval_Human_buggy.jsonl",
                        help="Path to Human_buggy.jsonl (bug types 1-17)")
    parser.add_argument("--human-buggy-18-30", type=str,
                        default="/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/VerilogBenchmark/verilog-eval/data/VerilogEval_Human_buggy_18_30.jsonl",
                        help="Path to Human_buggy_18_30.jsonl")
    parser.add_argument("--machine-input", type=str,
                        default="/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/VerilogBenchmark/verilog-eval/data/VerilogEval_Machine.jsonl",
                        help="Path to Machine.jsonl")
    parser.add_argument("--machine-buggy-output", type=str,
                        default="/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/VerilogBenchmark/verilog-eval/data/VerilogEval_Machine_buggy.jsonl",
                        help="Output path for Machine buggy version")
    
    # API settings for generating buggy Machine dataset
    parser.add_argument("--openai-api-key", type=str, default=None,
                        help="OpenAI API key for generating buggy versions")
    parser.add_argument("--openai-base-url", type=str, default=None,
                        help="OpenAI API base URL")
    parser.add_argument("--model-name", type=str, default="oss",
                        help="Model name for API calls")
    parser.add_argument("--skip-machine-buggy", action="store_true",
                        help="Skip generating buggy versions for Machine dataset")
    
    # Output settings
    parser.add_argument("--merged-output", type=str,
                        default="/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/VerilogBenchmark/verilog-eval/data/VerilogEval_Combined_CodeFix.jsonl",
                        help="Output path for merged jsonl")
    parser.add_argument("--parquet-output", type=str,
                        default="/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/data/verilog_codefix.parquet",
                        help="Output path for parquet file")
    parser.add_argument("--output-train", type=str,
                        default="/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/data/verilog_codefix_train.parquet")
    parser.add_argument("--output-val", type=str,
                        default="/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/data/verilog_codefix_val.parquet")
    
    # Processing settings
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--prompt-template", type=str, default="default", choices=["default", "simple"])
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--max-prompt-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment-factor", type=int, default=3, help="Data augmentation factor (duplicate samples N times)")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Verilog Code Fix Dataset Preparation")
    print("=" * 70)
    
    # Step 1: Load Human buggy datasets
    print("\n[Step 1] Loading Human buggy datasets...")
    human_buggy_1_17 = load_jsonl(args.human_buggy_1_17)
    human_buggy_18_30 = load_jsonl(args.human_buggy_18_30)
    print(f"Loaded {len(human_buggy_1_17)} items from 1-17")
    print(f"Loaded {len(human_buggy_18_30)} items from 18-30")
    
    # Step 2: Process Machine dataset (generate buggy if needed)
    machine_buggy = None
    if not args.skip_machine_buggy:
        if not args.openai_api_key or not args.openai_base_url:
            print("\nError: --openai-api-key and --openai-base-url required for generating buggy Machine dataset")
            print("Or use --skip-machine-buggy to skip this step")
            sys.exit(1)
        
        if os.path.exists(args.machine_buggy_output):
            print(f"\n[Step 2] Loading existing Machine buggy dataset: {args.machine_buggy_output}")
            machine_buggy = load_jsonl(args.machine_buggy_output)
        else:
            print("\n[Step 2] Generating buggy versions for Machine dataset...")
            machine_buggy = process_machine_dataset(
                input_file=args.machine_input,
                output_file=args.machine_buggy_output,
                api_key=args.openai_api_key,
                base_url=args.openai_base_url,
                model_name=args.model_name
            )
    else:
        print("\n[Step 2] Skipping Machine buggy generation (--skip-machine-buggy)")
    
    # Step 3: Merge datasets
    print("\n[Step 3] Merging datasets...")
    merged = merge_datasets(human_buggy_1_17, human_buggy_18_30, machine_buggy)
    save_jsonl(merged, args.merged_output)
    
    # Step 4: Convert to verl parquet format
    print("\n[Step 4] Converting to verl format...")
    convert_to_codefix_format(
        data=merged,
        output_file=args.parquet_output,
        prompt_template=args.prompt_template,
        tokenizer_path=args.tokenizer,
        max_prompt_length=args.max_prompt_length,
    )
    
    # Step 5: Split train/val
    print("\n[Step 5] Splitting train/validation...")
    split_train_val(
        parquet_file=args.parquet_output,
        output_train=args.output_train,
        output_val=args.output_val,
        val_ratio=args.val_ratio,
        seed=args.seed,
        augment_factor=args.augment_factor,
    )
    
    print("\n" + "=" * 70)
    print("Dataset preparation complete!")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  - Merged JSONL: {args.merged_output}")
    print(f"  - Full Parquet: {args.parquet_output}")
    print(f"  - Train:        {args.output_train}")
    print(f"  - Validation:   {args.output_val}")
    print(f"\nTotal samples: {len(merged)}")
    if machine_buggy:
        print(f"  - Human (1-17):  {len(human_buggy_1_17)}")
        print(f"  - Human (18-30): {len(human_buggy_18_30)}")
        print(f"  - Machine:       {len(machine_buggy)}")
    else:
        print(f"  - Human (1-17):  {len(human_buggy_1_17)}")
        print(f"  - Human (18-30): {len(human_buggy_18_30)}")


if __name__ == "__main__":
    main()

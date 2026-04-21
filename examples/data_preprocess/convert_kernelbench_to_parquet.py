#!/usr/bin/env python3
"""
Convert KernelBench torch repair dataset to verl parquet format.

Usage:
    python convert_kernelbench_to_parquet.py \
        --train-jsonl /workspace/S/pengxiong/verl_proj_new/verl-0.4.0/KernelBench/torch_repair_train.jsonl \
        --test-jsonl /workspace/S/pengxiong/verl_proj_new/verl-0.4.0/KernelBench/torch_repair_test.jsonl \
        --output-dir /workspace/S/pengxiong/verl_proj_new/verl-0.4.0/data
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd


SYSTEM_PROMPT = """You are a GPU kernel programming expert. The following code has a bug that causes incorrect output. Your task is to find and fix the bug.

CRITICAL:
1. The buggy code compiles and runs, but produces WRONG results
2. Find the subtle bug and fix it
3. The class name must be "ModelNew" (NOT "Model")
4. Keep the same function signatures for get_inputs() and get_init_inputs()
5. Output ONLY the corrected code, no explanation"""


USER_TEMPLATE = """Here is a buggy GPU kernel code:

```python
{buggy_code}
```

Your task: Fix the bug in this code. The code should compile and produce CORRECT output.

IMPORTANT:
- Class name must be "ModelNew"
- Keep get_inputs() and get_init_inputs() unchanged
- Output the complete corrected code"""


def load_jsonl(filepath: str) -> list[dict]:
    """Load JSONL file."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def convert_to_verl_format(
    data: list[dict],
    data_source: str = "kernelbench_repair"
) -> list[dict]:
    """Convert KernelBench data to verl format."""
    results = []
    
    for idx, item in enumerate(data):
        problem_id = item.get('problem_id', idx)
        problem_name = item.get('problem_name', f'problem_{problem_id}')
        buggy_code = item.get('buggy_code', '')
        bug_type = item.get('bug_type', 'unknown')
        bug_description = item.get('bug_description', '')
        expected_behavior = item.get('expected_behavior', '')
        level = item.get('level', 1)
        
        # Build prompt in chat format
        user_content = USER_TEMPLATE.format(buggy_code=buggy_code)
        
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content}
        ]
        
        # Build ground truth for reward computation
        ground_truth = json.dumps({
            "problem_id": problem_id,
            "problem_name": problem_name,
            "buggy_code": buggy_code,
            "bug_type": bug_type,
            "bug_description": bug_description,
            "expected_behavior": expected_behavior,
            "level": level,
        })
        
        # Build verl row
        row = {
            "prompt": messages,
            "reward_model": {"ground_truth": ground_truth},
            "data_source": data_source,
            "extra_info": {
                "problem_id": problem_id,
                "problem_name": problem_name,
                "level": level,
                "bug_type": bug_type,
                "index": idx,
            },
        }
        results.append(row)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Convert KernelBench to verl parquet")
    parser.add_argument("--train-jsonl", type=str, required=True,
                        help="Path to torch_repair_train.jsonl")
    parser.add_argument("--test-jsonl", type=str, required=True,
                        help="Path to torch_repair_test.jsonl")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for parquet files")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting")
    args = parser.parse_args()
    
    print("=" * 70)
    print("KernelBench Dataset Conversion")
    print("=" * 70)
    
    # Load data
    print("\n[Step 1] Loading JSONL files...")
    train_data = load_jsonl(args.train_jsonl)
    test_data = load_jsonl(args.test_jsonl)
    
    print(f"  Train samples: {len(train_data)}")
    print(f"  Test samples: {len(test_data)}")
    
    # Convert to verl format
    print("\n[Step 2] Converting to verl format...")
    train_verl = convert_to_verl_format(train_data)
    test_verl = convert_to_verl_format(test_data)
    
    # Create DataFrames
    train_df = pd.DataFrame(train_verl)
    test_df = pd.DataFrame(test_verl)
    
    # Use test set as validation (it's the official test set)
    # But we'll split train further for validation during training
    print("\n[Step 3] Creating train/val split from training data...")
    
    # Shuffle train data
    train_df = train_df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    
    # Split: 90% train, 10% val
    val_size = int(len(train_df) * 0.1)
    val_df = train_df[:val_size].reset_index(drop=True)
    train_df_final = train_df[val_size:].reset_index(drop=True)
    
    # Update indices
    for i, row in train_df_final.iterrows():
        row['extra_info']['index'] = i
    for i, row in val_df.iterrows():
        row['extra_info']['index'] = i
    
    print(f"  Final train: {len(train_df_final)} samples")
    print(f"  Validation: {len(val_df)} samples")
    print(f"  Test (official): {len(test_df)} samples")
    
    # Save to parquet
    print("\n[Step 4] Saving parquet files...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    train_path = os.path.join(args.output_dir, "kernelbench_repair_train.parquet")
    val_path = os.path.join(args.output_dir, "kernelbench_repair_val.parquet")
    test_path = os.path.join(args.output_dir, "kernelbench_repair_test.parquet")
    
    train_df_final.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)
    
    print(f"  Train: {train_path}")
    print(f"  Val: {val_path}")
    print(f"  Test: {test_path}")
    
    # Print sample
    print("\n[Step 5] Sample prompt:")
    print("=" * 70)
    sample = train_df_final.iloc[0]
    for msg in sample['prompt']:
        print(f"[{msg['role']}]")
        print(msg['content'][:500] + "..." if len(msg['content']) > 500 else msg['content'])
        print()
    
    print("\n" + "=" * 70)
    print("Conversion complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

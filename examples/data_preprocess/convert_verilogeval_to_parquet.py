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
Convert VerilogEval dataset from JSONL to Parquet format for verl GRPO training.

Usage:
    python convert_verilogeval_to_parquet.py \
        --input /path/to/VerilogEval_Human_buggy_18_30.jsonl \
        --output /path/to/output.parquet \
        --prompt-template default
"""

import argparse
import json
import os
from typing import Optional

import pandas as pd
from transformers import AutoTokenizer


DEFAULT_PROMPT_TEMPLATE = """You are a Verilog design expert. Your task is to complete the Verilog module implementation based on the given module interface.

Please complete the following module:

```verilog
{prompt}
```

Requirements:
1. Complete the module implementation with proper Verilog syntax
2. Ensure the implementation is synthesizable
3. Use standard Verilog-2001 syntax
4. Do not include any testbench code, only the module implementation
5. Output the complete module code including the module declaration

Please provide your implementation between triple backticks like:
```verilog
// your code here
```
"""

SIMPLE_PROMPT_TEMPLATE = """Complete the following Verilog module:

```verilog
{prompt}
```

Provide the complete module implementation.
"""


def convert_verilogeval_to_parquet(
    input_file: str,
    output_file: str,
    prompt_template: str = "default",
    tokenizer_path: Optional[str] = None,
    max_prompt_length: int = 2048,
):
    """
    Convert VerilogEval JSONL to verl-compatible Parquet format.
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output Parquet file
        prompt_template: Which template to use ('default' or 'simple')
        tokenizer_path: Optional tokenizer to check prompt length
        max_prompt_length: Maximum allowed prompt length
    """
    if prompt_template == "default":
        template = DEFAULT_PROMPT_TEMPLATE
    elif prompt_template == "simple":
        template = SIMPLE_PROMPT_TEMPLATE
    else:
        raise ValueError(f"Unknown prompt template: {prompt_template}")
    
    # Load tokenizer if provided
    tokenizer = None
    if tokenizer_path:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    # Read JSONL file
    data = []
    with open(input_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    
    print(f"Loaded {len(data)} examples from {input_file}")
    
    # Process each example
    processed_data = []
    skipped_count = 0
    
    for item in data:
        task_id = item['task_id']
        prompt_code = item['prompt']  # The module interface to complete
        canonical_solution = item['canonical_solution']
        test_code = item['test']
        
        # Build the user prompt
        user_content = template.format(prompt=prompt_code)
        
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
        # Store test code and task_id for reward computation
        ground_truth = json.dumps({
            "task_id": task_id,
            "test": test_code,
            "prompt": prompt_code,
            "canonical_solution": canonical_solution,
        })
        
        # Build row for parquet
        row = {
            # prompt is a list of messages (chat format)
            "prompt": messages,
            
            # reward_model contains ground_truth for reward computation
            "reward_model": {"ground_truth": ground_truth},
            
            # data_source is used to route to the correct reward function
            "data_source": "verilog_eval",
            
            # extra_info contains additional metadata
            "extra_info": {
                "task_id": task_id,
                "index": len(processed_data),
            },
        }
        
        processed_data.append(row)
    
    print(f"Processed {len(processed_data)} examples, skipped {skipped_count}")
    
    # Create DataFrame and save to parquet
    df = pd.DataFrame(processed_data)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    
    # Save to parquet
    df.to_parquet(output_file, index=False)
    print(f"Saved to {output_file}")
    
    # Print sample
    print("\nSample data:")
    sample = processed_data[0]
    print(f"Task ID: {sample['extra_info']['task_id']}")
    print(f"Prompt: {sample['prompt'][0]['content'][:500]}...")
    print(f"Ground truth length: {len(sample['reward_model']['ground_truth'])}")
    
    return output_file


def split_train_val(
    input_file: str,
    output_train: str,
    output_val: str,
    val_ratio: float = 0.1,
    seed: int = 42,
    **kwargs
):
    """
    Convert and split dataset into train and validation sets.
    """
    # First convert to a temporary file
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
        tmp_path = tmp.name
    
    try:
        convert_verilogeval_to_parquet(input_file, tmp_path, **kwargs)
        
        # Load and split
        df = pd.read_parquet(tmp_path)
        
        # Shuffle
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        
        # Split
        val_size = int(len(df) * val_ratio)
        val_df = df[:val_size]
        train_df = df[val_size:]
        
        # Update indices
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        
        # Update extra_info.index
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
        
    finally:
        os.unlink(tmp_path)


def main():
    parser = argparse.ArgumentParser(description="Convert VerilogEval dataset to verl Parquet format")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=str, help="Output Parquet file")
    parser.add_argument("--output-train", type=str, help="Output train Parquet file (for split mode)")
    parser.add_argument("--output-val", type=str, help="Output validation Parquet file (for split mode)")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation set ratio")
    parser.add_argument("--prompt-template", type=str, default="default", choices=["default", "simple"])
    parser.add_argument("--tokenizer", type=str, help="Tokenizer path for length checking")
    parser.add_argument("--max-prompt-length", type=int, default=2048, help="Maximum prompt length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    
    args = parser.parse_args()
    
    if args.output_train and args.output_val:
        # Split mode
        split_train_val(
            args.input,
            args.output_train,
            args.output_val,
            val_ratio=args.val_ratio,
            seed=args.seed,
            prompt_template=args.prompt_template,
            tokenizer_path=args.tokenizer,
            max_prompt_length=args.max_prompt_length,
        )
    elif args.output:
        # Single file mode
        convert_verilogeval_to_parquet(
            args.input,
            args.output,
            prompt_template=args.prompt_template,
            tokenizer_path=args.tokenizer,
            max_prompt_length=args.max_prompt_length,
        )
    else:
        parser.error("Either --output or both --output-train and --output-val must be specified")


if __name__ == "__main__":
    main()

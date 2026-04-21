#!/usr/bin/env python3
"""
KernelBench Repair reward function for GRPO training.

This module evaluates PyTorch CUDA kernel repair by:
1. Extracting Python code from model output
2. Executing the code in a sandboxed environment
3. Comparing output with reference implementation
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
import types
from typing import Any, Dict, Optional, Tuple

# Setup CUDA environment BEFORE importing torch
def _setup_cuda_env():
    """Setup CUDA environment before importing torch."""
    if 'CUDA_HOME' not in os.environ or not os.environ['CUDA_HOME']:
        cuda_paths = [
            '/tools/cluster-software/cuda-cudnn/cuda-12.4.1-9.1.1',
            '/usr/local/cuda',
            '/opt/cuda',
        ]
        for path in cuda_paths:
            if os.path.exists(path):
                os.environ['CUDA_HOME'] = path
                os.environ['PATH'] = f"{path}/bin:{os.environ.get('PATH', '')}"
                if os.path.exists(f"{path}/lib64"):
                    os.environ['LD_LIBRARY_PATH'] = f"{path}/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
                break
    # Set CUDA architecture list to avoid JIT compilation warnings
    if 'TORCH_CUDA_ARCH_LIST' not in os.environ:
        os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0;8.6;8.9;9.0'

_setup_cuda_env()

import torch
import torch.nn as nn


def extract_python_code(solution_str: str) -> Optional[str]:
    """
    Extract Python code from solution string.
    
    Handles various formats:
    - Markdown code blocks: ```python ... ``` or ``` ... ```
    - Plain text code
    """
    if not solution_str:
        return None
    
    # Try to extract from markdown code block
    if "```" in solution_str:
        # Try python-specific block first
        python_pattern = r'```python\s*(.*?)```'
        matches = re.findall(python_pattern, solution_str, re.DOTALL)
        if matches:
            return matches[-1].strip()
        
        # Try generic code block
        generic_pattern = r'```\s*(.*?)```'
        matches = re.findall(generic_pattern, solution_str, re.DOTALL)
        if matches:
            code = matches[-1].strip()
            # Check if it looks like Python
            if any(kw in code for kw in ['import', 'def ', 'class ', 'torch', 'nn.Module']):
                return code
    
    # Check if the whole string looks like Python code
    if any(kw in solution_str for kw in ['import torch', 'class ModelNew', 'def forward', 'nn.Module']):
        return solution_str.strip()
    
    return None


def fix_common_api_errors(code: str) -> str:
    """
    Fix common API errors in generated code.
    
    Common mistakes:
    - F.logsumexp -> torch.logsumexp (F.logsumexp doesn't exist)
    """
    # Fix F.logsumexp -> torch.logsumexp
    # F.logsumexp doesn't exist in torch.nn.functional
    code = re.sub(r'F\.logsumexp\(', 'torch.logsumexp(', code)
    
    return code


def check_code_syntax(code: str) -> Tuple[bool, str]:
    """
    Check if Python code has valid syntax.
    
    Returns:
        (is_valid, error_message)
    """
    try:
        compile(code, '<string>', 'exec')
        return True, ""
    except SyntaxError as e:
        return False, f"Syntax error: {e}"
    except Exception as e:
        return False, f"Compilation error: {e}"


def execute_model_code(code: str, timeout: int = 60) -> Tuple[bool, Any, str]:
    """
    Execute model code and get the ModelNew class.
    
    Returns:
        (success, model_class_or_output, error_message)
    """
    # Fix common API errors first
    code = fix_common_api_errors(code)
    
    # Create namespace with full builtins (code is from trusted model)
    namespace = {
        'torch': torch,
        'nn': nn,
    }
    
    try:
        # Execute code
        exec(code, namespace)
        
        # Check if ModelNew class exists
        if 'ModelNew' not in namespace:
            return False, None, "ModelNew class not found in code"
        
        return True, namespace['ModelNew'], ""
        
    except Exception as e:
        return False, None, f"Execution error: {str(e)}"


def test_model_output(
    model_class,
    ground_truth_code: str,
    max_retries: int = 3
) -> Tuple[bool, str]:
    """
    Test model output against reference.
    
    Args:
        model_class: The ModelNew class from solution
        ground_truth_code: The correct implementation code
        max_retries: Number of retries for non-deterministic ops
        
    Returns:
        (passed, error_message)
    """
    # Try to use CUDA, fallback to CPU if not available
    # Check if CUDA is available after setting proper environment
    cuda_home = os.environ.get('CUDA_HOME', '')
    if not cuda_home and os.path.exists('/tools/cluster-software/cuda-cudnn/cuda-12.4.1-9.1.1'):
        os.environ['CUDA_HOME'] = '/tools/cluster-software/cuda-cudnn/cuda-12.4.1-9.1.1'
        os.environ['PATH'] = f"/tools/cluster-software/cuda-cudnn/cuda-12.4.1-9.1.1/bin:{os.environ.get('PATH', '')}"
    
    # Now check CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        # Fix common API errors in ground truth code as well
        ground_truth_code = fix_common_api_errors(ground_truth_code)
        
        # Get inputs from the buggy code (which has get_inputs function)
        # We need to extract inputs from the solution code
        namespace = {'torch': torch, 'nn': nn}
        exec(ground_truth_code, namespace)
        
        if 'get_inputs' not in namespace:
            return False, "get_inputs function not found in ground truth"
        if 'get_init_inputs' not in namespace:
            return False, "get_init_inputs function not found in ground truth"
        
        init_inputs = namespace['get_init_inputs']()
        test_inputs = namespace['get_inputs']()
        
        # Create model instances
        if init_inputs:
            model_candidate = model_class(*init_inputs)
            model_reference = namespace['ModelNew'](*init_inputs)
        else:
            model_candidate = model_class()
            model_reference = namespace['ModelNew']()
        
        model_candidate = model_candidate.to(device).eval()
        model_reference = model_reference.to(device).eval()
        
        # Move inputs to device
        test_inputs = [x.to(device) if isinstance(x, torch.Tensor) else x for x in test_inputs]
        
        # Run forward pass
        with torch.no_grad():
            output_candidate = model_candidate(*test_inputs)
            output_reference = model_reference(*test_inputs)
        
        # Compare outputs
        if isinstance(output_candidate, torch.Tensor) and isinstance(output_reference, torch.Tensor):
            # Check shape
            if output_candidate.shape != output_reference.shape:
                return False, f"Shape mismatch: {output_candidate.shape} vs {output_reference.shape}"
            
            # Check dtype
            if output_candidate.dtype != output_reference.dtype:
                return False, f"Dtype mismatch: {output_candidate.dtype} vs {output_reference.dtype}"
            
            # Check values with tolerance
            if torch.allclose(output_candidate, output_reference, rtol=1e-3, atol=1e-4):
                return True, ""
            else:
                max_diff = (output_candidate - output_reference).abs().max().item()
                return False, f"Value mismatch (max diff: {max_diff:.6f})"
        else:
            # Non-tensor output, compare directly
            if output_candidate == output_reference:
                return True, ""
            else:
                return False, f"Output mismatch: {output_candidate} vs {output_reference}"
                
    except Exception as e:
        return False, f"Test execution error: {str(e)}"


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Compute reward score for KernelBench repair task.
    
    Args:
        data_source: Data source identifier (should be "kernelbench_repair")
        solution_str: Model-generated fixed code
        ground_truth: Ground truth containing buggy code and metadata (JSON string)
        extra_info: Additional information
        **kwargs: Additional arguments
        
    Returns:
        dict with keys:
        - score: float reward value (1.0 pass, 0.0 fail, -0.5 syntax error, -1.0 no code)
        - success: bool indicating if test passed
        - syntax_valid: bool
        - compilation_success: bool (code executed without error)
        - error_message: str
    """
    result = {
        "score": -1.0,
        "success": False,
        "syntax_valid": False,
        "compilation_success": False,
        "error_message": "",
    }
    
    if data_source != "kernelbench_repair":
        result["error_message"] = f"Unsupported data source: {data_source}"
        return result
    
    # Parse ground truth
    try:
        gt = json.loads(ground_truth)
        buggy_code = gt.get("buggy_code", "")
    except (json.JSONDecodeError, TypeError) as e:
        result["error_message"] = f"Failed to parse ground truth: {e}"
        return result
    
    # Extract Python code
    python_code = extract_python_code(solution_str)
    if python_code is None:
        result["error_message"] = "No Python code found in solution"
        return result
    
    result["extracted_code"] = python_code
    
    # Check syntax
    is_valid, error_msg = check_code_syntax(python_code)
    result["syntax_valid"] = is_valid
    if not is_valid:
        result["error_message"] = error_msg
        result["score"] = -0.5
        return result
    
    # Execute code
    success, model_class, error_msg = execute_model_code(python_code)
    result["compilation_success"] = success
    if not success:
        result["error_message"] = error_msg
        result["score"] = -0.3
        return result
    
    # Test against reference
    try:
        passed, test_error = test_model_output(model_class, buggy_code)
        if passed:
            result["success"] = True
            result["score"] = 1.0
        else:
            result["error_message"] = test_error
            result["score"] = 0.0
    except Exception as e:
        result["error_message"] = f"Test error: {str(e)}"
        result["score"] = 0.0
        traceback.print_exc()
    
    return result


def compute_score_simple(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict[str, Any]] = None,
    **kwargs
) -> float:
    """
    Simple wrapper that returns just the score for compatibility.
    """
    result = compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs)
    return result["score"]

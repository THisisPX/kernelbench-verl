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
VerilogEval reward function for Verilog code synthesis validation.

This module provides reward computation for Verilog code generation tasks
using Icarus Verilog (iverilog) for simulation-based validation.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path
from typing import Dict, Any, Tuple, Optional


def extract_verilog_code(solution_str: str) -> Optional[str]:
    """
    Extract Verilog code from solution string.
    
    Handles various formats:
    - Markdown code blocks: ```verilog ... ``` or ``` ... ```
    - Plain text code
    
    Args:
        solution_str: Raw solution string from model
        
    Returns:
        Extracted Verilog code or None if extraction fails
    """
    if not solution_str:
        return None
    
    # Try to extract from markdown code block
    if "```" in solution_str:
        # Try verilog-specific block first
        verilog_pattern = r'```verilog\s*(.*?)```'
        matches = re.findall(verilog_pattern, solution_str, re.DOTALL)
        if matches:
            return matches[-1].strip()
        
        # Try generic code block
        generic_pattern = r'```\s*(.*?)```'
        matches = re.findall(generic_pattern, solution_str, re.DOTALL)
        if matches:
            code = matches[-1].strip()
            # Check if it looks like Verilog
            if any(keyword in code for keyword in ['module', 'endmodule', 'assign', 'always', 'input', 'output']):
                return code
    
    # Try to find module...endmodule pattern
    module_pattern = r'(module\s+\w+\s*\(.*?)endmodule'
    matches = re.findall(module_pattern, solution_str, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip() + '\nendmodule'
    
    # Check if the whole string is Verilog-like
    if any(keyword in solution_str for keyword in ['module', 'endmodule', 'assign', 'always']):
        return solution_str.strip()
    
    return None


def check_module_syntax(verilog_code: str) -> Tuple[bool, str]:
    """
    Check basic Verilog syntax without running simulation.
    
    Args:
        verilog_code: Verilog code to check
        
    Returns:
        (is_valid, error_message)
    """
    if not verilog_code:
        return False, "Empty code"
    
    # Check for module declaration
    if not re.search(r'\bmodule\b', verilog_code, re.IGNORECASE):
        return False, "No module declaration found"
    
    # Check for endmodule
    if not re.search(r'\bendmodule\b', verilog_code, re.IGNORECASE):
        return False, "No endmodule found"
    
    # Check module name matches "top_module" (required by testbench)
    module_match = re.search(r'\bmodule\s+(\w+)', verilog_code, re.IGNORECASE)
    if not module_match:
        return False, "Cannot parse module name"
    
    module_name = module_match.group(1)
    if module_name != 'top_module':
        # Try to warn but not fail - some tests might accept different names
        pass
    
    # Check for balanced parentheses and brackets
    paren_count = 0
    for char in verilog_code:
        if char == '(':
            paren_count += 1
        elif char == ')':
            paren_count -= 1
            if paren_count < 0:
                return False, "Unbalanced parentheses"
    
    if paren_count != 0:
        return False, "Unbalanced parentheses"
    
    return True, ""


def create_test_files(work_dir: str, dut_code: str, test_code: str) -> Tuple[str, str]:
    """
    Create Verilog source files for testing.
    
    Args:
        work_dir: Working directory
        dut_code: Device Under Test (generated) code
        test_code: Testbench code from dataset
        
    Returns:
        (dut_file_path, test_file_path)
    """
    # Ensure module name is top_module for DUT
    # Some generated code might have different module names
    dut_code = re.sub(
        r'\bmodule\s+\w+\s*\(',
        'module top_module(',
        dut_code,
        count=1,
        flags=re.IGNORECASE
    )
    
    # Write DUT file
    dut_file = os.path.join(work_dir, "top_module.v")
    with open(dut_file, 'w') as f:
        f.write(dut_code)
    
    # Process test code - it may contain reference_module which we keep
    # The testbench instantiates both reference_module and DUT (top_module)
    test_file = os.path.join(work_dir, "testbench.v")
    with open(test_file, 'w') as f:
        f.write(test_code)
    
    return dut_file, test_file


def compile_with_iverilog(work_dir: str, files: list) -> Tuple[bool, str]:
    """
    Compile Verilog files using Icarus Verilog.
    
    Args:
        work_dir: Working directory
        files: List of Verilog files to compile
        
    Returns:
        (success, error_message)
    """
    output_file = os.path.join(work_dir, "simulation")
    
    cmd = ['iverilog', '-o', output_file, '-g2012'] + files
    
    try:
        result = subprocess.run(
            cmd,
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode != 0:
            error_msg = result.stderr.strip() if result.stderr else "Compilation failed"
            return False, error_msg
        
        return True, ""
        
    except subprocess.TimeoutExpired:
        return False, "Compilation timeout"
    except FileNotFoundError:
        return False, "iverilog not found. Please install Icarus Verilog."
    except Exception as e:
        return False, f"Compilation error: {str(e)}"


def run_simulation(work_dir: str) -> Tuple[bool, str, str]:
    """
    Run simulation using vvp.
    
    Args:
        work_dir: Working directory
        
    Returns:
        (passed, output, error_message)
    """
    simulation_file = os.path.join(work_dir, "simulation")
    
    if not os.path.exists(simulation_file):
        return False, "", "Simulation executable not found"
    
    try:
        result = subprocess.run(
            ['vvp', simulation_file],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=60
        )
        
        output = result.stdout + result.stderr
        
        # Check for mismatch count pattern (e.g., "Mismatches: 190 in 214 samples")
        # This is the most reliable indicator from VerilogEval testbenches
        mismatch_pattern = re.search(r'Mismatches:\s*(\d+)', output)
        if mismatch_pattern:
            mismatch_count = int(mismatch_pattern.group(1))
            if mismatch_count > 0:
                return False, output, f"Test failed - {mismatch_count} mismatches"
            else:
                # mismatch_count == 0 means success
                return True, output, ""
        
        # Check for other explicit failure indicators
        # Look for "has X mismatches" where X > 0
        output_mismatch_pattern = re.search(r"has\s+(\d+)\s+mismatches", output, re.IGNORECASE)
        if output_mismatch_pattern:
            mismatch_count = int(output_mismatch_pattern.group(1))
            if mismatch_count > 0:
                return False, output, f"Test failed - {mismatch_count} output mismatches"
        
        # Check for INCORRECT or other clear failure indicators
        if "INCORRECT" in output or "failed" in output.lower() or "error:" in output.lower():
            return False, output, "Test failed - simulation reported errors"
        
        # Check for "no mismatches" or similar success indicators
        if "no mismatches" in output.lower() or "mismatched samples is 0" in output.lower():
            return True, output, ""
        
        # If simulation finished with return code 0 and no obvious failures, assume success
        if result.returncode == 0:
            return True, output, ""
        
        return False, output, f"Simulation failed with return code {result.returncode}"
        
    except subprocess.TimeoutExpired:
        return False, "", "Simulation timeout"
    except FileNotFoundError:
        return False, "", "vvp not found. Please install Icarus Verilog."
    except Exception as e:
        return False, "", f"Simulation error: {str(e)}"


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict[str, Any]] = None,
    **kwargs
) -> float:
    """
    Compute reward score for Verilog code generation.
    
    This function validates the generated Verilog code by:
    1. Extracting Verilog code from the solution string
    2. Syntax checking
    3. Compiling with Icarus Verilog
    4. Running simulation against testbench
    
    Args:
        data_source: Data source identifier (should be "verilog_eval")
        solution_str: Model-generated solution string
        ground_truth: Ground truth containing test code (JSON string)
        extra_info: Additional information
        **kwargs: Additional arguments
        
    Returns:
        float: Reward score between -1.0 and 1.0
        - 1.0: All tests passed
        - 0.0 to 1.0: Partial credit (compilation success but test failed)
        - -0.5: Syntax error
        - -1.0: No valid code found or severe error
    """
    # Only handle verilog_eval data source
    if data_source != "verilog_eval":
        raise NotImplementedError(f"Data source {data_source} not supported by verilog_eval reward function")
    
    # Parse ground truth
    try:
        gt = json.loads(ground_truth)
        test_code = gt.get("test", "")
        task_id = gt.get("task_id", "unknown")
    except (json.JSONDecodeError, TypeError) as e:
        return -1.0
    
    if not test_code:
        return -1.0
    
    # Extract Verilog code from solution
    verilog_code = extract_verilog_code(solution_str)
    if verilog_code is None:
        return -1.0
    
    # Syntax check
    is_valid, error_msg = check_module_syntax(verilog_code)
    if not is_valid:
        return -0.5
    
    # Create temporary working directory
    work_dir = tempfile.mkdtemp(prefix="verilog_eval_")
    
    try:
        # Create test files
        dut_file, test_file = create_test_files(work_dir, verilog_code, test_code)
        
        # Compile
        compile_success, compile_error = compile_with_iverilog(work_dir, [dut_file, test_file])
        if not compile_success:
            # Compilation failed - syntax error or incompatible code
            return -0.3
        
        # Run simulation
        test_passed, sim_output, sim_error = run_simulation(work_dir)
        
        if test_passed:
            return 1.0
        else:
            # Compilation succeeded but tests failed
            # Could give partial credit based on how far it got
            return 0.0
            
    except Exception as e:
        traceback.print_exc()
        return -1.0
    finally:
        # Cleanup
        try:
            shutil.rmtree(work_dir)
        except:
            pass


def compute_score_with_details(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Compute reward score with detailed feedback.
    
    Similar to compute_score but returns a dictionary with detailed information
    for debugging and analysis.
    
    Returns:
        dict with keys:
        - score: float reward value
        - success: bool indicating if all tests passed
        - compilation_success: bool
        - syntax_valid: bool
        - error_message: str
        - simulation_output: str
    """
    result = {
        "score": -1.0,
        "success": False,
        "compilation_success": False,
        "syntax_valid": False,
        "error_message": "",
        "simulation_output": "",
    }
    
    if data_source != "verilog_eval":
        result["error_message"] = f"Unsupported data source: {data_source}"
        return result
    
    # Parse ground truth
    try:
        gt = json.loads(ground_truth)
        test_code = gt.get("test", "")
        task_id = gt.get("task_id", "unknown")
    except (json.JSONDecodeError, TypeError) as e:
        result["error_message"] = f"Failed to parse ground truth: {e}"
        return result
    
    if not test_code:
        result["error_message"] = "No test code in ground truth"
        return result
    
    # Extract Verilog code
    verilog_code = extract_verilog_code(solution_str)
    if verilog_code is None:
        result["error_message"] = "No Verilog code found in solution"
        return result
    
    result["extracted_code"] = verilog_code
    
    # Syntax check
    is_valid, error_msg = check_module_syntax(verilog_code)
    result["syntax_valid"] = is_valid
    if not is_valid:
        result["error_message"] = f"Syntax error: {error_msg}"
        result["score"] = -0.5
        return result
    
    # Create temporary working directory
    work_dir = tempfile.mkdtemp(prefix="verilog_eval_")
    
    try:
        # Create test files
        dut_file, test_file = create_test_files(work_dir, verilog_code, test_code)
        
        # Compile
        compile_success, compile_error = compile_with_iverilog(work_dir, [dut_file, test_file])
        result["compilation_success"] = compile_success
        
        if not compile_success:
            result["error_message"] = f"Compilation failed: {compile_error}"
            result["score"] = -0.3
            return result
        
        # Run simulation
        test_passed, sim_output, sim_error = run_simulation(work_dir)
        result["simulation_output"] = sim_output
        
        if test_passed:
            result["success"] = True
            result["score"] = 1.0
        else:
            result["error_message"] = f"Test failed: {sim_error}"
            result["score"] = 0.0
            
    except Exception as e:
        result["error_message"] = f"Exception: {str(e)}"
        traceback.print_exc()
    finally:
        try:
            shutil.rmtree(work_dir)
        except:
            pass
    
    return result

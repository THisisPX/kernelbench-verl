import json
import math
import traceback
import types
import multiprocessing as mp
import signal
import time


# -------------------------
# 工具函数：安全执行
# -------------------------

def _run_with_timeout(fn, args=(), kwargs=None, timeout=1.0):
    if kwargs is None:
        kwargs = {}

    def target(q):
        try:
            res = fn(*args, **kwargs)
            q.put(("ok", res))
        except Exception as e:
            q.put(("err", traceback.format_exc()))

    q = mp.Queue()
    p = mp.Process(target=target, args=(q,))
    p.start()
    p.join(timeout)

    if p.is_alive():
        p.terminate()
        return "timeout", None

    if q.empty():
        return "err", "empty result"

    return q.get()


# -------------------------
# 主奖励函数
# -------------------------

def io_execution_reward(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
):
    """
    data_source: str
    solution_str: 模型生成的 Python 代码（markdown 或纯代码）
    ground_truth: 含 _inputs/_outputs/assert 的 python 字符串
    extra_info: 可选
    """

    # ---------- 0. 基本 sanity ----------
    if not solution_str or "def " not in solution_str:
        return -1.0

    # ---------- 1. 提取纯 Python 代码 ----------
    if "```" in solution_str:
        try:
            solution_str = solution_str.split("```")[1]
        except Exception:
            return -1.0

    # ---------- 2. 构造执行环境 ----------
    exec_globals = {
        "__builtins__": __builtins__,
        "math": math,
    }

    try:
        exec(solution_str, exec_globals)
    except Exception:
        return -0.6

    # ---------- 3. 加载 ground truth 测试 ----------
    try:
        gt = json.loads(ground_truth)["functional"]
    except Exception:
        return -0.6

    test_globals = {}
    try:
        exec(gt, test_globals)
    except Exception:
        return -0.6

    if "_inputs" not in test_globals or "_outputs" not in test_globals:
        return -0.6

    inputs = test_globals["_inputs"]
    outputs = test_globals["_outputs"]
    deep_eq = test_globals.get("_deep_eq", lambda a, b: a == b)

    # ---------- 4. 找 entry function ----------
    entry_fn = None
    for v in exec_globals.values():
        if isinstance(v, types.FunctionType):
            entry_fn = v
            break

    if entry_fn is None:
        return -1.0

    # ---------- 5. 执行测试 ----------
    passed = 0
    total = len(inputs)

    for inp, expected in zip(inputs, outputs):
        status, res = _run_with_timeout(
            entry_fn,
            args=tuple(inp),
            timeout=1.0,
        )

        if status != "ok":
            continue

        try:
            if deep_eq(res, expected[0]):
                passed += 1
        except Exception:
            continue

    # ---------- 6. reward 计算 ----------
    if passed == 0:
        return -0.2

    ratio = passed / total

    # 平滑奖励（避免 sharp threshold）
    reward = ratio

    # 全通过 bonus
    if passed == total:
        reward = 1.0

    return float(reward)

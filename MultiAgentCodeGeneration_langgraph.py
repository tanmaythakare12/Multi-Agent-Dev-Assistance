# ==============================
# HumanEval Multi-Stage Orchestration (LangGraph version)
# Planner: microsoft/phi-1_5
# Coder: deepseek-ai/deepseek-coder-1.3b-instruct
# Debugger: google/codegemma-2b (fires only on sandbox failure)
# Evaluator: pass@1
#
# LangGraph StateGraph: planner -> coder -> evaluator -> (conditional)
# debugger -> re-evaluator -> END. This is the graph that the README's
# Pass@1 numbers refer to: "Planner + Generator" is pass@1 measured right
# after evaluator_node (pre-debug); "Full Multi-Agent + Debug Loop" is
# pass@1 measured after the conditional debug branch resolves.
#
# Sandbox (resource limits + subprocess isolation) and the AST-equivalence
# / test-verified repair gates are the same ones used in orchestrator.py.
# ==============================

# --- INSTALLATION (Colab) ---
# !pip install transformers datasets accelerate torch langgraph --quiet

import re
import ast
import json
import time
import tempfile
import subprocess
import os
import shutil
import resource
import py_compile
from typing import TypedDict, Optional

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from langgraph.graph import StateGraph, END

# ==============================
# CONFIGURATION
# ==============================
MAX_TASKS = None  # None = full HumanEval
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================
# LOAD MODELS
# ==============================
def load_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto" if DEVICE == "cuda" else None)
    model.eval()
    return tokenizer, model

print("Loading Planner (microsoft/phi-1_5)...")
planner_tokenizer, planner_model = load_model_and_tokenizer("microsoft/phi-1_5")

print("Loading Coder (deepseek-ai/deepseek-coder-1.3b-instruct)...")
coder_tokenizer, coder_model = load_model_and_tokenizer("deepseek-ai/deepseek-coder-1.3b-instruct")

print("Loading Debugger (google/codegemma-2b)...")
debugger_tokenizer, debugger_model = load_model_and_tokenizer("google/codegemma-2b")

# ==============================
# UTILITY FUNCTIONS (unchanged)
# ==============================
def generate_text(model, tokenizer, prompt, max_new_tokens=512):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def extract_code(text):
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


SANDBOX_TIMEOUT_SECONDS = 5
SANDBOX_CPU_SECONDS = 5
SANDBOX_MEMORY_BYTES = 256 * 1024 * 1024  # 256 MB address space cap

SYNTAX_ERROR_MARKERS = [
    "syntaxerror", "invalid syntax", "indentationerror", "taberror",
    "unexpected eof", "eof while parsing", "unterminated", "invalid token",
]
RUNTIME_ERROR_MARKERS = [
    "typeerror", "valueerror", "indexerror", "keyerror", "attributeerror",
    "zerodivisionerror", "nameerror", "assertionerror", "recursionerror",
]


def _sandbox_limits():
    """Applied in the child process (preexec_fn) before exec'ing python3.
    Same caps as orchestrator.py: CPU time, address-space memory, no core
    dumps. See orchestrator.py::_sandbox_limits for the documented
    limitations (no network/filesystem namespace isolation)."""
    resource.setrlimit(resource.RLIMIT_CPU, (SANDBOX_CPU_SECONDS, SANDBOX_CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (SANDBOX_MEMORY_BYTES, SANDBOX_MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_candidate(code, test_code):
    """Execute candidate + test code in a resource-limited, isolated
    subprocess (dedicated temp dir, stripped env, CPU/memory/time caps)."""
    sandbox_dir = tempfile.mkdtemp(prefix="codeweave_sandbox_")
    tmp_path = os.path.join(sandbox_dir, "candidate.py")
    with open(tmp_path, "w") as f:
        f.write(code + "\n" + test_code)

    minimal_env = {"PATH": "/usr/bin:/bin", "HOME": sandbox_dir}
    try:
        res = subprocess.run(
            ["python3", tmp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=sandbox_dir,
            env=minimal_env,
            timeout=SANDBOX_TIMEOUT_SECONDS,
            preexec_fn=_sandbox_limits,
        )
        if res.returncode == 0:
            return "PASS"
        err = res.stderr.strip().splitlines()
        return "FAIL: " + (err[-1] if err else res.stderr.strip())
    except subprocess.TimeoutExpired:
        return "FAIL: execution timed out (possible infinite loop)"
    finally:
        shutil.rmtree(sandbox_dir, ignore_errors=True)


def classify_error(verdict: str) -> Optional[str]:
    lowered = verdict.lower()
    if any(m in lowered for m in SYNTAX_ERROR_MARKERS):
        return "syntax"
    if any(m in lowered for m in RUNTIME_ERROR_MARKERS):
        return "runtime"
    return None  # unrecognized failure (e.g. plain AssertionError) - no repair attempt


def ast_equivalent(src1, src2):
    try:
        a1, a2 = ast.parse(src1), ast.parse(src2)
    except Exception:
        return False

    def _normalize(node):
        for field, value in list(ast.iter_fields(node)):
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        _normalize(item)
            elif isinstance(value, ast.AST):
                _normalize(value)
        for attr in ("lineno", "col_offset", "end_lineno", "end_col_offset"):
            if hasattr(node, attr):
                try:
                    delattr(node, attr)
                except Exception:
                    pass

    _normalize(a1)
    _normalize(a2)
    return ast.dump(a1, include_attributes=False) == ast.dump(a2, include_attributes=False)


# ==============================
# LANGGRAPH STATE + NODES
# ==============================
class TaskState(TypedDict):
    task_id: str
    prompt: str
    test_code: str
    planner_output: str
    coder_output: str
    candidate_code: str
    verdict: str
    pre_debug_verdict: str  # verdict right after evaluator_node, before any repair
    debug_attempted: bool
    debug_error_class: Optional[str]


def planner_node(state: TaskState) -> TaskState:
    planner_prompt = f"Provide a clear plan on how to implement the following function, step by step:\n\n{state['prompt']}"
    planner_output = generate_text(planner_model, planner_tokenizer, planner_prompt, max_new_tokens=256)
    print("\n📘 Planner Output:\n", planner_output.strip())
    return {**state, "planner_output": planner_output}


def coder_node(state: TaskState) -> TaskState:
    coder_prompt = (
        f"Using the following plan, write a correct Python implementation.\n"
        f"PLAN:\n{state['planner_output']}\n"
        f"PROMPT:\n{state['prompt']}\n"
        f"Return only code inside a single ```python``` block."
    )
    coder_output = generate_text(coder_model, coder_tokenizer, coder_prompt, max_new_tokens=512)
    candidate_code = extract_code(coder_output)
    print("\n💻 Coder Output:\n", candidate_code[:500])
    return {**state, "coder_output": coder_output, "candidate_code": candidate_code}


def evaluator_node(state: TaskState) -> TaskState:
    verdict = run_candidate(state["candidate_code"], state["test_code"])
    print("\n🧮 Verdict (pre-debug):", verdict)
    return {**state, "verdict": verdict, "pre_debug_verdict": verdict}


def debugger_node(state: TaskState) -> TaskState:
    """Feeds the sandboxed runtime/syntax error back to the Debugger LLM and
    re-tests the fix. Two safety gates, mirroring orchestrator.py:
      - syntax errors: fix accepted only if the AST is unchanged (can't
        alter logic, only e.g. a missing colon).
      - runtime errors: fix accepted only if it re-passes the test suite
        (AST necessarily changes for a real logic fix, so the test is the
        safety net instead)."""
    error_class = classify_error(state["verdict"])
    if error_class is None:
        return {**state, "debug_attempted": False, "debug_error_class": None}

    buggy_code = state["candidate_code"]
    if error_class == "syntax":
        prompt = f"""Fix ONLY syntax errors in the following Python code.
Do NOT change logic or function signatures. Return ONLY corrected code inside one ```python``` block.

```python
{buggy_code}
```"""
    else:
        prompt = f"""The following Python code raises a runtime error. Fix the bug.
Keep the function signature the same. Return ONLY corrected code inside one ```python``` block.

```python
{buggy_code}
```"""

    fixed_raw = generate_text(debugger_model, debugger_tokenizer, prompt, max_new_tokens=512)
    fixed_code = extract_code(fixed_raw)
    print("\n🛠️ Debugger Output:\n", fixed_code[:500])

    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
            tf.write(fixed_code)
            tmp = tf.name
        py_compile.compile(tmp, doraise=True)
    except Exception:
        return {**state, "debug_attempted": True, "debug_error_class": error_class}
    finally:
        if tmp:
            os.remove(tmp)

    if error_class == "syntax":
        accepted = ast_equivalent(buggy_code, fixed_code)
    else:
        accepted = run_candidate(fixed_code, state["test_code"]) == "PASS"

    if accepted:
        return {**state, "candidate_code": fixed_code, "debug_attempted": True, "debug_error_class": error_class}
    return {**state, "debug_attempted": True, "debug_error_class": error_class}


def re_evaluator_node(state: TaskState) -> TaskState:
    verdict = run_candidate(state["candidate_code"], state["test_code"])
    print("\n🧮 Verdict (post-debug):", verdict)
    return {**state, "verdict": verdict}


def route_after_eval(state: TaskState) -> str:
    """Conditional edge: only enter the debug loop on a repairable failure."""
    if state["verdict"].lower().startswith("pass"):
        return "end"
    return "debug" if classify_error(state["verdict"]) is not None else "end"


graph = StateGraph(TaskState)
graph.add_node("planner", planner_node)
graph.add_node("coder", coder_node)
graph.add_node("evaluator", evaluator_node)
graph.add_node("debugger", debugger_node)
graph.add_node("re_evaluator", re_evaluator_node)
graph.set_entry_point("planner")
graph.add_edge("planner", "coder")
graph.add_edge("coder", "evaluator")
graph.add_conditional_edges("evaluator", route_after_eval, {"debug": "debugger", "end": END})
graph.add_edge("debugger", "re_evaluator")
graph.add_edge("re_evaluator", END)

app = graph.compile()

# ==============================
# LOAD HUMAN EVAL DATASET + RUN
# ==============================
if __name__ == "__main__":
    dataset = load_dataset("openai_humaneval", split="test")
    results = []
    passed_pre_debug = 0
    passed_post_debug = 0
    start_time = time.time()

    for idx, task in enumerate(dataset):
        if MAX_TASKS and idx >= MAX_TASKS:
            break

        print("=" * 80)
        print(f"Task {idx + 1}: {task['task_id']}")
        print("-" * 80)
        print(task["prompt"])
        print("-" * 80)

        final_state = app.invoke(
            {
                "task_id": task["task_id"],
                "prompt": task["prompt"],
                "test_code": task["test"],
                "planner_output": "",
                "coder_output": "",
                "candidate_code": "",
                "verdict": "",
                "pre_debug_verdict": "",
                "debug_attempted": False,
                "debug_error_class": None,
            }
        )

        if final_state["pre_debug_verdict"].startswith("PASS"):
            passed_pre_debug += 1
        if final_state["verdict"].startswith("PASS"):
            passed_post_debug += 1

        results.append(final_state)
        n = len(results)
        print(f"📊 Running pass@1 pre-debug:  {passed_pre_debug}/{n} = {passed_pre_debug/n*100:.2f}%")
        print(f"📊 Running pass@1 post-debug: {passed_post_debug}/{n} = {passed_post_debug/n*100:.2f}%\n")

    elapsed = time.time() - start_time
    n = len(results)
    print("=" * 80)
    print(f"Evaluation Complete: {n} tasks")
    print(f"Pass@1 (Planner + Coder, pre-debug):        {passed_pre_debug/n*100:.2f}%")
    print(f"Pass@1 (Full pipeline w/ Debug Loop):        {passed_post_debug/n*100:.2f}%")
    print(f"Debug loop contribution:                     +{(passed_post_debug-passed_pre_debug)/n*100:.2f} pp")
    print(f"Time: {elapsed/60:.1f} min")

    with open("humaneval_orchestration_results_langgraph.json", "w") as f:
        json.dump(results, f, indent=2)

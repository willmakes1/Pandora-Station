"""Bounded JavaScript skills in a separate no-host-bindings QuickJS process.

This is a language-VM boundary, NOT an OS sandbox. There are no host callbacks
or FS/network/process bindings inside JavaScript. The parent validates returned
action requests; it never executes them here. The app must still enforce current
user policy, provenance, budgets, and interruption before dispatching any action.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ENGINE_VERSION = "0.18.0.1"
MAX_CODE_CHARS = 262144
MAX_CONTEXT_BYTES = 262144
MAX_OUTPUT_BYTES = 1048576
MAX_OUTPUT_TEXT_CHARS = 262144
WALL_TIMEOUT_SECONDS = 2.0
WORKER_PATH = Path(__file__).with_name("skill_sandbox_worker.py").resolve()


class SkillSandboxError(RuntimeError):
    pass


class SkillCompileError(SkillSandboxError):
    """The fixed worker rejected syntax without executing candidate source."""


class SkillSandboxTimeout(SkillSandboxError):
    pass


class SkillSandboxCancelled(SkillSandboxError):
    pass


def engine_status():
    """Inspect the dependency without loading native engine code in the parent."""
    try:
        version = importlib.metadata.version("quickjs-ng")
        available = version == ENGINE_VERSION and importlib.util.find_spec("quickjs") is not None
    except (ImportError, ValueError, importlib.metadata.PackageNotFoundError):
        version, available = None, False
    return {"available": available, "engine": "quickjs-ng", "version": version,
            "required_version": ENGINE_VERSION, "boundary": "language_vm_not_os_sandbox",
            "message": "QuickJS skill engine is ready." if available else
                       f"Install quickjs-ng=={ENGINE_VERSION} in Pandora's Python environment."}


def _encoded(value, maximum, name):
    try:
        data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError, UnicodeError) as exc:
        raise SkillSandboxError(f"{name} must be finite JSON data.") from exc
    if len(data) > maximum:
        raise SkillSandboxError(f"{name} exceeds its {maximum}-byte limit.")
    return data


def valid_output_text(text):
    """Keep host checkpoints and saved skill output within the worker's text contract."""
    return isinstance(text, str) and len(text) <= MAX_OUTPUT_TEXT_CHARS and "\0" not in text


def _validate_result(result):
    _encoded(result, MAX_OUTPUT_BYTES, "Skill output")
    if not isinstance(result, dict) or set(result) - {"text", "actions"}:
        raise SkillSandboxError("Skill output must contain only optional text and actions.")
    if "text" in result and not valid_output_text(result["text"]):
        raise SkillSandboxError(f"Skill text must be at most {MAX_OUTPUT_TEXT_CHARS} characters without NUL.")
    if "actions" in result:
        actions = result["actions"]
        if not isinstance(actions, list) or len(actions) > 4:
            raise SkillSandboxError("A skill may return at most four actions.")
        if len(json.dumps(actions, ensure_ascii=False, allow_nan=False, separators=(",", ":"))) > 1048576:
            raise SkillSandboxError("Skill actions exceed 1048576 JSON characters.")
        if actions:
            # Late import avoids registry/runtime import cycles. This is trusted
            # parent-side validation, never a Python binding exposed to the VM.
            try:
                from .local_skills import validate_skill_steps
                result["actions"] = validate_skill_steps(actions)
            except (ImportError, ValueError, RuntimeError) as exc:
                raise SkillSandboxError(f"Unsupported skill action: {exc}") from exc
        _encoded(result, MAX_OUTPUT_BYTES, "Normalized skill output")
    return result


def _validate_code(code):
    if not isinstance(code, str) or not code.strip() or len(code) > MAX_CODE_CHARS or "\0" in code:
        raise SkillSandboxError("Skill code must be 1–262144 characters without NUL.")


def run_skill(code, context, *, cancel=None):
    """Run one skill with fixed resources; return JSON data without side effects."""
    _validate_code(code)
    if not isinstance(context, dict):
        raise SkillSandboxError("Skill context must be a JSON object.")
    _encoded(context, MAX_CONTEXT_BYTES, "Skill context")
    return _validate_result(_worker_request({"code": code, "context": context}, cancel=cancel))


def check_skill_code(code, *, cancel=None):
    """Compile in the fixed VM without executing the source or calling run.

    Syntax validity is not a correctness test or proof that run is defined.
    """
    _validate_code(code)
    result = _worker_request({"code": code, "mode": "compile"}, cancel=cancel)
    if not isinstance(result, dict) or set(result) != {"syntax_valid"} or result['syntax_valid'] is not True:
        raise SkillSandboxError("Skill compiler returned an invalid response.")
    return result


def _worker_request(request, *, cancel=None):
    payload = _encoded(request, 4 * 1024**2, "Skill request")
    if cancel is not None and cancel.is_set():
        raise SkillSandboxCancelled("Skill was interrupted before execution.")
    if not WORKER_PATH.is_file():
        raise SkillSandboxError("Pandora's fixed skill worker is missing.")
    # -I ignores PYTHONPATH, user site, and cwd imports. -B avoids pycache writes;
    # UTF-8 is explicit because isolated mode ignores PYTHON* environment flags.
    command = [str(Path(sys.executable).resolve()), "-I", "-B", "-u", "-X", "utf8", str(WORKER_PATH)]
    environment = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=str(WORKER_PATH.parent), env=environment, shell=False, close_fds=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:
        raise SkillSandboxError("The isolated skill worker could not start.") from exc
    deadline = time.monotonic() + WALL_TIMEOUT_SECONDS
    first = True
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise SkillSandboxCancelled("Skill execution was interrupted.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SkillSandboxTimeout("Skill exceeded the parent process time limit.")
            try:
                stdout, stderr = process.communicate(input=payload if first else None, timeout=min(.05, remaining))
                break
            except subprocess.TimeoutExpired:
                first = False
        if cancel is not None and cancel.is_set():
            raise SkillSandboxCancelled("Skill result was discarded after interruption.")
        if len(stdout) > MAX_OUTPUT_BYTES + 128 or len(stderr) > 4096:
            raise SkillSandboxError("Skill worker exceeded its output protocol limit.")
        if process.returncode:
            raise SkillSandboxError(f"Skill worker exited unsuccessfully ({process.returncode}).")
        try:
            response = json.loads(stdout.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise SkillSandboxError("Skill worker returned invalid JSON.") from exc
        if not isinstance(response, dict) or type(response.get("ok")) is not bool:
            raise SkillSandboxError("Skill worker returned an invalid response envelope.")
        if not response["ok"]:
            error = (SkillCompileError if request.get('mode') == 'compile' and response.get('kind') == 'compile_syntax'
                     else SkillSandboxTimeout if response.get("kind") == "time_limit" else SkillSandboxError)
            raise error(str(response.get("error", "Skill execution failed."))[:500])
        if set(response) != {"ok", "result"}:
            raise SkillSandboxError("Skill worker returned unexpected response fields.")
        return response["result"]
    finally:
        if process.poll() is None:
            process.kill()
        try:
            process.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()


class SkillSandbox:
    """Small interface for callers that prefer an object; limits stay fixed."""
    run = staticmethod(run_skill)
    status = staticmethod(engine_status)

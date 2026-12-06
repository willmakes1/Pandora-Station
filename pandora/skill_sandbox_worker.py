"""Fixed isolated-process QuickJS worker. Never import Pandora or bind host calls.

This is a language VM with resource limits, not an OS security sandbox. The
trusted Python process necessarily has OS access; generated JavaScript receives
none of its objects, modules, filesystem, networking, or process capabilities.
"""
from __future__ import annotations

import importlib.metadata
import json
import sys

ENGINE_VERSION = "0.18.0.1"
MAX_INPUT_BYTES = 4 * 1024**2
MAX_CODE_CHARS = 262144
MAX_CONTEXT_BYTES = 262144
MAX_OUTPUT_BYTES = 1048576
MEMORY_BYTES = 32 * 1024 * 1024
STACK_BYTES = 256 * 1024
CPU_SECONDS = .25

# Capture trusted JS primitives in a private closure before evaluating any skill.
# The closure itself is kept only as a Python-side JS function handle, never a
# global that generated code can replace. No Python callable enters this realm.
DRIVER = r'''
(() => {
  "use strict";
  const parse = JSON.parse, stringify = JSON.stringify, compile = Function;
  const freeze = Object.freeze, create = Object.create, setPrototype = Object.setPrototypeOf;
  const descriptors = Object.getOwnPropertyDescriptors, keys = Reflect.ownKeys;
  const prototype = Object.getPrototypeOf, apply = Reflect.apply;
  const isArray = Array.isArray, finite = Number.isFinite;
  const number = Number, string = String, ErrorType = Error;
  const indexOf = Function.prototype.call.bind(String.prototype.indexOf);
  const indexPattern = /^(0|[1-9][0-9]*)$/;
  const validIndex = Function.prototype.call.bind(RegExp.prototype.test, indexPattern);
  const objectPrototype = Object.prototype, arrayPrototype = Array.prototype;
  const has = Function.prototype.call.bind(Object.prototype.hasOwnProperty);
  Object.defineProperty(Math, "random", {
    value: () => { throw new ErrorType("Math.random is disabled; use the supplied context to choose actions"); },
    writable: false, configurable: false
  });
  freeze(Math);
  Object.defineProperty(globalThis, "Math", {value: Math, writable: false, configurable: false});
  freeze(objectPrototype); freeze(arrayPrototype); freeze(Function.prototype);
  let count = 0;
  function copy(value, depth, immutable) {
    if (++count > 4096 || depth > 24) throw new Error("JSON structure is too deep or large");
    if (value === null || typeof value === "string" || typeof value === "boolean") return value;
    if (typeof value === "number") {
      if (!finite(value)) throw new Error("Nonfinite numbers are not JSON results");
      return value;
    }
    if (typeof value !== "object") throw new Error("Only JSON data may cross the VM boundary");
    const array = isArray(value), proto = prototype(value);
    if (proto !== null && proto !== (array ? arrayPrototype : objectPrototype))
      throw new Error("Custom object prototypes are not JSON data");
    const props = descriptors(value), names = keys(props), out = array ? [] : create(null);
    if (array && !immutable) setPrototype(out, null);
    for (let i = 0; i < names.length; i++) {
      const key = names[i];
      if (typeof key !== "string") throw new Error("Symbol properties are not JSON data");
      const desc = props[key];
      if (!has(desc, "value")) throw new Error("Accessor properties are not JSON data");
      if (array && key === "length") continue;
      if (array && (!validIndex(key) || number(key) >= value.length))
        throw new Error("Custom array properties are not JSON data");
      out[key] = copy(desc.value, depth + 1, immutable);
    }
    if (array) {
      if (out.length !== value.length) throw new Error("Sparse arrays are not JSON data");
      for (let i = 0; i < out.length; i++) if (!has(out, string(i))) throw new ErrorType("Sparse arrays are not JSON data");
    }
    return immutable ? freeze(out) : out;
  }
  return (source, contextJSON) => {
    count = 0;
    const context = copy(parse(contextJSON), 0, true);
    const makeRun = compile('"use strict";\n' + source + '\n;return typeof run === "function" ? run : null;');
    const run = apply(makeRun, undefined, []);
    if (typeof run !== "function") throw new Error("Skill must define function run(context)");
    const returned = apply(run, undefined, [context]);
    count = 0;
    const result = copy(returned, 0, false);
    if (!result || typeof result !== "object" || isArray(result)) throw new Error("Skill must return an object");
    const names = keys(result);
    for (let i = 0; i < names.length; i++) if (names[i] !== "text" && names[i] !== "actions")
      throw new Error("Unknown skill result field");
    if (has(result, "text") && (typeof result.text !== "string" || result.text.length > 262144 || indexOf(result.text, "\u0000") !== -1))
      throw new Error("Result text must be a string of at most 262144 characters");
    if (has(result, "actions")) {
      if (!isArray(result.actions) || result.actions.length > 4) throw new Error("At most four actions may be returned");
      for (let i = 0; i < result.actions.length; i++) {
        const item = result.actions[i];
        if (!item || typeof item !== "object" || isArray(item) || keys(item).length !== 2 ||
            !has(item, "action") || !has(item, "parameters") || typeof item.action !== "string" ||
            !item.parameters || typeof item.parameters !== "object" || isArray(item.parameters))
          throw new Error("Each action requires exactly action and parameters");
      }
      if (stringify(result.actions).length > 1048576) throw new Error("Returned actions exceed 1048576 JSON characters");
    }
    return stringify(result);
  };
})()
'''

COMPILER = r'''source => {
  Function('"use strict";\n' + source + '\n;return typeof run === "function" ? run : null;');
  return true;
}'''


def reject_constant(_value):
    raise ValueError("Nonfinite JSON values are not permitted.")


def execute(request):
    compile_only = isinstance(request, dict) and set(request) == {'code', 'mode'} and request.get('mode') == 'compile'
    if not compile_only and (not isinstance(request, dict) or set(request) != {"code", "context"}):
        raise ValueError("Worker requires code/context or code/mode=compile.")
    code, context = request["code"], {} if compile_only else request["context"]
    if not isinstance(code, str) or not code.strip() or len(code) > MAX_CODE_CHARS or "\0" in code:
        raise ValueError("Skill code must be 1–262144 characters without NUL.")
    if not isinstance(context, dict):
        raise ValueError("Skill context must be a JSON object.")
    encoded = json.dumps(context, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > MAX_CONTEXT_BYTES:
        raise ValueError("Skill context exceeds 262144 UTF-8 bytes.")
    try:
        if importlib.metadata.version("quickjs-ng") != ENGINE_VERSION:
            raise ImportError("The pinned QuickJS-NG version is not installed.")
        import quickjs
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        return {"ok": False, "kind": "engine_unavailable", "error": f"Install quickjs-ng=={ENGINE_VERSION} in Pandora's Python environment."}
    vm = quickjs.Context()
    vm.set_memory_limit(MEMORY_BYTES)
    vm.set_max_stack_size(STACK_BYTES)
    vm.set_time_limit(CPU_SECONDS)
    if compile_only:
        # Constructing a function compiles its body without invoking it. Even
        # source containing top-level loops/throws cannot run during preflight.
        try:
            return {'ok': True, 'result': {'syntax_valid': vm.eval(COMPILER)(code) is True}}
        except quickjs.JSException as exc:
            # Only this non-executing compiler path can produce this category.
            # Runtime throws and engine/resource failures keep distinct kinds.
            if str(exc).startswith('SyntaxError:'):
                return {'ok': False, 'kind': 'compile_syntax', 'error': str(exc)[:500]}
            raise
    invoke = vm.eval(DRIVER)
    # One call covers compilation, execution, result traversal and stringify.
    # No event loop, module loader, add_callable, or execute_pending_job is used.
    result_json = invoke(code, encoded)
    if not isinstance(result_json, str) or len(result_json.encode("utf-8")) > MAX_OUTPUT_BYTES:
        raise ValueError("Skill result exceeds 1048576 UTF-8 bytes.")
    result = json.loads(result_json, parse_constant=reject_constant)
    return {"ok": True, "result": result}


def main():
    try:
        payload = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        if len(payload) > MAX_INPUT_BYTES:
            raise ValueError("Worker request exceeds its input limit.")
        request = json.loads(payload.decode("utf-8"), parse_constant=reject_constant)
        response = execute(request)
    except BaseException as exc:
        message = str(exc)[:500]
        lowered = message.casefold()
        kind = "time_limit" if "interrupted" in lowered else "resource_limit" if any(
            word in lowered for word in ("out of memory", "stack overflow", "memoryerror")) else "invalid_result"
        response = {"ok": False, "kind": kind, "error": message or type(exc).__name__}
    # Compact, bounded protocol only. Generated code never receives stdout.
    encoded = json.dumps(response, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_OUTPUT_BYTES + 128:
        encoded = b'{"ok":false,"kind":"invalid_result","error":"Worker response exceeded its bound."}'
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()

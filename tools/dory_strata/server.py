"""Local Strata Engine implementation for NVIDIA Dory 2.0.

The upstream Strata frontend owns the turn queue, template rendering, stop
handling, reasoning budgets, structured output checks, and OpenAI streaming.
The two local workers use the same Strata sampler. The CUDA worker owns its
tokenizer, projections, recurrent state and attention independently of llama.cpp.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import os
import secrets
import sys
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path


if not __package__:
    # -I ignores the working directory and PYTHONPATH. Import only siblings.
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def _load(binary_dir: Path, native=False):
    directory = binary_dir.resolve(strict=True)
    dll = directory.parent / "strata" / ("dory_strata.dll" if os.name == "nt" else "libdory_strata.so")
    if native:
        dll = directory.parent / "native" / "dory_cuda.dll"
    if os.name == "nt":
        # Keep delay-loaded CUDA dependencies restricted to the dedicated runtime.
        search = os.add_dll_directory(str(directory))
    lib = C.CDLL(str(dll))
    if os.name == "nt":
        lib._search = search
    ptr, text, flag, i, real = C.c_void_p, C.c_char_p, C.c_bool, C.c_int, C.c_float
    ids = C.POINTER(C.c_int32)
    signatures = {
        "error": (text,), "open": (ptr, text, i, i, i, i, flag, flag, flag), "close": (None, ptr),
        "size": (i, ptr), "eos": (i, ptr), "template": (text, ptr), "controls": (i, ptr, ids, i),
        "encode": (i, ptr, text, i, flag, ids, i), "piece": (i, ptr, i, ptr, i),
        "reset": (i, ptr, C.c_uint64, real, real, real, i, i, i),
        "eval": (i, ptr, ids, i), "sample": (i, ptr),
        "checkpoint": (i, ptr, ptr, i), "restore": (i, ptr, ptr, i, i),
        "sync": (None, ptr),
    }
    if native:
        for name in ("open", "size", "eos", "template", "controls", "encode", "piece"):
            del signatures[name]
        if not hasattr(lib, "ds_create_multi"):
            raise RuntimeError("Dory CUDA needs a rebuild. Run scripts/build_dory_native.py and restart Pandora.")
        signatures.update(create_multi=(ptr, i, i, i), upload=(i, ptr, text, i, i, i, ptr, C.c_size_t),
                          ready=(i, ptr), sync=(i, ptr), logits=(i, ptr, ptr, i),
                          draft=(i, ptr, i), verify=(i, ptr, i, i), draw=(i, ptr, i),
                          commit=(i, ptr, i), prefill=(i, ptr, ids, i, flag), prefill_mib=(i, ptr))
        if hasattr(lib, "ds_max_draft_tokens"):
            signatures["max_draft_tokens"] = (i,)
        if hasattr(lib, "ds_draft_many"):
            signatures["draft_many"] = (i, ptr, i, i, i, ids)
        if hasattr(lib, "ds_settle"):
            signatures["settle"] = (i, ptr, i)
        if hasattr(lib, "ds_create_lookup") and hasattr(lib, "ds_lookup_verify"):
            signatures.update(create_lookup=(ptr, i, i, i), lookup_verify=(i, ptr, i, ids, i))
        if all(hasattr(lib, name) for name in
               ("ds_create_q4_lanes", "ds_lanes_evaluate", "ds_lanes_draw", "ds_lanes_commit")):
            signatures.update(create_q4_lanes=(ptr, i, i, i, i),
                              lanes_evaluate=(i, ptr, i, ids, i, i, ids),
                              lanes_draw=(i, ptr, i, i), lanes_commit=(i, ptr, i, i, flag))
        if hasattr(lib, "ds_q4_lookahead"):
            signatures["q4_lookahead"] = (i, ptr)
        if hasattr(lib, "ds_create_q4"):
            signatures["create_q4"] = (ptr, i, i)
        if hasattr(lib, "ds_create_q4_lookup"):
            signatures["create_q4_lookup"] = (ptr, i, i, i)
        if hasattr(lib, "ds_set_source_format"):
            signatures["set_source_format"] = (i, ptr, i)
        if hasattr(lib, "ds_device_draft_mib"):
            signatures["device_draft_mib"] = (i, ptr)
        if hasattr(lib, "ds_parallel_window"):
            signatures.update(parallel_window=(i,), enable_parallel=(i, ptr, i),
                              parallel_propose=(i, ptr, i, ids, i, i, ids),
                              parallel_verify=(i, ptr, i, ids, i))
    for name, (restype, *argtypes) in signatures.items():
        fn = getattr(lib, "ds_" + name)
        fn.restype, fn.argtypes = restype, argtypes
    return lib


class DoryEngine:
    self_draft = False
    lookup_draft = False
    q4_lanes = False
    plain_q4 = False
    lane_count = 0
    lookahead = 0
    adaptive_draft = False
    draft_window_max = 0
    parallel_draft = False
    parallel_window = 0
    native = False
    lane_diagnostics = False

    def __init__(self, args):
        self.lib = _load(args.bin)
        self.max_context = args.ctx_size
        self.active_loops = args.loops
        self.request = threading.local()
        self.owner = None
        self.prompt_cache = args.prompt_cache
        self.points = {}
        self.last = {}
        self.model_path = str(args.model.resolve(strict=True))
        self.lock = threading.Lock()
        self.ctx = self.lib.ds_open(self.model_path.encode(), args.loops, args.ctx_size,
                                    args.threads, args.threads_batch, args.cpu, args.last_loop_kv,
                                    args.kv_type == "q8_0")
        if not self.ctx:
            self._checked(-1)
        self.tokens = range(self.lib.ds_size(self.ctx))
        self.special_ids = {"eos": self.lib.ds_eos(self.ctx)}
        controls = (C.c_int32 * len(self.tokens))()
        n = self._checked(self.lib.ds_controls(self.ctx, controls, len(controls)))
        self.control_tokens = [self.token_bytes(t).decode("utf-8") for t in controls[:n]]

    def _checked(self, code):
        if code < 0:
            raise RuntimeError(self.lib.ds_error().decode("utf-8", errors="replace") or "Dory backend error")
        return code

    def template(self, server):
        source = self.vocab.template_source.encode() if self.native else self.lib.ds_template(self.ctx)
        if not source or b"enable_thinking" not in source:
            raise ValueError("The Dory GGUF is missing its thinking-aware chat template")
        # ChatTemplate requires a file. It reads the source once in __init__.
        with tempfile.TemporaryDirectory(prefix="dory-template-") as tmp:
            path = Path(tmp) / "dory.jinja"
            path.write_bytes(source)
            return server.ChatTemplate(path)

    def _encode(self, text, special):
        if not text:
            return []
        data = text.encode("utf-8")
        cap = len(data) + 16
        ids = (C.c_int32 * cap)()
        n = self.lib.ds_encode(self.ctx, data, len(data), special, ids, cap)
        if n < 0:
            raise ValueError("Dory tokenization failed")
        return ids[:n]

    def encode(self, text, parse_special=False, plain=()):
        # Strata distinguishes template controls from quoted marker text.
        ids, start = [], 0
        for left, right in plain:
            ids.extend(self._encode(text[start:left], parse_special))
            ids.extend(self._encode(text[left:right], False))
            start = right
        ids.extend(self._encode(text[start:], parse_special))
        return ids

    @lru_cache(maxsize=4096)
    def token_bytes(self, token):
        if token not in self.tokens:
            raise ValueError("Invalid Dory token")
        buf = C.create_string_buffer(256)
        n = self.lib.ds_piece(self.ctx, token, buf, len(buf))
        if n < 0:
            buf = C.create_string_buffer(-n)
            n = self._checked(self.lib.ds_piece(self.ctx, token, buf, len(buf)))
        return buf.raw[:n]

    def decode(self, ids):
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8", errors="replace")

    def _eval(self, ids):
        buf = (C.c_int32 * len(ids))(*ids)
        self._checked(self.lib.ds_eval(self.ctx, buf, len(buf)))

    def _prefill(self, ids, final):
        self._eval(ids)

    def _restore_prefix(self, ids, loops):
        """Keep only consecutive, exactly matching full batches in the same context."""
        if not self.request.cache or loops != self.active_loops:
            self.points.clear()
        if not self.request.cache or len(ids) <= 512:
            self.points.clear()
            return 0, set()
        # Keep an early stable block and a later boundary. On a near-miss,
        # move the latter to the observed divergence for the next turn.
        limit = len(ids) - 1  # always evaluate the last token for fresh logits
        tail = limit // 512 * 512
        if self.points:
            old = self.points[max(self.points)][0]
            shared = next((i for i, (a, b) in enumerate(zip(old, ids)) if a != b), min(len(old), len(ids)))
            if 1024 <= shared < len(old):
                tail = min(limit, shared) // 512 * 512
            self.points = {n: pair for n, pair in self.points.items() if n <= min(limit, shared)}
        targets = {512, tail}
        if self.points:
            keep = max(self.points)
            buf = self.points[keep][1]
            if self.lib.ds_restore(self.ctx, buf, len(buf), keep) == keep:
                return keep, targets
            # A failed hybrid restore can invalidate both caches. Never try a
            # different snapshot against that context. ds_reset(0) clears it.
            self.points.clear()
        return 0, targets

    def _checkpoint(self, ids, n):
        if len(self.points) >= 2:
            del self.points[max(self.points)]
        size = self.lib.ds_checkpoint(self.ctx, None, 0)
        if 0 < size <= 128 * 1024 * 1024:
            try:
                buf = (C.c_ubyte * size)()
            except MemoryError:
                return
            if self.lib.ds_checkpoint(self.ctx, buf, size) == size:
                self.points[n] = (tuple(ids[:n]), buf)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if embeddings is not None:
            raise ValueError("Dory accepts text only")
        if not ids or len(ids) + max_new > self.max_context:
            raise ValueError("Dory request exceeds its context")
        s = sampling or {}
        seed = s.get("seed")
        if seed is None or seed < 0:
            seed = secrets.randbits(64)
        temp = float(s.get("temperature", 1.0))
        p, min_p, k = float(s.get("top_p", .95)), float(s.get("min_p", 0)), int(s.get("top_k", 0))
        if not (math.isfinite(temp) and temp >= 0 and 0 <= p <= 1 and 0 <= min_p <= 1 and 0 <= k <= 2**31 - 1):
            raise ValueError("Invalid Dory sampling parameters")
        # The pinned frontend generates on the request thread. Fail closed if
        # that contract ever changes instead of running with another turn's budget.
        loops = self.request.loops
        with self.lock:
            drafting = self.q4_lanes or self.lookup_draft or (self.self_draft and loops > 1)
            self.draft_stats = {}
            # Same-request reasoning continuation can append to the live state.
            # Other requests require a matching recurrent checkpoint and KV.
            prefix = self.request.prefix
            if (self.owner is self.request.identity and loops == self.active_loops
                    and 0 < len(prefix) < len(ids) and prefix == ids[:len(prefix)]):
                append = len(prefix)
            else:
                append = 0
            self.owner = None
            started = time.monotonic()
            decoded, generated, read = None, 0, 0
            finish = "stop"
            try:
                resume, targets = (append, set()) if append else self._restore_prefix(ids, loops)
                self._checked(self.lib.ds_reset(self.ctx, seed, temp, p, min_p, k, loops, resume))
                self.active_loops = loops
                self.request.prefix = list(ids)
                last = started
                for pos in range(resume, len(ids), 512):
                    if cancel.is_set():
                        return
                    block = ids[pos:pos+512]
                    self._prefill(block, pos + len(block) == len(ids))
                    read += len(block)
                    if pos + len(block) in targets:
                        self._checkpoint(ids, pos + len(block))
                    if time.monotonic() - last >= 5:
                        yield None
                        last = time.monotonic()
                # One synchronization at the prompt boundary for accurate
                # timing. Sampling already waits for the previous GPU batch.
                status = self.lib.ds_sync(self.ctx)
                if self.native:
                    self._checked(status)
                decoded = time.monotonic()
                if drafting:
                    stream = self.draft_tokens(self, ids, max_new, cancel, self.special_ids["eos"])
                    try:
                        for token in stream:
                            generated += 1
                            self.request.prefix.append(token)
                            yield token
                            if generated == max_new and token != self.special_ids["eos"]:
                                finish = "length"
                    finally:
                        stream.close()
                    return
                for i in range(max_new):
                    if cancel.is_set():
                        return
                    token = self._checked(self.lib.ds_sample(self.ctx))
                    generated += 1
                    done = token == self.special_ids["eos"] or i + 1 == max_new
                    if not done and not cancel.is_set():
                        # Start the next GPU pass while Strata handles this token.
                        self._eval([token])
                        self.request.prefix.append(token)
                    # This branch did not speculate, including Auto requests
                    # at one loop on a worker with draft capacity. Its evaluated
                    # prefix is already exact and can serve a continuation.
                    self.owner = self.request.identity
                    yield token
                    if done:
                        if token != self.special_ids["eos"]:
                            finish = "length"
                        return
                    self.owner = None
            except Exception:
                finish = "error"
                raise
            finally:
                if (drafting and self.native and not self.parallel_draft and generated
                        and decoded is not None and finish != "error" and not cancel.is_set()
                        and hasattr(self.lib, "ds_settle")):
                    # A consumer may close at any yield, before the speculative
                    # batch is committed. Keep exactly the delivered prefix
                    # except its last token; the next segment evaluates that
                    # boundary token and any appended instructions for logits.
                    consumed = len(self.request.prefix) - 1
                    try:
                        settled = self._checked(self.lib.ds_settle(self.ctx, consumed))
                        if settled != consumed:
                            raise RuntimeError("Dory continuation prefix did not settle")
                    except (RuntimeError, ValueError):
                        # Reuse is optional. A failed settle must never make
                        # older snapshots eligible against possibly changed KV.
                        self.points.clear()
                        self.owner = None
                    else:
                        self.request.prefix = self.request.prefix[:consumed]
                        self.owner = self.request.identity
                if cancel.is_set() or finish == "error" or decoded is None:
                    self.points.clear()
                    self.owner = None
                if decoded is not None and finish != "error":
                    # Strata consumes one new "last" object per segment, even
                    # when it closes the generator at a stop marker.
                    self.last = dict(prompt_ms=(decoded - started) * 1000,
                                     decode_ms=(time.monotonic() - decoded) * 1000,
                                     generated=generated, reused=resume, prompt_read=read,
                                     finish="cancel" if cancel.is_set() else finish, **self.draft_stats)
                    if self.lane_diagnostics and self.draft_stats.get('lane_diagnostics'):
                        # Explicit developer opt-in: one bounded, text-free
                        # receipt per segment, never part of a model prompt.
                        try:
                            print(json.dumps(dict(kind='dory_lane_diagnostics',
                                worker_pid=os.getpid(), loops=loops,
                                effective_lookahead=self.lookahead,
                                **self.draft_stats['lane_diagnostics'])), file=sys.stderr, flush=True)
                        except (OSError, ValueError):
                            pass


def _draft_configuration(args):
    """Keep fixed drafting compatible; reserve the ceiling only for adaptive mode."""
    count = args.draft_tokens
    adaptive = getattr(args, "adaptive_draft", False)
    maximum = getattr(args, "draft_window_max", 8)
    if type(count) is not int or not 1 <= count <= 4:
        raise ValueError("Dory draft count must be between 1 and 4")
    if type(adaptive) is not bool:
        raise ValueError("Dory adaptive drafting must be enabled or disabled")
    if type(maximum) is not int or maximum not in (4, 8, 16):
        raise ValueError("Dory adaptive draft maximum must be 4, 8 or 16")
    if adaptive and not args.self_draft:
        raise ValueError("Adaptive drafting requires self-draft")
    drafting = args.self_draft and args.loops > 1
    adaptive = adaptive and drafting
    count = count if drafting else 0
    return drafting, count, adaptive, maximum if adaptive else 0


def _parallel_configuration(args, drafting):
    parallel = getattr(args, "parallel_draft", False)
    width = getattr(args, "parallel_window", 64)
    if type(parallel) is not bool:
        raise ValueError("Dory parallel drafting must be enabled or disabled")
    if type(width) is not int or width not in (16, 32, 64):
        raise ValueError("Dory parallel window must be 16, 32 or 64")
    if parallel and not args.self_draft:
        raise ValueError("Parallel drafting requires self-draft")
    if parallel and getattr(args, "adaptive_draft", False):
        raise ValueError("Choose either adaptive or parallel drafting")
    return parallel and drafting, width if parallel and drafting else 0


def _lookup_configuration(args):
    lookup = getattr(args, "lookup_draft", False)
    if type(lookup) is not bool:
        raise ValueError("Dory lookup drafting must be enabled or disabled")
    if lookup and (args.self_draft or getattr(args, "adaptive_draft", False)
                   or getattr(args, "parallel_draft", False)):
        raise ValueError("Choose Lookup Drafting or LoopDraft, not both")
    return lookup


def _q4_configuration(args):
    enabled = getattr(args, "q4_lanes", False)
    lanes = getattr(args, "lanes", 2)
    lookahead = getattr(args, "lookahead", 4)
    if type(enabled) is not bool:
        raise ValueError("Shared Q4 lanes must be enabled or disabled")
    if type(lanes) is not int or lanes not in (2, 3, 4):
        raise ValueError("Shared Q4 lanes must be 2, 3 or 4")
    if type(lookahead) is not int or not 1 <= lookahead <= 128:
        raise ValueError("Q4 lookahead must be between 1 and 128")
    if enabled and any(getattr(args, field, False) for field in
                       ("self_draft", "adaptive_draft", "parallel_draft", "plain_q4")):
        raise ValueError("Choose Shared Q4 lanes or an existing drafting mode")
    return enabled, lanes if enabled else 0, lookahead if enabled else 0


def _plain_q4_configuration(args):
    enabled = getattr(args, 'plain_q4', False)
    if type(enabled) is not bool:
        raise ValueError('Plain Q4 must be enabled or disabled')
    if enabled and any(getattr(args, name, False) for name in
                       ('q4_lanes', 'self_draft', 'adaptive_draft', 'parallel_draft')):
        raise ValueError('Q4 weights allow Lookup Drafting; choose Shared Q4 separately')
    return enabled


class NativeEngine(DoryEngine):
    """Dory CUDA consumes the same local GGUF, prompts and Strata sampling settings."""
    native = True

    def __init__(self, args):
        if args.cpu or args.last_loop_kv or args.kv_type != "q8_0":
            raise ValueError("Native Dory requires CUDA and separate Q8_0 attention history per loop")
        if __package__:
            from .native_model import NativeModel
            from .self_draft import draft_tokens, parallel_draft_tokens
            from .lookup_draft import lookup_tokens
            from .q4_lanes import lane_tokens
        else:
            from native_model import NativeModel
            from self_draft import draft_tokens, parallel_draft_tokens
            from lookup_draft import lookup_tokens
            from q4_lanes import lane_tokens
        self.q4_lanes, self.lane_count, self.lookahead = _q4_configuration(args)
        self.plain_q4 = _plain_q4_configuration(args)
        self.lane_diagnostics = self.q4_lanes and os.environ.get('PANDORA_DORY_LANE_METRICS') == '1'
        self.requested_lookahead = self.lookahead
        self.lookup_draft = _lookup_configuration(args)
        self.self_draft, self.draft_count, self.adaptive_draft, self.draft_window_max = _draft_configuration(args)
        self.parallel_draft, self.parallel_window = _parallel_configuration(args, self.self_draft)
        if self.lookup_draft:
            self.draft_count = args.draft_tokens
        self.draft_capacity = self.draft_window_max if self.adaptive_draft else self.draft_count
        self.lib = _load(args.bin, native=True)
        if self.plain_q4 and not hasattr(self.lib, 'ds_create_q4'):
            raise RuntimeError('Plain Q4 needs a rebuilt Dory CUDA engine. '
                               'Run scripts/build_dory_native.py and restart Pandora.')
        if self.plain_q4 and self.lookup_draft and not hasattr(self.lib, 'ds_create_q4_lookup'):
            raise RuntimeError('Q4 Lookup Drafting needs a rebuilt Dory CUDA engine. '
                               'Run scripts/build_dory_native.py and restart Pandora.')
        if self.q4_lanes and self.lookahead > 16 and not hasattr(self.lib, "ds_q4_lookahead"):
            raise RuntimeError("Wide Q4 lookahead needs a rebuilt Dory CUDA engine. "
                               "Run scripts/build_dory_native.py and restart Pandora.")
        if self.q4_lanes and not all(hasattr(self.lib, name) for name in
                ("ds_create_q4_lanes", "ds_lanes_evaluate", "ds_lanes_draw", "ds_lanes_commit", "ds_settle")):
            raise RuntimeError("Shared Q4 lanes needs a rebuilt Dory CUDA engine. "
                               "Run scripts/build_dory_native.py and restart Pandora.")
        if self.lookup_draft and not all(hasattr(self.lib, name) for name in
                ("ds_create_lookup", "ds_lookup_verify", "ds_settle")):
            raise RuntimeError("Lookup Drafting needs a rebuilt Dory CUDA engine. "
                               "Run scripts/build_dory_native.py and restart Pandora.")
        if self.adaptive_draft and (not hasattr(self.lib, "ds_max_draft_tokens")
                or self.lib.ds_max_draft_tokens() < self.draft_capacity):
            raise RuntimeError("Adaptive Draft Window needs a rebuilt Dory CUDA engine. "
                               "Run scripts/build_dory_native.py and restart Pandora.")
        if self.parallel_draft and (not all(hasattr(self.lib, name) for name in
                ("ds_parallel_window", "ds_enable_parallel", "ds_parallel_propose", "ds_parallel_verify"))
                or self.lib.ds_parallel_window() < self.parallel_window):
            raise RuntimeError("Parallel Drafting needs a rebuilt Dory CUDA engine. "
                               "Run scripts/build_dory_native.py and restart Pandora.")
        self.max_context, self.active_loops = args.ctx_size, args.loops
        self.request, self.lock = threading.local(), threading.Lock()
        self.owner, self.points, self.last = None, {}, {}
        self.draft_tokens = (lane_tokens if self.q4_lanes else lookup_tokens if self.lookup_draft else
                             parallel_draft_tokens if self.parallel_draft else draft_tokens)
        self.prompt_cache = args.prompt_cache
        self.model_path = str(args.model.resolve(strict=True))
        self.vocab = NativeModel(args.model)
        self.source_format = getattr(self.vocab, 'source_format', 'q8_0')
        if self.source_format == 'q4_k_m':
            if not (self.q4_lanes or self.plain_q4):
                raise ValueError('The direct Q4 model requires Q4 weights or Shared Q4 lanes.')
            if not hasattr(self.lib, 'ds_set_source_format'):
                raise RuntimeError('Direct Q4 requires a rebuilt Dory CUDA engine.')
        self.weight_format = ('q4_k_m' if self.source_format == 'q4_k_m' else
                              'q4_0-derived' if self.q4_lanes or self.plain_q4 else 'q8_0')
        self.tokens, self.special_ids = self.vocab.tokens, self.vocab.special_ids
        self.control_tokens = self.vocab.control_tokens
        self.encode, self.decode, self.token_bytes = self.vocab.encode, self.vocab.decode, self.vocab.token_bytes
        if self.q4_lanes:
            self.ctx = self.lib.ds_create_q4_lanes(args.loops, args.ctx_size, self.lane_count, self.lookahead)
        elif self.plain_q4 and self.lookup_draft:
            self.ctx = self.lib.ds_create_q4_lookup(args.loops, args.ctx_size, self.draft_capacity)
        elif self.plain_q4:
            self.ctx = self.lib.ds_create_q4(args.loops, args.ctx_size)
        else:
            create = self.lib.ds_create_lookup if self.lookup_draft else self.lib.ds_create_multi
            self.ctx = create(args.loops, args.ctx_size, self.draft_capacity)
        if not self.ctx:
            self._checked(-1)
        try:
            if self.source_format == 'q4_k_m':
                self._checked(self.lib.ds_set_source_format(self.ctx, 12))
            if self.parallel_draft:
                self._checked(self.lib.ds_enable_parallel(self.ctx, self.parallel_window))
            self.vocab.upload(self._upload)
            self._checked(self.lib.ds_ready(self.ctx))
            if self.q4_lanes and hasattr(self.lib, "ds_q4_lookahead"):
                fitted = self._checked(self.lib.ds_q4_lookahead(self.ctx))
                if (not 1 <= fitted <= self.requested_lookahead
                        or self.lane_count * (fitted + 1) > 512
                        or self.requested_lookahead <= 16 and fitted != self.requested_lookahead):
                    raise RuntimeError("Dory CUDA reported an invalid fitted lookahead")
                self.lookahead = fitted
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.ctx:
            self.lib.ds_close(self.ctx)
            self.ctx = None

    def _upload(self, name, width, height, kind, blob):
        self._checked(self.lib.ds_upload(self.ctx, name.encode(), width, height, kind, blob, len(blob)))

    def _prefill(self, ids, final):
        buf = (C.c_int32 * len(ids))(*ids)
        self._checked(self.lib.ds_prefill(self.ctx, buf, len(buf), final))

    def sample(self):
        return self._checked(self.lib.ds_sample(self.ctx))

    def draft(self, token):
        return self._checked(self.lib.ds_draft(self.ctx, token))

    def draft_many(self, anchor, count, eos):
        if count > 4 or not hasattr(self.lib, "ds_draft_many"):
            return None  # Older local binaries keep their established path.
        out = (C.c_int32 * count)()
        n = self._checked(self.lib.ds_draft_many(self.ctx, anchor, count, eos, out))
        if not 1 <= n <= count:
            raise RuntimeError("Invalid Dory draft batch length")
        guesses = out[:n]
        if any(token not in self.tokens for token in guesses):
            raise RuntimeError("Invalid Dory draft token")
        return guesses

    def verify(self, last, count):
        self._checked(self.lib.ds_verify(self.ctx, last, count))

    def parallel_propose(self, anchor, seeds, passes=2):
        count = len(seeds)
        buf = (C.c_int32 * count)(*seeds)
        out = (C.c_int32 * count)()
        self._checked(self.lib.ds_parallel_propose(self.ctx, anchor, buf, count, passes, out))
        return out[:]

    def parallel_verify(self, anchor, guesses):
        buf = (C.c_int32 * len(guesses))(*guesses)
        self._checked(self.lib.ds_parallel_verify(self.ctx, anchor, buf, len(buf)))

    def lookup_verify(self, anchor, guesses):
        buf = (C.c_int32 * len(guesses))(*guesses)
        self._checked(self.lib.ds_lookup_verify(self.ctx, anchor, buf, len(buf)))

    def lanes_evaluate(self, anchor, rows):
        lanes = len(rows)
        count = len(rows[0]) if rows else 0
        if not (1 <= lanes <= self.lane_count and 1 <= count <= self.lookahead
                and all(len(row) == count for row in rows)):
            raise ValueError("Invalid Q4 lane candidate dimensions")
        flat = [token for row in rows for token in row]
        if any(type(token) is not int or token not in self.tokens for token in flat):
            raise ValueError("Invalid Q4 lane candidate token")
        buf = (C.c_int32 * len(flat))(*flat)
        out = (C.c_int32 * len(flat))()
        self._checked(self.lib.ds_lanes_evaluate(self.ctx, anchor, buf, lanes, count, out))
        result = out[:]
        if any(token not in self.tokens for token in result):
            raise RuntimeError("Invalid Q4 lane refinement token")
        return [result[i * count:(i + 1) * count] for i in range(lanes)]

    def lanes_draw(self, lane, index):
        return self._checked(self.lib.ds_lanes_draw(self.ctx, lane, index))

    def lanes_commit(self, lane, kept, settling=False):
        self._checked(self.lib.ds_lanes_commit(self.ctx, lane, kept, settling))

    def draw(self, index):
        return self._checked(self.lib.ds_draw(self.ctx, index))

    def commit(self, kept):
        self._checked(self.lib.ds_commit(self.ctx, kept))

    def stats(self, proposed, accepted):
        self.draft_stats = dict(drafts_offered=proposed, drafts_accepted=accepted)

    def lane_stats(self, values):
        if self.lane_diagnostics:
            self.draft_stats['lane_diagnostics'] = values


def serve(args, key):
    # Import the pinned, already-installed frontend. Do not run its CLI, installer,
    # telemetry, UI, tool integrations, model hub, or any other servers.
    sys.path.insert(0, str(args.terminal.resolve(strict=True)))
    from serve import server
    engine = NativeEngine(args) if args.native else DoryEngine(args)
    defaults = {"temperature": 1.0, "top_p": .95, "min_p": 0.0, "top_k": 0}
    class LocalService(server.Service):
        # The desktop consumes SSE, never the CLI's per-second progress log.
        def _progress(self, last_print, every=1.0, st=None):
            return last_print

    svc = LocalService(engine, engine, engine.template(server), model_name=args.alias,
                       sampling_defaults=defaults, fit_max_tokens=True)
    svc.api_key, svc.offline, svc.strict_model = key, True, True
    svc.reasoning_close_retry = True
    svc.host_names = server.host_names_for("127.0.0.1", svc.allowed_hosts, svc.trusted_origins)
    health = {
        "status": "ok", "service": "strata", "family": "dory2",
        "backend": "strata-dory-cuda" if args.native else "strata-dory-llama",
        "self_draft": engine.self_draft,
        "lookup_draft": engine.lookup_draft,
        "q4_lanes": engine.q4_lanes,
        "plain_q4": engine.plain_q4,
        "lanes": engine.lane_count,
        "lookahead": getattr(engine, "requested_lookahead", engine.lookahead),
        "weight_format": getattr(engine, 'weight_format', 'q8_0'),
        "draft_tokens": engine.draft_count if engine.self_draft or engine.lookup_draft else 0,
        "adaptive_draft": engine.adaptive_draft,
        "draft_window_max": engine.draft_window_max,
        "parallel_draft": engine.parallel_draft,
        "parallel_window": engine.parallel_window,
        "loaded": True, "api_key": True, "model": args.alias, "images": False,
        "loops": args.loops, "adaptive": args.adaptive,
        "max_context": args.ctx_size, "device": "cpu" if args.cpu else "cuda",
        "kv_mode": "last_loop" if args.last_loop_kv else "per_loop", "prompt_cache": engine.prompt_cache,
        "kv_type": args.kv_type,
    }
    if engine.q4_lanes:
        health["effective_lookahead"] = engine.lookahead
    if engine.native and hasattr(engine.lib, "ds_prefill_mib"):
        health["prefill_weights_mib"] = engine.lib.ds_prefill_mib(engine.ctx)
    if engine.native and hasattr(engine.lib, "ds_device_draft_mib"):
        health["draft_embeddings_mib"] = engine.lib.ds_device_draft_mib(engine.ctx)

    class LocalHandler(server.make_handler(svc)):
        def do_GET(self):
            if self.path == "/health":
                if self._authorized():
                    self._json(200, dict(health, active_loops=engine.active_loops))
            elif self.path == "/v1/models":
                super().do_GET()
            else:
                self._json(404, {"error": {"message": "Route unavailable"}})

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                super().do_POST()
            else:
                self._json(404, {"error": {"message": "Route unavailable"}})

        def _openai(self, req):
            if req.get("strata_mcp") or req.get("logit_bias") or req.get("logprobs"):
                raise ValueError("Dory does not support MCP, logit bias or logprobs")
            for message in req.get("messages", []):
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, list) and any(not isinstance(part, dict) or
                        part.get("type") not in ("text", "input_text", "output_text") for part in content):
                    raise ValueError("Dory accepts text only")
            loops = req.get("dory_loops", args.loops)
            if type(loops) is not int or not 1 <= loops <= args.loops or (loops != args.loops and not args.adaptive):
                raise ValueError("Dory loop count outside the configured range")
            engine.request.loops = loops
            engine.request.cache = engine.prompt_cache and req.get("cache_prompt", True) is True
            engine.request.identity = object()
            engine.request.prefix = []
            try:
                return super()._openai(req)
            finally:
                if engine.owner is engine.request.identity:
                    engine.owner = None
                del engine.request.loops, engine.request.identity, engine.request.prefix, engine.request.cache

    with server.Server(("127.0.0.1", args.port), LocalHandler) as httpd:
        httpd.svc = svc
        httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "terminal", "bin"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ctx-size", type=int, required=True)
    parser.add_argument("--kv-type", choices=("f16", "q8_0"), default="f16")
    parser.add_argument("--loops", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--prompt-cache", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--threads-batch", type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--last-loop-kv", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--self-draft", action="store_true")
    parser.add_argument("--lookup-draft", action="store_true",
                        help="Experimental: verify prompt/history token matches without a draft model")
    parser.add_argument("--q4-lanes", action="store_true",
                        help="Experimental: shared-weight Q4 parallel lookahead derived from cached Q8")
    parser.add_argument("--plain-q4", action="store_true",
                        help="Experimental: derived Q4 weights, optionally with Lookup Drafting")
    parser.add_argument("--lanes", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--lookahead", type=int, choices=range(1, 129), default=4)
    parser.add_argument("--draft-tokens", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--adaptive-draft", action="store_true",
                        help="Experimental: adapt draft length from accepted prefixes")
    parser.add_argument("--draft-window-max", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--parallel-draft", action="store_true",
                        help="Experimental: refine tentative token blocks in parallel")
    parser.add_argument("--parallel-window", type=int, choices=(16, 32, 64), default=64)
    args = parser.parse_args()
    if args.plain_q4 and (not args.native or args.q4_lanes or args.self_draft
                          or args.adaptive_draft or args.parallel_draft):
        parser.error('Q4 weights require native Dory CUDA; optional Lookup Drafting is supported')
    if args.q4_lanes and (not args.native or args.self_draft
                         or args.adaptive_draft or args.parallel_draft):
        parser.error("Shared Q4 lanes requires native Dory CUDA; optional Lookup Drafting is supported")
    if args.self_draft and not args.native:
        parser.error("Self-draft requires native Dory CUDA")
    if args.lookup_draft and (not args.native or args.self_draft or args.adaptive_draft or args.parallel_draft):
        parser.error("Lookup Drafting requires native Dory CUDA without LoopDraft, adaptive or parallel drafting")
    if args.adaptive_draft and not (args.native and args.self_draft):
        parser.error("Adaptive Draft Window requires native Dory CUDA and --self-draft")
    if args.parallel_draft and not (args.native and args.self_draft):
        parser.error("Parallel Drafting requires native Dory CUDA and --self-draft")
    if args.parallel_draft and args.adaptive_draft:
        parser.error("Choose either adaptive or parallel drafting")
    if args.threads_batch is None:
        args.threads_batch = args.threads
    if not (1 <= args.threads <= 1024 and 1 <= args.threads_batch <= 1024):
        parser.error("CPU thread counts must be between 1 and 1024")
    key = os.environ.pop("STRATA_API_KEY", "").strip()
    if not key:
        parser.error("A local STRATA_API_KEY is required")
    os.environ.pop("STRATA_DEBUG", None)
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    serve(args, key)


if __name__ == "__main__":
    main()

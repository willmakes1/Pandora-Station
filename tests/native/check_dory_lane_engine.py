"""Opt-in full-model CUDA parity check; never touches Pandora's live profile.

Run with --model <cached GGUF> --bin <runtime DLL directory>. Select the GPU
using CUDA_VISIBLE_DEVICES before launching. No downloads or speed benchmark.
"""
import argparse
import json
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.dory_strata import q4_lanes, server


def check(args):
    options = SimpleNamespace(cpu=False, last_loop_kv=False, kv_type='q8_0',
        loops=args.loops, ctx_size=args.context, self_draft=False, draft_tokens=3,
        prompt_cache=True, q4_lanes=True, lanes=4, lookahead=24,
        model=args.model, bin=args.bin)
    engine = server.NativeEngine(options)
    engine.lane_diagnostics = True
    try:
        prompt = engine.encode('Continue this list of everyday shapes: circle, square, triangle,')
        width = min(16, engine.lookahead)
        def reset(ids, temp, top_k, loops):
            engine._checked(engine.lib.ds_reset(engine.ctx, 1767, temp, .95, 0., top_k, loops, 0))
            engine._prefill(ids, True)
        def direct(count):
            result = []
            for i in range(count):
                result.append(engine.sample())
                if i + 1 < count:
                    engine._eval(result[-1:])
            return result
        cases = 0
        for loops in sorted({1, args.loops}, reverse=True):
            for temp, top_k in ((0., 0), (.8, 0), (.8, 40)):
                # Repeated shapes force graph replay with different live prefix
                # positions and different, equally sized causal-prefix maps.
                for revision in range(4):
                    ids = prompt + engine.encode(' another shape,' * revision)
                    reset(ids, temp, top_k, loops)
                    baseline = direct(width + 3)
                    reset(ids, temp, top_k, loops)
                    anchor = engine.sample()
                    rows = [baseline[1:width+1].copy() for _ in range(4)]
                    # Long shared prefix must compact, then switch survivors.
                    for lane in range(3):
                        at = width // 2 + lane
                        rows[(lane + revision) % 4][at] = (rows[(lane + revision) % 4][at] + 1) % len(engine.tokens)
                    engine.lanes_evaluate(anchor, rows)
                    survivors = list(range(4))
                    for i in range(width):
                        token = engine.lanes_draw(survivors[0], i)
                        assert token == baseline[i+1], ('draw', loops, temp, top_k, revision, i)
                        survivors = [lane for lane in survivors if rows[lane][i] == token]
                    engine.lanes_commit(survivors[0], width+1, False)
                    assert engine.sample() == baseline[width+1], ('commit', loops, temp, revision)
                    # Roll back partway through an already prefetched sample block.
                    reset(ids, temp, top_k, loops)
                    engine.sample()
                    engine.lanes_evaluate(anchor, rows)
                    for i in range(3):
                        assert engine.lanes_draw(0, i) == baseline[i+1]
                    engine.lanes_commit(0, 2, True)
                    engine._eval([baseline[2]])
                    assert engine.sample() == baseline[3], ('cancel', loops, temp, revision)
                    cases += 1
        # Natural proposal policy plus exact request-local cache reuse.
        ids = engine.encode('Local cache verification. ' * 150 + 'Continue: one, two, three,')
        def cached():
            engine.request.identity = object()
            engine.request.prefix = []
            engine.request.cache = True
            engine.request.loops = args.loops
            return [t for t in engine.generate(ids, 16, dict(seed=17, temperature=0.), Event()) if t is not None]
        first = cached()
        assert cached() == first and engine.last['reused'] >= 512
        assert engine.last['lane_diagnostics']['direct_steps'] >= 0
        print(json.dumps(dict(passed=True, cases=cases, loops=args.loops,
            context=args.context, effective_lookahead=engine.lookahead,
            checks=['compact_prefixes', 'graph_replay', 'lane_switch', 'sampling_fallback',
                    'cancel_rng', 'committed_continuation', 'natural_policy', 'prompt_cache'])), flush=True)
    finally:
        engine.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--bin', type=Path, required=True)
    cli.add_argument('--loops', type=int, choices=(1, 4), default=1)
    cli.add_argument('--context', type=int, default=98304)
    check(cli.parse_args())

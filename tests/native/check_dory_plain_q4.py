"""Opt-in same-target check for Plain Q4 versus Shared Q4; no downloads.

Requires --model <cached GGUF> and --bin <Dory runtime>. Select the GPU with
CUDA_VISIBLE_DEVICES before launching. Uses isolated contexts, no live profile.
"""
import argparse
import json
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.dory_strata import server


def check(args):
    expected = {}
    for plain in (True, False):
        config = SimpleNamespace(cpu=False, last_loop_kv=False, kv_type='q8_0',
            loops=4, ctx_size=98304, self_draft=False, draft_tokens=3,
            prompt_cache=True, plain_q4=plain, q4_lanes=not plain, lanes=4,
            lookahead=8, model=args.model, bin=args.bin)
        engine = server.NativeEngine(config)
        try:
            assert engine.plain_q4 == plain and engine.q4_lanes != plain
            if plain:
                assert engine.lib.ds_q4_lookahead(engine.ctx) == 0
                assert engine.lane_count == engine.lookahead == engine.draft_count == 0
            for loops in (1, 4):
                for temp, top_k in ((0., 0), (.8, 0), (.8, 40)):
                    ids = engine.encode('List everyday shapes: circle, square, triangle,')
                    engine.request.identity = object()
                    engine.request.prefix = []
                    engine.request.cache = True
                    engine.request.loops = loops
                    got = [t for t in engine.generate(ids, 24,
                        dict(seed=147, temperature=temp, top_p=.95, top_k=top_k), Event()) if t is not None]
                    key = loops, temp, top_k
                    if plain:
                        expected[key] = got
                        assert 'drafts_offered' not in engine.last
                    else:
                        assert got == expected[key], ('Q4 target mismatch', key)
            # Plain mode retains the regular exact-prefix prompt cache.
            ids = engine.encode('Local cache verification. ' * 150 + 'Continue: one, two, three,')
            def cached():
                engine.request.identity = object()
                engine.request.prefix = []
                engine.request.cache = True
                engine.request.loops = 1
                return [t for t in engine.generate(ids, 8, dict(seed=17, temperature=0.), Event()) if t is not None]
            first = cached()
            assert cached() == first and engine.last['reused'] >= 512
        finally:
            engine.close()
    print(json.dumps(dict(passed=True, target_parity_cases=len(expected), loops=[1,4],
        context=98304, checks=['same_Q4_target', 'no_plain_speculation', 'sampling_filters', 'prompt_cache'])), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--bin', type=Path, required=True)
    check(cli.parse_args())

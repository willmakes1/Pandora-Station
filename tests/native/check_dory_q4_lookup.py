"""Opt-in actual-GPU parity check for Q4 Lookup and Shared Q4 + Lookup.

Requires --model <cached GGUF> --bin <rebuilt Dory runtime directory>.
Select a GPU with CUDA_VISIBLE_DEVICES before launch. No downloads, profile
changes, or speed benchmark. Only one model context is alive at a time.
Natural requests exercise the real proposal policy; additional forced proposal
rows exercise real native verification, sampling and rollback deterministically.
"""
import argparse
from contextlib import ExitStack, contextmanager
import json
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.dory_strata import lookup_draft, q4_lanes, server


LOOPS = (1, 4)
SAMPLING = {
    'greedy': dict(seed=147, temperature=0., top_p=.95, top_k=0),
    'top_p': dict(seed=147, temperature=.8, top_p=.95, top_k=0),
    'top_k_fallback': dict(seed=147, temperature=.8, top_p=.95, top_k=40),
}
CLOSE_CASES = (('greedy', 'accept', 2), ('top_k_fallback', 'mismatch', 3))
PROMPT = ('Continue this repeating sequence for forty items: '
          'circle, square, triangle, circle, square, triangle, circle, square,')
CACHE_PROMPT = ('Continue this repeating sequence: ' +
                'circle, square, triangle, ' * 100 + 'circle, square,')
SUFFIX = ' Continue the sequence:'


def config(args, mode):
    return SimpleNamespace(cpu=False, last_loop_kv=False, kv_type='q8_0',
        loops=4, ctx_size=98304, self_draft=False, adaptive_draft=False,
        parallel_draft=False, draft_tokens=4, prompt_cache=True,
        plain_q4=mode != 'shared-q4-lookup', q4_lanes=mode == 'shared-q4-lookup',
        lookup_draft=mode != 'plain-q4', lanes=4, lookahead=4,
        model=args.model, bin=args.bin)


def fresh_request(engine, loops, cache=False):
    engine.request.identity = object()
    engine.request.prefix = []
    engine.request.cache = cache
    engine.request.loops = loops


def collect(engine, ids, count, sampling):
    stream = engine.generate(ids, count, sampling, Event())
    try:
        return [token for token in stream if token is not None]
    finally:
        stream.close()


def generate(engine, ids, count, sampling, loops, cache=False):
    fresh_request(engine, loops, cache)
    return collect(engine, ids, count, sampling)


def same(got, expected, case):
    if got != expected:
        first = next((i for i, pair in enumerate(zip(got, expected)) if pair[0] != pair[1]),
                     min(len(got), len(expected)))
        raise AssertionError(('Q4 target parity', case, 'first mismatch', first,
                              'lengths', len(got), len(expected)))


@contextmanager
def forced_proposals(engine, prompt, expected, behavior='mixed'):
    """Change only proposals, never native logits, draws, commits or outputs.

    Correct rows come from a separate, already closed Plain Q4 reference.
    Wrong rows contain a deliberate valid-token substitution. The combined
    policy subclasses LaneProposals and queries TokenLookup, so both proposal
    sources are forced consistently. Disable timing-based cooldown only here.
    """
    def wrong(token):
        result = (token + 1) % len(engine.tokens)
        while result == engine.special_ids['eos']:
            result = (result + 1) % len(engine.tokens)
        return result

    def guesses(history, count):
        position = len(history) - len(prompt)
        assert 1 <= position <= len(expected), ('proposal position', position)
        assert history == prompt + expected[:position], ('unverified proposal entered history', position)
        row = expected[position:position + count].copy()
        mismatch = behavior == 'mismatch' or (behavior == 'mixed' and position > 1)
        if row and mismatch:
            at = min(1, len(row) - 1)
            row[at] = wrong(row[at])
        return row, mismatch

    def lookup_rows(index, count):
        return guesses(index.tokens, count)[0]

    def lane_rows(proposals, count):
        row, mismatch = guesses(proposals.history, min(count, proposals.depth))
        if not row:
            return []
        if mismatch:
            return [row]
        # The second lane survives after the first disagrees. The native
        # verifier still has to compute and select the authoritative path.
        rejected = row.copy()
        rejected[0] = wrong(rejected[0])
        return [rejected, row][:proposals.lanes]

    with ExitStack() as stack:
        stack.enter_context(patch.object(lookup_draft.TokenLookup, 'propose', lookup_rows))
        stack.enter_context(patch.object(q4_lanes.LaneProposals, 'candidates', lane_rows))
        stack.enter_context(patch.object(q4_lanes.LaneBudget, 'ready', lambda self: True))
        stack.enter_context(patch.object(q4_lanes.LaneBudget, 'observe_batch', lambda *args: None))
        yield


@contextmanager
def native_batches(engine):
    """Observe calls while forwarding every operation to the actual GPU API."""
    trace = dict(batches=0, partial_commits=0, width=0)
    if engine.q4_lanes:
        original_verify, original_commit = engine.lanes_evaluate, engine.lanes_commit

        def verify(anchor, rows):
            trace['batches'] += 1
            trace['width'] = len(rows[0])
            return original_verify(anchor, rows)

        def commit(lane, kept, settling=False):
            if not settling and kept < trace['width'] + 1:
                trace['partial_commits'] += 1
            return original_commit(lane, kept, settling)

        verify_name, commit_name = 'lanes_evaluate', 'lanes_commit'
    else:
        original_verify, original_commit = engine.lookup_verify, engine.commit

        def verify(anchor, rows):
            trace['batches'] += 1
            trace['width'] = len(rows)
            return original_verify(anchor, rows)

        def commit(kept):
            if kept < trace['width'] + 1:
                trace['partial_commits'] += 1
            return original_commit(kept)

        verify_name, commit_name = 'lookup_verify', 'commit'
    with patch.object(engine, verify_name, verify), patch.object(engine, commit_name, commit):
        yield trace


def record_reference(args):
    references, continuations, cache_results = {}, {}, {}
    engine = server.NativeEngine(config(args, 'plain-q4'))
    try:
        assert engine.plain_q4 and not engine.lookup_draft and not engine.q4_lanes
        prompt, suffix, cache_ids = map(engine.encode, (PROMPT, SUFFIX, CACHE_PROMPT))
        assert 512 < len(cache_ids) < 4096, ('cache prompt length', len(cache_ids))
        for loops in LOOPS:
            for name, sampling in SAMPLING.items():
                expected = generate(engine, prompt, args.tokens, sampling, loops)
                assert len(expected) >= 12, ('reference ended before rollback coverage', loops, name)
                assert 'drafts_offered' not in engine.last
                references[loops, name] = expected
            for name, behavior, stop in CLOSE_CASES:
                ids = prompt + references[loops, name][:stop] + suffix
                continuations[loops, name, stop] = generate(engine, ids, args.tokens, SAMPLING[name], loops)
            first = generate(engine, cache_ids, args.tokens, SAMPLING['greedy'], loops, cache=True)
            replay = generate(engine, cache_ids, args.tokens, SAMPLING['greedy'], loops, cache=True)
            same(replay, first, ('plain-q4', 'cache', loops))
            assert engine.last['reused'] >= 512, ('plain-q4 cache not reused', loops, engine.last)
            cache_results[loops] = first
    finally:
        engine.close()
    # The reference context is destroyed before any candidate is constructed.
    return prompt, suffix, cache_ids, references, continuations, cache_results


def check_candidate(args, mode, reference):
    prompt, suffix, cache_ids, references, continuations, cache_results = reference
    engine = server.NativeEngine(config(args, mode))
    totals = dict(mode=mode, natural_cases=0, forced_cases=0, close_cases=0,
                  cache_cases=0, native_batches=0, mismatch_commits=0)
    try:
        assert engine.lookup_draft and not engine.self_draft and not engine.parallel_draft
        assert engine.q4_lanes == (mode == 'shared-q4-lookup')
        assert engine.plain_q4 == (mode == 'q4-lookup')
        assert engine.encode(PROMPT) == prompt
        for loops in LOOPS:
            for name, sampling in SAMPLING.items():
                expected = references[loops, name]
                got = generate(engine, prompt, args.tokens, sampling, loops)
                same(got, expected, (mode, 'natural', loops, name))
                totals['natural_cases'] += 1
                with forced_proposals(engine, prompt, expected), native_batches(engine) as trace:
                    got = generate(engine, prompt, args.tokens, sampling, loops)
                same(got, expected, (mode, 'forced', loops, name))
                assert trace['batches'] > 0 and trace['partial_commits'] > 0, (mode, loops, name, trace)
                assert engine.last['drafts_offered'] > 0 and engine.last['drafts_accepted'] > 0
                totals['forced_cases'] += 1
                totals['native_batches'] += trace['batches']
                totals['mismatch_commits'] += trace['partial_commits']

            for name, behavior, stop in CLOSE_CASES:
                expected, sampling = references[loops, name], SAMPLING[name]
                fresh_request(engine, loops)
                with forced_proposals(engine, prompt, expected, behavior), native_batches(engine) as trace:
                    stream = engine.generate(prompt, args.tokens, sampling, Event())
                    emitted = []
                    try:
                        while len(emitted) < stop:
                            token = next(stream)
                            if token is not None:
                                emitted.append(token)
                    finally:
                        stream.close()
                same(emitted, expected[:stop], (mode, 'early close', loops, name))
                assert trace['batches'] > 0 and engine.last['drafts_accepted'] > 0
                if behavior == 'mismatch':
                    assert trace['partial_commits'] > 0, ('correction did not roll back', mode, loops)
                consumed = prompt + emitted[:-1]
                assert engine.request.prefix == consumed and engine.owner is engine.request.identity
                # Keep the identity and prefix established by the closed stream.
                got = collect(engine, prompt + emitted + suffix, args.tokens, sampling)
                same(got, continuations[loops, name, stop], (mode, 'continuation', loops, name))
                assert engine.last['reused'] == len(consumed), ('live prefix not reused', mode, loops)
                assert engine.last['prompt_read'] == len(suffix) + 1
                totals['close_cases'] += 1

            first = generate(engine, cache_ids, args.tokens, SAMPLING['greedy'], loops, cache=True)
            replay = generate(engine, cache_ids, args.tokens, SAMPLING['greedy'], loops, cache=True)
            same(first, cache_results[loops], (mode, 'cache cold', loops))
            same(replay, first, (mode, 'cache replay', loops))
            assert engine.last['reused'] >= 512, ('prompt cache not reused', mode, loops, engine.last)
            totals['cache_cases'] += 1
    finally:
        engine.close()
    return totals


def check(args):
    reference = record_reference(args)
    modes = ('q4-lookup', 'shared-q4-lookup') if args.mode == 'both' else (args.mode,)
    results = [check_candidate(args, mode, reference) for mode in modes]
    print(json.dumps(dict(passed=True, loops=list(LOOPS), context=98304,
        tokens_per_case=args.tokens, max_live_contexts=1, results=results,
        checks=['plain_q4_target_parity', 'greedy', 'top_p', 'top_k_fallback',
                'forced_acceptance', 'mismatch_rollback', 'early_generator_close',
                'committed_continuation', 'prompt_cache_replay'])), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--bin', type=Path, required=True)
    cli.add_argument('--tokens', type=int, choices=range(24, 49), default=24)
    cli.add_argument('--mode', choices=('both', 'q4-lookup', 'shared-q4-lookup'), default='both')
    check(cli.parse_args())

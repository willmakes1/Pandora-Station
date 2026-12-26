"""Request-local proposals for the experimental shared-weight Q4 lane engine.

Candidate text is never evidence or output: only the authoritative target draws
are emitted. Refinement reuses logits already computed during verification.
"""
from collections import OrderedDict, deque
from time import perf_counter


class LaneProposals:
    lengths = (8, 4)

    def __init__(self, ids, lanes, depth):
        if type(lanes) is not int or lanes not in (2, 3, 4):
            raise ValueError("Q4 lanes must be 2, 3 or 4")
        if type(depth) is not int or not 1 <= depth <= 128:
            raise ValueError("Q4 lookahead must be between 1 and 128")
        self.lanes, self.depth = lanes, depth
        self.history = []
        self.index = {n: {} for n in self.lengths}
        self.pool = OrderedDict()
        # Only local, observed prefix survival influences proposal order. It
        # never authorizes a token or carries information into another request.
        self.survival = OrderedDict()
        for token in ids:
            self.append(token)

    def append(self, token):
        self.history.append(token)
        end = len(self.history) - 1
        for n in self.lengths:
            if end >= n:
                key = tuple(self.history[end - n:end])
                positions = self.index[n].get(key)
                if positions is None:
                    self.index[n][key] = end
                elif isinstance(positions, int):
                    self.index[n][key] = [positions, end]
                else:
                    positions.append(end)
                    if len(positions) > self.lanes:
                        del positions[0]

    def candidates(self, count):
        """Keep real continuations at their actual lengths; never invent padding."""
        count = min(count, self.depth)
        if count < 1:
            return []
        ranked, width = [], 0
        context = tuple(self.history[-max(self.lengths):])
        for n in self.lengths:
            if len(self.history) < n:
                continue
            key = tuple(self.history[-n:])
            positions = self.index[n].get(key, ())
            if isinstance(positions, int):
                positions = (positions,)
            group = []
            for start in reversed(positions):
                group.append(self.history[start:start + count])
            for row in reversed(self.pool.get(key, ())):
                group.append(list(row[:count]))
            if group and not width:
                # A short weaker lane must not truncate a stronger long match.
                width = max(map(len, group))
            ranked.extend((row, n) for row in group)
        # With no feedback this preserves the established strong-suffix/recency
        # order. A repeatedly rejected proposal can move behind a useful one.
        def rank(item):
            row, strength = item
            successes, trials = self.survival.get((context, tuple(row[:8])), (2., 4.))
            return successes / trials, strength
        ranked.sort(key=rank, reverse=True)
        result, seen = [], set()
        for row, _ in ranked:
            if not width or len(row) < width:
                continue
            key = tuple(row[:width])
            if key not in seen:
                seen.add(key)
                result.append(list(key))
                if len(result) == self.lanes:
                    break
        return result

    def observe(self, context, candidates, actual):
        """Score only until a candidate's first disagreement with target draws."""
        if not actual:
            return
        seen = set()
        for row in candidates:
            key = (context, tuple(row[:8]))
            if key in seen:
                continue
            seen.add(key)
            matched = tested = 0
            for proposal, token in zip(row, actual):
                tested += 1
                if proposal != token:
                    break
                matched += 1
            if not tested:
                continue
            successes, trials = self.survival.get(key, (2., 4.))
            # Bounded effective history lets a recent context change recover
            # without retaining a large table of past verification records.
            self.survival[key] = (.75 * successes + matched, .75 * trials + tested)
            self.survival.move_to_end(key)
        while len(self.survival) > 512:
            self.survival.popitem(last=False)

    def refine(self, candidates, predictions):
        """Cache predictions under the candidate prefixes that produced them."""
        prefix = self.history[-max(self.lengths):]
        for inputs, outputs in zip(candidates, predictions):
            # Find each valid continuation end once instead of rescanning a
            # long agreeing suffix from every position.
            ends = [0] * len(outputs)
            for index in range(len(outputs) - 1, -1, -1):
                ends[index] = (ends[index + 1] if index + 1 < len(outputs)
                               and outputs[index] == inputs[index] else index + 1)
            context = deque(prefix, maxlen=max(self.lengths))
            for index in range(len(outputs)):
                # The next logit row consumed inputs[index], not outputs[index].
                # Extend only while those prefixes agree; never stitch a false path.
                value = tuple(outputs[index:ends[index]])
                suffix = tuple(context)
                for n in self.lengths:
                    if len(context) < n:
                        continue
                    key = suffix[-n:]
                    entries = self.pool.setdefault(key, deque(maxlen=self.lanes))
                    if value not in entries:
                        entries.append(value)
                    self.pool.move_to_end(key)
                context.append(inputs[index])
        while len(self.pool) > 2048:
            self.pool.popitem(last=False)


class LookupLaneProposals(LaneProposals):
    """Completed-block lookup candidates sharing the existing lane verifier.

    Never shorten a stronger long continuation to fit a short lookup, pad
    candidates, or index unverified proposals as if they had been emitted.
    """
    def __init__(self, ids, lanes, depth, lookup_count):
        if type(lookup_count) is not int or not 1 <= lookup_count <= 4:
            raise ValueError('Dory lookup batch must be between 1 and 4')
        if __package__:
            from .lookup_draft import TokenLookup
        else:
            from lookup_draft import TokenLookup
        self.lookup = None
        super().__init__(ids, lanes, depth)
        self.lookup = TokenLookup(ids, lookup_count)

    def append(self, token):
        super().append(token)
        if self.lookup is not None:
            self.lookup.append(token)

    def candidates(self, count, active_lanes=None):
        capacity = self.lanes if active_lanes is None else min(self.lanes, active_lanes)
        rows = super().candidates(count)[:capacity]
        limit = min(count, self.depth, self.lookup.count)
        if limit < 1:
            return rows
        extra = self.lookup.propose(limit)
        width = len(rows[0]) if rows else len(extra)
        if not width or len(extra) < width:
            return rows
        extra = extra[:width]
        if extra not in rows:
            rows = rows[:capacity - 1] + [extra]
        return rows


class LaneBudget:
    """Request-local cost feedback; settings are ceilings, not compulsory work."""
    def __init__(self, lanes, depth):
        self.max_lanes, self.max_depth = lanes, depth
        self.lanes, self.depth = min(2, lanes), min(4, depth)
        self.cooldown, self.losses, self.wins = 2, 0, 0
        self.direct_seconds = None

    def ready(self):
        if self.cooldown:
            self.cooldown -= 1
            return False
        return True

    def observe_direct(self, seconds):
        if seconds <= 0:
            return
        if self.direct_seconds is None:
            self.direct_seconds = seconds
        else:
            # Discard cold graph setup quickly; follow slower operation gradually.
            self.direct_seconds = .8 * min(self.direct_seconds, seconds) + .2 * seconds

    def observe_batch(self, seconds, accepted, lanes, count):
        useful = accepted + 1  # Accepted inputs, including the emitted anchor.
        profitable = (accepted > 0 and self.direct_seconds is not None
                      and seconds <= .9 * self.direct_seconds * useful)
        if not profitable:
            self.losses = min(self.losses + 1, 6)
            self.cooldown = 1 << self.losses
            self.depth = max(1, min(self.depth // 2, accepted or 1))
            self.lanes = max(1, self.lanes // 2)
            self.wins = 0
            return
        self.losses = max(0, self.losses - 1)
        self.cooldown = 0
        self.wins += 1
        if self.wins >= 2:
            if accepted == count and count >= self.depth:
                self.depth = min(self.max_depth, self.depth * 2)
            elif accepted < count and lanes == self.lanes:
                self.lanes = min(self.max_lanes, self.lanes + 1)
            self.wins = 0


class LaneDiagnostics:
    """Optional request aggregate; no token text, trace history or model input."""
    def __init__(self):
        self.values = dict(batches=0, direct_steps=0, depth_counts={}, lane_counts={},
                           accepted_prefix_counts={}, proposal_seconds=0.,
                           direct_seconds=0., batch_seconds=0.)

    def start_batch(self, lanes, depth):
        self.values['batches'] += 1
        for field, value in (('depth_counts', depth), ('lane_counts', lanes)):
            histogram = self.values[field]
            key = str(value)
            histogram[key] = histogram.get(key, 0) + 1

    def finish_batch(self, accepted, seconds):
        histogram = self.values['accepted_prefix_counts']
        key = str(accepted)
        histogram[key] = histogram.get(key, 0) + 1
        self.values['batch_seconds'] += seconds

    def result(self, offered, accepted):
        return dict(self.values, proposed_tokens=offered, accepted_tokens=accepted)


def lane_tokens(api, ids, max_new, cancel, eos):
    """Batch alternatives, sample one causal path and retain exact stream state."""
    proposals = (LookupLaneProposals(ids, api.lane_count, api.lookahead, api.draft_count)
                 if getattr(api, 'lookup_draft', False) else
                 LaneProposals(ids, api.lane_count, api.lookahead))
    budget = LaneBudget(api.lane_count, api.lookahead)
    diagnostics = LaneDiagnostics() if getattr(api, 'lane_diagnostics', False) else None
    offered = accepted = 0
    pending = None
    remaining = max_new
    direct_started = None
    active_batch = False
    measured_batch = False
    batch_seconds = 0.
    chosen = kept = 0
    try:
        while remaining > 0 and not cancel.is_set():
            anchor = api.sample() if pending is None else pending
            if direct_started is not None:
                # _eval queues GPU work; the following sample waits for it. No
                # consumer yield occurs within this measured interval.
                seconds = perf_counter() - direct_started
                budget.observe_direct(seconds)
                if diagnostics:
                    diagnostics.values['direct_seconds'] += seconds
                direct_started = None
            pending = None
            if cancel.is_set():
                return
            proposals.append(anchor)
            remaining -= 1
            yield anchor
            if anchor == eos or not remaining or cancel.is_set():
                return

            if not budget.ready():
                direct_started = perf_counter()
                api._eval([anchor])
                if diagnostics:
                    diagnostics.values['direct_steps'] += 1
                continue

            started = perf_counter()
            count = min(budget.depth, remaining)
            rows = (proposals.candidates(count, budget.lanes) if getattr(api, 'lookup_draft', False)
                    else proposals.candidates(count)[:budget.lanes])
            proposal_seconds = perf_counter() - started if diagnostics else 0.
            if diagnostics:
                diagnostics.values['proposal_seconds'] += proposal_seconds
            if not rows:
                direct_started = perf_counter()
                api._eval([anchor])
                if diagnostics:
                    diagnostics.values['direct_steps'] += 1
                continue
            count = len(rows[0])
            proposal_context = tuple(proposals.history[-max(proposals.lengths):])
            actual_prefix = []
            chosen, kept = 0, 1
            # An evaluation failure invalidates the worker's reusable prefix;
            # do not attempt to commit a partially executed native batch.
            refined = api.lanes_evaluate(anchor, rows)
            active_batch = True
            offered += sum(map(len, rows))
            batch_seconds = perf_counter() - started
            if diagnostics:
                diagnostics.start_batch(len(rows), count)
                measured_batch = True
            if cancel.is_set():
                return
            proposals.refine(rows, refined)
            batch_seconds = perf_counter() - started
            survivors = list(range(len(rows)))
            for index in range(count):
                started = perf_counter()
                actual = api.lanes_draw(survivors[0], index)
                if cancel.is_set():
                    batch_seconds += perf_counter() - started
                    return
                actual_prefix.append(actual)
                survivors = [lane for lane in survivors if rows[lane][index] == actual]
                if not survivors:
                    pending = actual
                    batch_seconds += perf_counter() - started
                    break
                chosen = survivors[0]
                kept += 1
                accepted += 1
                proposals.append(actual)
                remaining -= 1
                batch_seconds += perf_counter() - started
                yield actual
                if actual == eos or not remaining or cancel.is_set():
                    return

            started = perf_counter()
            api.lanes_commit(chosen, kept, False)
            active_batch = False
            proposals.observe(proposal_context, rows, actual_prefix)
            batch_seconds += perf_counter() - started
            budget.observe_batch(batch_seconds, kept - 1, len(rows), count)
            if diagnostics:
                diagnostics.finish_batch(kept - 1, batch_seconds)
                measured_batch = False
    finally:
        if active_batch:
            # Streaming may close at any yield, including after a sampled but
            # undelivered correction. Keep all delivered inputs except the
            # final boundary token, and restore only the consumed RNG draws.
            started = perf_counter()
            api.lanes_commit(chosen, kept - 1, True)
            batch_seconds += perf_counter() - started
        api.stats(offered, accepted)
        if diagnostics:
            if measured_batch:
                diagnostics.finish_batch(kept - 1, batch_seconds)
            callback = getattr(api, 'lane_stats', None)
            if callable(callback):
                callback(diagnostics.result(offered, accepted))

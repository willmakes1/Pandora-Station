"""Bounded greedy self-drafting for independent Dory CUDA sessions."""


def _draft_sequence(api, anchor, count, cancel, eos):
    """Use the native fixed-window batch in both fixed and fallback modes."""
    batch = getattr(api, 'draft_many', None)
    guesses = batch(anchor, count, eos) if batch else None
    if cancel.is_set():
        return None
    if guesses is None:
        guesses = []
        last = anchor
        for _ in range(count):
            last = api.draft(last)
            if cancel.is_set():
                return None
            guesses.append(last)
            if last == eos:
                break
    return guesses


class AdaptiveDraftWindow:
    """Request-local acceptance feedback; never inspect or change target logits."""
    steps = (1, 2, 3, 4, 6, 8, 12, 16)

    def __init__(self, maximum):
        if type(maximum) is not int or maximum not in (4, 8, 16):
            raise ValueError("Dory adaptive draft maximum must be 4, 8 or 16")
        self.maximum = maximum
        self.depth = min(3, maximum)
        self.successes = 0

    def observe(self, offered, accepted):
        if accepted < offered:
            self.successes = 0
            # A late miss warrants a small reduction; an early miss should not
            # keep paying for a long suffix. Only the contiguous accepted prefix
            # matters, not the apparent quality of unverified later guesses.
            ceiling = max(1, min(self.depth - 1, accepted + 1))
            self.depth = max(n for n in self.steps if n <= ceiling)
        elif offered == self.depth:
            self.successes += 1
            if self.successes >= 2:
                self.depth = next((n for n in self.steps if self.depth < n <= self.maximum), self.depth)
                self.successes = 0
        else:
            # EOS or the output budget shortened this batch: it is not evidence
            # that the configured window could have been accepted in full.
            self.successes = 0


def draft_tokens(api, ids, max_new, cancel, eos):
    """Both sessions have already consumed ids, including any reused prefix.

    A deterministic proposal is accepted exactly when the target's own draw
    agrees. Only the target draws from the sampling RNG. A rejection rewinds
    the speculative state, never the draw. Only the current guesses are held.
    """
    proposed = accepted = 0
    pending = None
    remaining = max_new
    try:
        depth = api.draft_count
        if type(depth) is not int or not 1 <= depth <= 4:
            raise ValueError("Dory draft count must be between 1 and 4")
        window = (AdaptiveDraftWindow(api.draft_window_max)
                  if getattr(api, 'adaptive_draft', False) else None)
        while remaining > 0 and not cancel.is_set():
            token = api.sample() if pending is None else pending
            pending = None
            if cancel.is_set():
                return
            remaining -= 1
            yield token
            if token == eos or remaining == 0 or cancel.is_set():
                return

            count = min(window.depth if window else depth, remaining)
            guesses = _draft_sequence(api, token, count, cancel, eos)
            if guesses is None:
                return

            # Row j predicts guess j given the anchor and j preceding guesses.
            # Never draw from rows conditioned on a rejected token.
            api.verify(guesses[-1], len(guesses))
            proposed += len(guesses)
            if cancel.is_set():
                return
            kept = 1  # The already-emitted anchor always belongs to the target.
            for j, guess in enumerate(guesses):
                actual = api.draw(j)
                if cancel.is_set():
                    return
                if actual != guess:
                    pending = actual
                    break
                kept += 1
                accepted += 1
                remaining -= 1
                yield actual
                if actual == eos or remaining == 0 or cancel.is_set():
                    return
            # A terminal mismatch only needs emitting. The owner settles the
            # delivered prefix on close when live continuation is supported.
            if pending is None or (remaining > 1 and pending != eos):
                api.commit(kept)
            if window is not None:
                window.observe(len(guesses), kept - 1)
    finally:
        api.stats(proposed, accepted)


class ParallelDraftBudget:
    """Bound speculative work using consumed windows, not accepted batch rates."""
    steps = (4, 8, 16, 32, 64)

    def __init__(self, maximum):
        if type(maximum) is not int or maximum not in (16, 32, 64):
            raise ValueError("Dory parallel window must be 16, 32 or 64")
        self.maximum, self.width = maximum, 4
        self.successes = self.poor_windows = self.cooldown = 0
        self.retired = False

    @property
    def available(self):
        return not self.retired and not self.cooldown

    def finish(self, offered, used, rejected=False):
        if rejected:
            self.successes = 0
            self.width = max(4, self.width // 2)
            if used * 4 < offered * 3:
                self.poor_windows += 1
                self.retired = self.poor_windows >= 3
                self.cooldown = 4 << (self.poor_windows - 1)
            else:
                # A late miss is not a failed probe, but avoid immediately
                # rebuilding another block around the corrected prefix.
                self.cooldown = 1
        elif offered == self.width and used == offered:
            self.successes += 1
            if self.successes == 2:
                self.width = min(self.maximum, self.width * 2)
                self.successes = 0
        else:
            # A short output/EOS tail says nothing about a larger window.
            self.successes = 0

    def fixed_batch(self):
        self.cooldown = max(0, self.cooldown - 1)


def parallel_draft_tokens(api, ids, max_new, cancel, eos):
    """Try small parallel windows, reuse verified-prefix suffixes, back off.

    The configured window is a ceiling. Only consumed complete windows earn
    growth; rejected tails are included in the work budget. Poor probes fall
    back to ordinary fixed drafting and eventually retire for this generation.
    Target sampling and committed-prefix validation are unchanged in both modes.
    """
    offered = accepted = 0
    pending = None
    candidates = []
    window_count = window_used = 0
    remaining = max_new
    try:
        depth, width = api.draft_count, api.parallel_window
        if type(depth) is not int or not 1 <= depth <= 4:
            raise ValueError("Dory draft count must be between 1 and 4")
        budget = ParallelDraftBudget(width)
        history = list(ids[-width:]) or [0]
        while remaining > 0 and not cancel.is_set():
            token = api.sample() if pending is None else pending
            pending = None
            if cancel.is_set():
                return
            if candidates:
                # The target has consumed the previous block, so this new
                # anchor corresponds to the first still-unverified candidate.
                if token == candidates[0]:
                    candidates = candidates[1:]
                    window_used += 1
                    if not candidates:
                        budget.finish(window_count, window_used)
                else:
                    budget.finish(window_count, window_used, rejected=True)
                    candidates = []
            remaining -= 1
            history = (history + [token])[-width:]
            yield token
            if token == eos or not remaining or cancel.is_set():
                return

            parallel = bool(candidates) or budget.available
            if parallel:
                if not candidates:
                    count = min(budget.width, remaining)
                    seeds = [history[i % len(history)] for i in range(count)]
                    # Cold seeds need refinement, but start with only four
                    # positions. Never pay for 64 positions on every miss.
                    candidates = list(api.parallel_propose(token, seeds, 2))
                    if cancel.is_set():
                        return
                    if len(candidates) != count:
                        raise RuntimeError("Dory parallel proposal returned an incomplete block")
                    window_count, window_used = count, 0
                guesses = candidates[:min(depth, remaining)]
                if eos in guesses:
                    guesses = guesses[:guesses.index(eos) + 1]
                api.parallel_verify(token, guesses)
            else:
                # Same bounded fast path as fixed self-drafting. Native state
                # alignment also covers a one-row draft lag on the next probe.
                guesses = _draft_sequence(api, token, min(depth, remaining), cancel, eos)
                if guesses is None:
                    return
                api.verify(guesses[-1], len(guesses))
            offered += len(guesses)
            if cancel.is_set():
                return
            kept = 1
            for j, guess in enumerate(guesses):
                actual = api.draw(j)
                if cancel.is_set():
                    return
                if actual != guess:
                    pending = actual
                    if parallel:
                        budget.finish(window_count, window_used, rejected=True)
                        candidates = []
                    break
                kept += 1
                accepted += 1
                if parallel:
                    window_used += 1
                remaining -= 1
                history = (history + [actual])[-width:]
                yield actual
                if actual == eos or not remaining or cancel.is_set():
                    return
            else:
                if parallel:
                    candidates = candidates[len(guesses):]
                    if not candidates:
                        budget.finish(window_count, window_used)
            if pending is None or (remaining > 1 and pending != eos):
                api.commit(kept)
            if not parallel:
                budget.fixed_batch()
    finally:
        api.stats(offered, accepted)

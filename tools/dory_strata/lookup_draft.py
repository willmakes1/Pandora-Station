"""Request-local token lookup; only the unchanged target sampler emits tokens."""


class TokenLookup:
    """Index completed continuations, never unverified candidate tokens.

    At most two entries per context position. Longer suffixes take priority;
    indexing only complete candidate blocks avoids overwriting useful matches
    with the current, unfinished suffix. Nothing survives the request.
    """

    lengths = (8, 4)

    def __init__(self, tokens, count):
        self.count = count
        self.tokens = []
        self.index = {n: {} for n in self.lengths}
        for token in tokens:
            self.append(token)

    def append(self, token):
        self.tokens.append(token)
        end = len(self.tokens) - self.count
        for n in self.lengths:
            start = end - n
            if start >= 0:
                self.index[n][tuple(self.tokens[start:end])] = end

    def propose(self, count):
        for n in self.lengths:
            if len(self.tokens) < n:
                continue
            start = self.index[n].get(tuple(self.tokens[-n:]))
            if start is not None:
                return self.tokens[start:start + count]
        return []


def lookup_tokens(api, ids, max_new, cancel, eos):
    """Verify copied candidates at any target depth, including one loop.

    No draft model, draft cache or draft RNG. Each target draw is consumed once;
    only a matching prefix survives. No match or a cooldown uses direct decode.
    The native owner settles the delivered prefix if the consumer stops early.
    """
    offered = accepted = 0
    pending = None
    cooldown = misses = 0
    remaining = max_new
    try:
        count = api.draft_count
        if type(count) is not int or not 1 <= count <= 4:
            raise ValueError('Dory lookup batch must be between 1 and 4')
        if remaining <= 0 or cancel.is_set():
            return
        history = TokenLookup(ids, count)
        while remaining > 0 and not cancel.is_set():
            token = api.sample() if pending is None else pending
            pending = None
            if cancel.is_set():
                return
            history.append(token)
            remaining -= 1
            yield token
            if token == eos or not remaining or cancel.is_set():
                return

            if cooldown:
                cooldown -= 1
                guesses = []
            else:
                guesses = history.propose(min(count, remaining))
            if not guesses:
                api._eval([token])
                continue
            if eos in guesses:
                guesses = guesses[:guesses.index(eos) + 1]
            api.lookup_verify(token, guesses)
            offered += len(guesses)
            if cancel.is_set():
                return
            kept = 1  # The emitted anchor is always a target token.
            for index, guess in enumerate(guesses):
                actual = api.draw(index)
                if cancel.is_set():
                    return
                if actual != guess:
                    pending = actual
                    break
                kept += 1
                accepted += 1
                history.append(actual)
                remaining -= 1
                yield actual
                if actual == eos or not remaining or cancel.is_set():
                    return
            if kept - 1 < len(guesses):
                misses = min(misses + 1, 4)
                cooldown = 1 << misses
            else:
                misses = cooldown = 0
            if pending is None or (remaining > 1 and pending != eos):
                api.commit(kept)
    finally:
        api.stats(offered, accepted)

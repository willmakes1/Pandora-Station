"""Shared public-source pacing and failure memory; never grants web authority.

Only origins and bounded failure metadata are retained. No content, queries,
credentials or successful responses are written here. Operator UI owns clear().
"""
import json
import math
from pathlib import Path
import re
import threading
import time

from . import agent_web_policy

MAX_ORIGINS = 256
MAX_STATE_BYTES = 128 * 1024
MAX_RETRY_SECONDS = 7 * 86400
_GUARD = None
_GUARD_LOCK = threading.Lock()


def origin_for(url):
    _, host = agent_web_policy.normalize_url(url)
    # Known search entry points share one failure/pacing identity. This grants
    # no permission to an alias: each actual URL still needs its own allowlist.
    if host in {'duckduckgo.com', 'www.duckduckgo.com', 'html.duckduckgo.com', 'lite.duckduckgo.com'}:
        host = 'duckduckgo.com'
    elif host in {'google.com', 'www.google.com'}:
        host = 'google.com'
    elif host in {'bing.com', 'www.bing.com'}:
        host = 'bing.com'
    return 'https://' + host


def challenge_reason(title, text, *, headings=(), challenge_widget=False, http_status=None):
    """Recognize an explicit access gate, not an article discussing CAPTCHAs."""
    if http_status in {403, 429}:
        return 'rate_limited' if http_status == 429 else 'access_denied'
    labels = [re.sub(r'\s+', ' ', str(value)).strip().casefold() for value in (title, *headings)]
    if any(re.fullmatch(r'(?:error\s*(?:403|429)\s*[:|-]?\s*)?(?:access denied|forbidden|request blocked|'
                        r'too many requests|you have been blocked|sorry, you have been blocked)[.!]?', value)
           for value in labels):
        return 'access_denied'
    if any(re.fullmatch(r'(?:just a moment\.{0,3}|attention required!?(?:\s*\|\s*cloudflare)?|'
                        r'verify (?:that )?you are human|security verification|captcha challenge)', value)
           for value in labels):
        return 'verification_required'
    body = re.sub(r'\s+', ' ', text).strip().casefold()
    if len(body) < 8000 and re.match(
            r'^(?:about this page[ .:]*)?(?:our systems have detected unusual traffic from your computer network|'
            r'(?:we\'re sorry, but )?your computer or network may be sending automated queries)', body):
        return 'unusual_traffic'
    if len(body) < 8000 and re.match(
            r'^(?:duckduckgo\s*){0,2}(?:unfortunately, bots use duckduckgo too\.\s*)?'
            r'please complete the following challenge to confirm this search was made by a human\.?\s+'
            r'select all squares\b', body):
        return 'verification_required'
    if challenge_widget and len(body) < 8000 and re.search(
            r'verify (?:that )?you(?: are|\'re) (?:a )?human|confirm (?:that )?you(?: are|\'re) not a robot|'
            r'complete (?:the |this )?(?:captcha|security check)|checking your browser before', body):
        return 'verification_required'
    return None


class WebAccessBlocked(ValueError):
    def __init__(self, details):
        self.details = dict(details)
        self.retry_after_seconds = details.get('retry_after_seconds')
        self.http_status = details.get('http_status')
        status = 'HTTP' + str(self.http_status) + '; ' if self.http_status else ''
        recovery = ('operator recheck is required' if details['requires_operator'] else
                    'retry after ' + str(self.retry_after_seconds) + ' seconds')
        super().__init__('Public source ' + status + details['reason'].replace('_', ' ') +
                         ': ' + recovery + '; no access challenge was bypassed')


class WebAccessGuard:
    def __init__(self, state_path=None, *, clock=None, monotonic=None, interval_seconds=0.75):
        self.state_path = Path(state_path) if state_path is not None else None
        self.clock, self.monotonic = clock or time.time, monotonic or time.monotonic
        self.interval_seconds = max(0., float(interval_seconds))
        self._lock = threading.RLock()
        self._loaded = False
        self._blocks, self._next_request = {}, {}
        self._state_unavailable = self._capacity_blocked = False

    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        if self.state_path is None:
            return
        try:
            if self.state_path.stat().st_size > MAX_STATE_BYTES:
                raise ValueError('Research guard state exceeds its bound')
            saved = json.loads(self.state_path.read_text('utf8'))
            rows = saved['blocks']
            if (saved.get('version') != 1 or not isinstance(rows, dict) or len(rows) > MAX_ORIGINS
                    or type(saved.get('capacity_blocked', False)) is not bool):
                raise ValueError('Invalid research guard state')
            validated = {}
            for origin, row in rows.items():
                if origin_for(origin) != origin or not isinstance(row, dict):
                    raise ValueError('Invalid research guard origin')
                reason, status, until = row['reason'], row.get('http_status'), row.get('until')
                if (not isinstance(reason, str) or not re.fullmatch(r'[a-z_]{1,64}', reason)
                        or status is not None and (type(status) is not int or not 100 <= status <= 599)
                        or until is not None and (type(until) not in (int, float) or not math.isfinite(until))):
                    raise ValueError('Invalid research guard failure')
                if until is None or until > self.clock():
                    validated[origin] = {'reason': reason, 'http_status': status, 'until': until}
            self._blocks = validated
            self._capacity_blocked = saved.get('capacity_blocked', False)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            self._state_unavailable = True  # Restart must not clear corrupt failure memory.

    def _save(self):
        if self.state_path is None:
            return
        from .config import atomic_json
        try:
            atomic_json(self.state_path, {'version': 1, 'blocks': self._blocks,
                                         'capacity_blocked': self._capacity_blocked}, durable=True)
        except (OSError, ValueError, TypeError):
            self._state_unavailable = True

    def _prune(self):
        now = self.clock()
        for origin, row in list(self._blocks.items()):
            if row['until'] is not None and row['until'] <= now:
                self._blocks.pop(origin)

    def _details(self, origin, row):
        remaining = None if row['until'] is None else max(0, math.ceil(row['until'] - self.clock()))
        return {'status': 'blocked' if remaining is None else 'cooldown', 'reason': row['reason'],
                'origin': origin, 'http_status': row.get('http_status'), 'retry_after_seconds': remaining,
                'requires_operator': remaining is None, 'retry_action': False}

    def check(self, url):
        origin = origin_for(url)
        with self._lock:
            self._load()
            self._prune()
            row = self._blocks.get(origin)
            if row is None and (self._state_unavailable or self._capacity_blocked):
                row = {'reason': 'state_unavailable' if self._state_unavailable else 'guard_capacity',
                       'until': None, 'http_status': None}
            if row is not None:
                raise WebAccessBlocked(self._details(origin, row))

    def wait(self, url, *, cancel=None, check=None):
        """Reserve a paced request while rechecking cancellation and authority."""
        origin = origin_for(url)
        while True:
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Public research request cancelled')
            (check or (lambda: agent_web_policy.check_url(url)))()
            with self._lock:
                self.check(url)
                now = self.monotonic()
                delay = self._next_request.get(origin, 0.) - now
                if delay <= 0:
                    self._next_request = {key: value for key, value in self._next_request.items() if value > now}
                    self._next_request[origin] = now + self.interval_seconds
                    return
            delay = min(delay, .1)
            if cancel is not None:
                cancel.wait(delay)
            else:
                time.sleep(delay)

    def block(self, url, reason, http_status=None, retry_after_seconds=None):
        origin = origin_for(url)
        if not isinstance(reason, str) or not re.fullmatch(r'[a-z_]{1,64}', reason):
            raise ValueError('Use a bounded research failure category')
        if http_status is not None and (type(http_status) is not int or not 100 <= http_status <= 599):
            raise ValueError('Invalid source HTTP status')
        rate_limited = http_status == 429 or reason == 'rate_limited'
        transient = reason in {'network_error', 'source_unavailable'} or http_status is not None and http_status >= 500
        delay = (60 if rate_limited else 15) if rate_limited or transient else None
        if (delay is not None and type(retry_after_seconds) in (int, float)
                and math.isfinite(retry_after_seconds) and retry_after_seconds >= 0):
            delay = min(MAX_RETRY_SECONDS, retry_after_seconds)
        with self._lock:
            self._load()
            self._prune()
            previous = self._blocks.get(origin)
            # Re-observing a blocked browser page must not extend its cooldown.
            if previous is not None:
                if previous['until'] is None:
                    return self._details(origin, previous)
                if delay is not None:
                    if ((previous['reason'], previous['http_status']) == (reason, http_status)
                            or previous['http_status'] == 429 and not rate_limited):
                        return self._details(origin, previous)
                    # A concurrent real rate-limit response must supersede an
                    # earlier short transport failure, without shortening it.
                    delay = max(delay, previous['until'] - self.clock())
            if previous is None and len(self._blocks) >= MAX_ORIGINS:
                self._capacity_blocked = True
                self._save()
                return self._details(origin, {'reason': 'guard_capacity', 'until': None, 'http_status': None})
            row = {'reason': reason, 'http_status': http_status,
                   'until': self.clock() + delay if delay is not None else None}
            self._blocks[origin] = row
            self._save()
            return self._details(origin, row)

    def clear(self, url=None):
        """Operator recovery clears access gates, preserving active cooldowns."""
        with self._lock:
            self._load()
            self._prune()
            if url is None:
                self._blocks = {origin: row for origin, row in self._blocks.items() if row['until'] is not None}
                self._capacity_blocked = self._state_unavailable = False
            else:
                origin = origin_for(url)
                if self._blocks.get(origin, {}).get('until') is None:
                    self._blocks.pop(origin, None)
            self._save()

    def snapshot(self):
        with self._lock:
            self._load()
            self._prune()
            rows = [self._details(origin, row) for origin, row in sorted(self._blocks.items())]
            if self._state_unavailable or self._capacity_blocked:
                rows.append(self._details('', {'reason': 'state_unavailable' if self._state_unavailable else
                                              'guard_capacity', 'until': None, 'http_status': None}))
            return rows


def get_guard():
    """Construct lazily; importing browser/public modules never reads or writes."""
    global _GUARD
    with _GUARD_LOCK:
        if _GUARD is None:
            from . import config
            _GUARD = WebAccessGuard(config.DATA / 'web_access_state.json')
        return _GUARD

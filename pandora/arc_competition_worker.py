"""Private online ARC Competition Mode worker; no game source or generic tools.

Only operator control messages can create/finalize the single scorecard. Public
pixels/actions reach the planner; scorecard results remain host-only and are
available only after closing. No HTTP operation is automatically retried here.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import logging
import math
import re
import sys
from urllib.parse import urlsplit

try:
    from .arc_environment_worker import EngineSession, action_schema, validate_action
except ImportError:  # fixed standalone installation
    import importlib.util
    _spec = importlib.util.spec_from_file_location('arc_competition_codec', '/opt/pandora-arc/competition_codec.py')
    _codec = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_codec)
    EngineSession, action_schema, validate_action = _codec.EngineSession, _codec.action_schema, _codec.validate_action

BASE_URL = 'https://three.arcprize.org'
SDK_VERSION = '0.9.10'
ENGINE_VERSION = '0.9.3'


def sdk_preflight():
    """Check the audited installed SDK before any constructor/network/card call."""
    from importlib.metadata import version
    import inspect
    import arc_agi
    versions = {'arc-agi': version('arc-agi'), 'arcengine': version('arcengine')}
    if versions != {'arc-agi': SDK_VERSION, 'arcengine': ENGINE_VERSION}:
        raise RuntimeError('Competition Mode requires the audited cached ARC SDK versions.')
    if getattr(getattr(arc_agi, 'OperationMode', None), 'COMPETITION', None) is None:
        raise RuntimeError('The installed ARC SDK does not support Competition Mode.')
    for name, required in (('make', {'game_id', 'scorecard_id', 'save_recording'}),
                           ('create_scorecard', {'tags'}), ('close_scorecard', {'scorecard_id'}),
                           ('get_environments', set())):
        method = getattr(arc_agi.Arcade, name, None)
        if not callable(method) or not required.issubset(inspect.signature(method).parameters):
            raise RuntimeError('The installed ARC SDK competition interface is incompatible.')
    return versions


def restrict_http():
    """Fixed service only, no redirects/proxies or arbitrary URL bus operation."""
    import requests
    original = requests.sessions.Session.request
    def request(session, method, url, **kwargs):
        parsed = urlsplit(url)
        if (parsed.scheme != 'https' or parsed.hostname != 'three.arcprize.org'
                or parsed.port not in (None, 443) or parsed.username or parsed.password
                or not parsed.path.startswith('/api/')):
            raise RuntimeError('Competition HTTP endpoint is not allowed.')
        session.trust_env = False
        kwargs['allow_redirects'] = False
        response = original(session, method, url, **kwargs)
        if 300 <= response.status_code < 400:
            raise RuntimeError('Competition HTTP redirects are not allowed.')
        return response
    requests.sessions.Session.request = request


def _safe_id(value):
    if not isinstance(value, str) or re.fullmatch(r'[A-Za-z0-9_.:-]{1,160}', value) is None:
        raise ValueError('The server returned an invalid public identifier.')
    return value


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def final_receipt(card, card_id, environments):
    """Whitelist numeric results; never serialize the SDK object or opaque data."""
    result = {'status': 'unavailable', 'scorecard_id': card_id, 'competition_mode': True,
        'official_score': False, 'scoring_source': 'official_server_close_scorecard',
        'requested_environments': [row['game_id'] for row in environments],
        'scope': 'all server-available environments; server includes unplayed environments',
        'verification': 'Server Competition Mode scorecard; not ARC Prize verified certification.'}
    if (card is None or getattr(card, 'competition_mode', None) is not True
            or getattr(card, 'card_id', None) != card_id):
        result['reason'] = 'The server did not return a confirmed competition scorecard.'
        return result
    score = getattr(card, 'score', None)
    if not _number(score) or not 0 <= score <= 100:
        result['reason'] = 'The server score is unavailable or invalid.'
        return result
    rows = []
    for environment in getattr(card, 'environments', []):
        row = {'game_id': _safe_id(environment.id), 'runs': []}
        for run in getattr(environment, 'runs', []):
            clean = {}
            for name in ('score', 'levels_completed', 'actions', 'resets', 'number_of_levels'):
                value = getattr(run, name, None)
                if _number(value) and value >= 0:
                    clean[name] = value
            for name in ('level_scores', 'level_actions', 'level_baseline_actions'):
                values = getattr(run, name, None)
                if isinstance(values, list) and all(_number(value) and value >= 0 for value in values):
                    clean[name] = list(values)
            row['runs'].append(clean)
        rows.append(row)
    result.update(status='available', score_percent=score, environments=rows)
    return result


class CompetitionWorker:
    def __init__(self, *, arcade_factory=None, encoder=None, action_factory=None):
        self.arcade_factory, self.encoder = arcade_factory, encoder or EngineSession._encode
        self.action_factory = action_factory
        self.arcade = self.env = self.last = self.card_id = None
        self.environments, self.used, self.receipts = [], set(), {}
        self.closed = self.uncertain = False
        self.sequence = 0
        self.game_id = None
        self.sdk_versions = {}

    def initialize(self, api_key):
        if self.arcade is not None or self.closed:
            raise ValueError('Competition initialization may run only once.')
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError('A local ARC_API_KEY is required.')
        logger = logging.getLogger('pandora.arc.competition')
        logger.handlers.clear(); logger.addHandler(logging.NullHandler()); logger.propagate = False
        if self.arcade_factory is None:
            self.sdk_versions = sdk_preflight()
            import arc_agi
            factory, mode = arc_agi.Arcade, arc_agi.OperationMode.COMPETITION
        else:
            factory, mode = self.arcade_factory, 'competition'
        self.arcade = factory(operation_mode=mode, arc_api_key=api_key, arc_base_url=BASE_URL,
            environments_dir='/tmp/competition-no-local-games', recordings_dir='/tmp/competition-recordings',
            logger=logger)
        self.environments = [{'game_id': _safe_id(row.game_id), 'base_id': row.game_id.split('-', 1)[0]}
                             for row in self.arcade.get_environments()]
        if not self.environments or len({row['base_id'] for row in self.environments}) != len(self.environments):
            raise RuntimeError('The server competition catalog is empty or ambiguous.')
        self.card_id = _safe_id(self.arcade.create_scorecard(tags=['pandora', 'competition']))
        return {'environments': deepcopy(self.environments), 'scorecard_id': self.card_id,
                'sdk_versions': dict(self.sdk_versions), 'harness': 'Pandora custom visual harness',
                'competition_mode': True, 'official_verification': False}

    def open(self, game_id, seed=0):
        if self.closed or self.arcade is None or self.env is not None or self.uncertain:
            raise ValueError('Competition arena is not available for another environment.')
        if game_id not in {row['game_id'] for row in self.environments} or game_id in self.used:
            raise ValueError('Competition permits one make per catalog environment.')
        if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
            raise ValueError('Invalid seed.')
        self.used.add(game_id)  # consume before any network call; never blindly replay make
        self.game_id, self.sequence, self.receipts = game_id, 0, {}
        try:
            self.env = self.arcade.make(game_id, seed=seed, scorecard_id=self.card_id,
                                       save_recording=False, render_mode=None)
            if self.env is None:
                raise RuntimeError('Remote environment unavailable.')
            self.last = self._snapshot(self.env.observation_space)
        except Exception:
            self.uncertain = True
            raise RuntimeError('Competition initialization failed; no replacement game was created.') from None
        return deepcopy(self.last)

    def _snapshot(self, observation):
        if observation is None or not observation.frame:
            raise RuntimeError('No confirmed server observation.')
        frames = [{key: encoded[key] for key in ('frame_png_b64', 'width', 'height')}
                  for encoded in map(self.encoder, observation.frame)]
        state = getattr(observation.state, 'name', str(observation.state))
        if state not in ('NOT_PLAYED', 'NOT_FINISHED', 'GAME_OVER', 'WIN'):
            raise RuntimeError('Unexpected server state.')
        available = [] if state in ('GAME_OVER', 'NOT_PLAYED') else observation.available_actions
        return {'observation': frames[-1], 'observation_frames': frames,
            'action_schema': action_schema(available), 'terminal': state == 'WIN',
            'outcome': 'win' if state == 'WIN' else 'running', 'public_status': state,
            'levels_completed': int(observation.levels_completed), 'win_levels': int(observation.win_levels),
            'sequence': self.sequence,
            'arc_scoring': {'status': 'unavailable', 'score_percent': None, 'official_score': False,
                            'reason': 'Competition scoring is withheld until the scorecard closes.'},
            'adapter_metadata': {'game_id': self.game_id, 'mode': 'competition', 'network': BASE_URL,
                'packages': dict(self.sdk_versions), 'harness': 'Pandora custom visual harness',
                'seed': None, 'seed_policy': 'server-controlled; SDK remote path does not apply requested seed',
                'reset_policy': 'server-enforced level resets on the same environment GUID',
                'metrics_visibility': 'status/levels are host-only; model receives public pixels and action_schema'}}

    def observe(self):
        if self.last is None or self.env is None or self.uncertain:
            raise ValueError('No current confirmed competition observation.')
        return deepcopy(self.last)

    def step(self, action, request_id):
        if self.closed or self.uncertain or self.env is None or self.last is None:
            raise RuntimeError('Competition state is unavailable; no action was replayed.')
        if not isinstance(request_id, str) or re.fullmatch(r'[A-Za-z0-9._:-]{1,128}', request_id) is None:
            raise ValueError('Invalid action request identifier.')
        digest = hashlib.sha256(json.dumps(action, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if request_id in self.receipts:
            old, receipt = self.receipts[request_id]
            if old != digest:
                raise ValueError('Action request identifier was already used for a different action.')
            return deepcopy(receipt)
        if self.last['terminal']:
            raise ValueError('This competition environment is complete.')
        available = [] if self.last['public_status'] in ('GAME_OVER', 'NOT_PLAYED') else self.env.observation_space.available_actions
        action = validate_action(action, available)
        if self.action_factory is None:
            from arcengine import GameAction
            factory = GameAction.from_name
        else:
            factory = self.action_factory
        try:
            observed = self.env.step(factory(action['id']),
                                     data={key: value for key, value in action.items() if key != 'id'}, reasoning=None)
            self.sequence += 1
            self.last = self._snapshot(observed)
        except Exception:
            self.uncertain = True
            raise RuntimeError('Competition action outcome is uncertain; no action was retried.') from None
        self.receipts[request_id] = (digest, deepcopy(self.last))
        return deepcopy(self.last)

    def release(self):
        self.env = self.last = None
        self.receipts = {}
        return None

    def close(self):
        if self.closed:
            raise ValueError('The competition scorecard is already closed.')
        self.closed = True
        if self.card_id is None:
            return {'status': 'not_started', 'competition_mode': True, 'official_score': False}
        try:
            card = self.arcade.close_scorecard(self.card_id)
            return final_receipt(card, self.card_id, self.environments)
        except Exception:
            return {'status': 'unavailable', 'scorecard_id': self.card_id, 'competition_mode': True,
                'official_score': False, 'reason': 'Server finalization was not confirmed; no retry was attempted.'}


def main():
    from contextlib import redirect_stdout, redirect_stderr
    import os
    restrict_http()
    logging.disable(logging.CRITICAL)
    worker, bus = CompetitionWorker(), sys.stdout
    with open(os.devnull, 'w') as quiet:
        for line in sys.stdin:
            try:
                if len(line) > 16384:
                    raise ValueError('Control request too large.')
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError('Control request must be an object.')
                op = request.get('op')
                with redirect_stdout(quiet), redirect_stderr(quiet):
                    if op == 'initialize' and set(request) == {'op', 'api_key'}:
                        value = worker.initialize(request['api_key'])
                        request.clear()
                    elif op == 'open' and set(request) == {'op', 'game_id', 'seed'}:
                        value = worker.open(request['game_id'], request['seed'])
                    elif op == 'observe' and set(request) == {'op'}:
                        value = worker.observe()
                    elif op == 'step' and set(request) == {'op', 'action', 'request_id'}:
                        value = worker.step(request['action'], request['request_id'])
                    elif op == 'release' and set(request) == {'op'}:
                        value = worker.release()
                    elif op == 'close' and set(request) == {'op'}:
                        value = worker.close()
                    else:
                        raise ValueError('Unsupported competition control request.')
                result = {'ok': True, 'value': value}
            except (ValueError, KeyError, TypeError):
                # Do not echo SDK validation bodies, raw requests, or secrets.
                result = {'ok': False, 'recoverable': True, 'error': 'Invalid competition operation or arguments.'}
            except Exception:
                result = {'ok': False, 'recoverable': False,
                          'error': 'Competition service failed; no operation was retried.'}
            print(json.dumps(result, separators=(',', ':'), allow_nan=False), file=bus, flush=True)
            if worker.closed:
                return
        # EOF is operator shutdown: close the existing card, never create one.
        with redirect_stdout(quiet), redirect_stderr(quiet):
            if not worker.closed:
                worker.close()


if __name__ == '__main__':
    main()

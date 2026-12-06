"""Private offline ARC engine worker; no source/introspection operations on its bus.

This module is installed outside Harley's workspace and run under Bubblewrap.
Only public engine observations leave the process; metrics are host-only fields.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import io
import json
import logging
import math
import os
from contextlib import contextmanager
from pathlib import Path
import re
import sys

ROOT = Path('/opt/pandora-arc')
SCORING_VERSION = 'arc-agi-0.9.10-rhae'
# Audited generic SDK calculator, not a game implementation. An upgrade must
# explicitly revalidate its formula before claiming the same methodology.
SCORING_SHA256 = '1cc830e48008bec60b8a98ae14d3e9312e8408f102a9878bad42744aa9e489b7'


def action_schema(available):
    names = ['RESET'] + [f'ACTION{n}' for n in sorted(set(available)) if type(n) is int and 1 <= n <= 7]
    variants = []
    for name in names:
        properties = {'id': {'type': 'string', 'const': name}}
        required = ['id']
        if name == 'ACTION6':
            properties.update({key: {'type': 'integer', 'minimum': 0, 'maximum': 63} for key in ('x', 'y')})
            required += ['x', 'y']
        variants.append({'type': 'object', 'properties': properties, 'required': required,
                         'additionalProperties': False})
    return {'oneOf': variants}


def validate_action(action, available):
    if not isinstance(action, dict) or not isinstance(action.get('id'), str):
        raise ValueError('An action object with id is required.')
    allowed = {'RESET'} | {f'ACTION{n}' for n in available if type(n) is int and 1 <= n <= 7}
    if action['id'] not in allowed:
        raise ValueError('Choose an id from the current action_schema.')
    if action['id'] == 'ACTION6':
        if set(action) != {'id', 'x', 'y'} or any(type(action.get(k)) is not int or not 0 <= action[k] <= 63 for k in ('x', 'y')):
            raise ValueError('ACTION6 requires integer x/y coordinates from 0 to 63.')
    elif set(action) != {'id'}:
        raise ValueError('This action accepts only id.')
    return dict(action)


def public_catalog(root=ROOT):
    manifest = json.loads((root/'manifest.json').read_text('utf8'))
    # Never expose tags, baseline actions, levels, source paths or source text.
    return [{'game_id': row['game_id'], 'base_id': row['base_id'], 'source_sha256': row['source_sha256'],
             'license': row.get('license', 'not declared')} for row in manifest['games']]


class EngineSession:
    def __init__(self, game_id, seed=0, *, root=ROOT, factory=None, encoder=None, competition_rehearsal=False):
        if type(seed) is not int or not 0 <= seed <= 2**31-1:
            raise ValueError('seed must be a nonnegative 32-bit integer.')
        if type(competition_rehearsal) is not bool:
            raise ValueError('competition_rehearsal must be a boolean.')
        self.competition_rehearsal = competition_rehearsal
        self._made = False
        self._rehearsal_closed = False
        self.root, self.seed = root, seed
        self.manifest = json.loads((root/'manifest.json').read_text('utf8'))
        matches = [row for row in self.manifest['games'] if game_id in {row['game_id'], row['base_id']}]
        if len(matches) != 1:
            raise ValueError('Select one cached game from catalog().')
        self.game = matches[0]
        for item in self.game['files']:
            path = (root/item['path']).resolve()
            if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise RuntimeError('Cached game integrity check failed; no download is attempted.')
        metadata_file = next((item for item in self.game['files']
                              if Path(item['path']).name == 'metadata.json'), None)
        self.baselines = None
        self.baseline_source = {'game_id':self.game['game_id'],
            'metadata_sha256':metadata_file['sha256'] if metadata_file else None,
            'acquired_origin':self.manifest.get('acquisition_source'),
            'freshness':'verified local cache; not refreshed against the current leaderboard'}
        if metadata_file:
            metadata = json.loads((root/metadata_file['path']).read_text('utf8'))
            baselines = metadata.get('baseline_actions')
            if (metadata.get('game_id') == self.game['game_id'] and isinstance(baselines,list)
                    and 0 < len(baselines) <= 256
                    and all(type(value) is int and value > 0 for value in baselines)):
                self.baselines = baselines
        self.arcade = None
        self.scoring_sdk_version = None
        self.scoring_sdk_sha256 = None
        self.factory = factory or self._make
        self.encoder = encoder or self._encode
        self.env = None
        self.sequence = 0
        self.receipts = {}
        self.last = None

    def _make(self):
        import arc_agi
        import arc_agi.scorecard
        from importlib.metadata import version
        self.scoring_sdk_version = version('arc-agi')
        if self.competition_rehearsal:
            import inspect
            from arcengine import ARCBaseGame
            if (self.scoring_sdk_version != '0.9.10' or version('arcengine') != '0.9.3'
                    or 'ONLY_RESET_LEVELS' not in inspect.getsource(ARCBaseGame.handle_reset)):
                raise RuntimeError('Offline competition rehearsal requires the audited level-reset SDK capability.')
        self.scoring_sdk_sha256 = hashlib.sha256(Path(arc_agi.scorecard.__file__).read_bytes()).hexdigest()
        log = logging.getLogger('pandora.arc'); log.addHandler(logging.NullHandler()); log.propagate = False
        self.arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
            environments_dir=str(self.root/'games'), recordings_dir='/tmp/arc-recordings', logger=log)
        return self.arcade.make(self.game['game_id'], seed=self.seed, save_recording=False, render_mode=None)

    @contextmanager
    def _reset_policy(self, *, initial=False):
        """Generic engine-supported policy, never inspect or alter game logic."""
        if not self.competition_rehearsal:
            yield
            return
        previous = os.environ.get('ONLY_RESET_LEVELS')
        if initial:
            # The SDK needs the first full_reset flag to open its native run.
            # Only this initial make may start it; every later RESET is a level reset.
            os.environ.pop('ONLY_RESET_LEVELS', None)
        else:
            os.environ['ONLY_RESET_LEVELS'] = 'true'
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop('ONLY_RESET_LEVELS', None)
            else:
                os.environ['ONLY_RESET_LEVELS'] = previous

    def _scoring_snapshot(self):
        """Native evaluator receipt only; never part of the model observation.

        get_scorecard is local/in-memory in OFFLINE mode. Do not return the
        scorecard itself: it can include API credentials, tags, or opaque data.
        Scoring failure must not invalidate an otherwise valid game action.
        """
        result = {'status':'unavailable','score_percent':None,
            'level_actions':[],'level_baseline_actions':[],'level_scores_percent':[],
            'levels_completed':None,'number_of_levels':None,'actions':None,'resets':None,
            'methodology_version':SCORING_VERSION,
            'sdk_version':self.scoring_sdk_version,'sdk_scorecard_sha256':self.scoring_sdk_sha256,
            'baseline_source':deepcopy(self.baseline_source),'official_score':False,
            'aggregation':'latest_native_run','run_count':0,'native_runs':[],
            'reset_accounting':'native SDK: level RESET costs one action; initial/full RESET opens a new run',
            'reason':''}
        if self.baselines is None:
            result['reason'] = 'No valid hash-verified cached baseline metadata.'
            return result
        if self.scoring_sdk_version != '0.9.10' or self.scoring_sdk_sha256 != SCORING_SHA256:
            result['reason'] = 'Installed SDK scoring version/fingerprint has not been validated.'
            return result
        try:
            card = self.arcade.get_scorecard() if self.arcade is not None else None
            matches = [environment for environment in getattr(card,'environments',[])
                       if environment.id == self.game['game_id']]
            if len(matches) != 1 or not matches[0].runs:
                result['reason'] = 'Native scorecard has no unique run for this cached game.'
                return result
            runs = []
            for run in matches[0].runs:
                if getattr(run,'message',None):
                    raise ValueError('Native scoring reported unavailable evidence.')
                actions, baseline, scores = run.level_actions, run.level_baseline_actions, run.level_scores
                if (not isinstance(actions,list) or not isinstance(scores,list)
                        or baseline != self.baselines or len(actions) != len(baseline)
                        or len(scores) != len(baseline)
                        or any(type(value) is not int or value < 0 for value in actions)
                        or any(type(value) not in (int,float) or not math.isfinite(value)
                               or not 0 <= value <= 115 for value in scores)
                        or type(run.score) not in (int,float) or not math.isfinite(run.score)
                        or not 0 <= run.score <= 100
                        or type(run.actions) is not int or run.actions != sum(actions)
                        or type(run.resets) is not int or not 0 <= run.resets <= run.actions
                        or type(run.levels_completed) is not int
                        or not 0 <= run.levels_completed <= len(baseline)):
                    raise ValueError('Native scoring receipt does not match cached baseline/counters.')
                runs.append({'score_percent':run.score,'level_actions':list(actions),
                    'level_baseline_actions':list(baseline),'level_scores_percent':list(scores),
                    'levels_completed':run.levels_completed,'number_of_levels':len(baseline),
                    'actions':run.actions,'resets':run.resets})
            result.update(runs[-1],status='available',run_count=len(runs),native_runs=runs)
            result['reason'] = 'Native offline SDK calculation; local trial protocol is not an official submission.'
        except Exception as exc:
            # Exception text can contain unrelated SDK/context data. Keep only
            # its class; do not turn a scoring outage into a replayed action.
            result['reason'] = 'Native scoring unavailable: '+type(exc).__name__
        return result

    @staticmethod
    def _encode(array):
        import numpy as np
        from PIL import Image
        from arc_agi.rendering import COLOR_MAP
        frame = np.asarray(array)
        if frame.ndim != 2 or frame.shape != (64,64) or not np.issubdtype(frame.dtype, np.integer) or frame.min() < 0 or frame.max() > 15:
            raise RuntimeError('Unexpected official frame format.')
        palette = np.asarray([[int(COLOR_MAP[i][j:j+2],16) for j in (1,3,5)] for i in range(16)], dtype=np.uint8)
        out = io.BytesIO()
        # Native engine pixels. The host may lay out temporal frames losslessly
        # and the GUI may enlarge with nearest-neighbor for display.
        Image.fromarray(palette[frame]).save(out,format='PNG')
        raw = out.getvalue()
        return {'frame_png_b64':base64.b64encode(raw).decode('ascii'),'width':64,'height':64,
                'grid_width':64,'grid_height':64,'sha256':hashlib.sha256(raw).hexdigest()}

    def _snapshot(self, observation):
        if observation is None or not observation.frame:
            raise RuntimeError('The engine returned no observation.')
        encoded = [self.encoder(frame) for frame in observation.frame]
        frames = [{key:frame[key] for key in ('frame_png_b64','width','height')} for frame in encoded]
        state = getattr(observation.state,'name',str(observation.state))
        rehearsal_reset = self.competition_rehearsal and state in ('GAME_OVER', 'NOT_PLAYED')
        return {'observation':frames[-1], 'observation_frames':frames,
                'action_schema':action_schema([] if rehearsal_reset else observation.available_actions),
                'terminal':state == 'WIN' if self.competition_rehearsal else state in ('WIN','GAME_OVER'),
                'outcome':'running' if rehearsal_reset else {'WIN':'win','GAME_OVER':'loss'}.get(state,'running'),
                'public_status':state, 'levels_completed':int(observation.levels_completed),
                'win_levels':int(observation.win_levels), 'sequence':self.sequence,
                'arc_scoring':({'status':'unavailable', 'score_percent':None, 'official_score':False,
                    'reason':'Offline rehearsal score is withheld until this environment is finalized.'}
                    if self.competition_rehearsal else self._scoring_snapshot()),
                'adapter_metadata':{'game_id':self.game['game_id'],'seed':self.seed,
                    'game_source_sha256':self.game['source_sha256'],'packages':self.manifest['packages'],
                    'frame_metadata':[{key:frame[key] for key in ('grid_width','grid_height','sha256') if key in frame}
                                      for frame in encoded],
                    'network':'disabled','mode':'competition_rehearsal' if self.competition_rehearsal else 'offline',
                    'competition_rehearsal':self.competition_rehearsal,
                    'reset_policy':'SDK ONLY_RESET_LEVELS; one make; no restart after WIN' if self.competition_rehearsal else 'SDK practice resets',
                    'official_submission':False,
                    'frame_order':'all frames in engine order; observation is last',
                    'pixel_format':'native 64x64 official-palette PNG; no scaling or filtering',
                    'metrics_visibility':'levels/outcome/status are host metrics; pass only frames/action_schema to the model'}}

    def reset(self):
        if self.competition_rehearsal and self._made:
            raise ValueError('Competition rehearsal permits one initial make; use an accepted RESET action for a level reset.')
        self._made = True
        with self._reset_policy(initial=True):
            self.env = self.factory()
        if self.env is None:
            raise RuntimeError('Cached environment could not be initialized.')
        self.sequence = 0; self.receipts = {}
        self.last = self._snapshot(self.env.observation_space)
        return deepcopy(self.last)

    def observe(self):
        if self.last is None or self._rehearsal_closed:
            raise ValueError('Reset the environment first.')
        return deepcopy(self.last)

    def final_score(self):
        """Finalize local rehearsal before exposing its host-only numeric score."""
        if not self.competition_rehearsal:
            raise ValueError('Explicit finalization belongs to competition rehearsal only.')
        if not self._rehearsal_closed:
            self._rehearsal_closed = True
            self._final_score = self._scoring_snapshot()
            self._final_score['competition_rehearsal'] = True
            self._final_score['official_score'] = False
            self._final_score['reset_accounting'] = ('One initial native run; every later RESET is a level reset '
                'and costs one action. Failed visits remain in the same run.')
        return deepcopy(self._final_score)

    def step(self, action, request_id):
        if self._rehearsal_closed:
            raise ValueError('This rehearsal environment was finalized.')
        if not isinstance(request_id,str) or re.fullmatch(r'[A-Za-z0-9._:-]{1,128}',request_id) is None:
            raise ValueError('request_id needs 1..128 ASCII identifier characters.')
        digest = hashlib.sha256(json.dumps(action,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        old = self.receipts.get(request_id)
        if old:
            if old[0] != digest:
                raise ValueError('request_id was already used for a different action.')
            return deepcopy(old[1])
        if self.env is None or self.last is None:
            raise ValueError('Reset the environment first.')
        if self.last['terminal']:
            raise ValueError('This attempt ended; start a new attempt with reset().')
        available = ([] if self.competition_rehearsal and self.last['public_status'] in ('GAME_OVER', 'NOT_PLAYED')
                     else self.env.observation_space.available_actions)
        action = validate_action(action, available)
        from arcengine import GameAction
        try:
            with self._reset_policy():
                observed = self.env.step(GameAction.from_name(action['id']),
                                         data={k:v for k,v in action.items() if k != 'id'},reasoning=None)
            self.sequence += 1
            self.last = self._snapshot(observed)
        except Exception as exc:
            raise RuntimeError('Engine action failed; state may have advanced, so this attempt must not be replayed blindly.') from exc
        self.receipts[request_id] = (digest,deepcopy(self.last))
        return deepcopy(self.last)


def main():
    from contextlib import redirect_stdout
    bus = sys.stdout
    session = None
    for line in sys.stdin:
        try:
            if len(line) > 8192:
                raise ValueError('Control request too large.')
            request = json.loads(line)
            if not isinstance(request,dict):
                raise ValueError('Control request must be an object.')
            operation = request.get('op')
            with redirect_stdout(sys.stderr):
                if operation == 'catalog' and set(request) == {'op'}:
                    value = public_catalog()
                elif operation == 'open' and set(request) <= {'op','game_id','seed','competition_rehearsal'} and session is None:
                    session = EngineSession(request['game_id'],request.get('seed',0),
                        competition_rehearsal=request.get('competition_rehearsal',False));value = session.reset()
                elif operation == 'reset' and set(request) == {'op'} and session is not None:
                    value = session.reset()
                elif operation == 'observe' and set(request) == {'op'} and session is not None:
                    value = session.observe()
                elif operation == 'step' and set(request) == {'op','action','request_id'} and session is not None:
                    value = session.step(request['action'],request['request_id'])
                elif operation == 'final_score' and set(request) == {'op'} and session is not None:
                    value = session.final_score()
                elif operation == 'close' and set(request) == {'op'}:
                    print(json.dumps({'ok':True,'value':None}),file=bus,flush=True);return
                else:
                    raise ValueError('Unsupported control request.')
            response = {'ok':True,'value':value}
        except (ValueError,KeyError,TypeError) as exc:
            response = {'ok':False,'error':str(exc),'recoverable':True}
        except Exception as exc:
            # A runtime failure may have advanced the game. Fail closed rather
            # than risk replaying that action or inventing an observation.
            print(json.dumps({'ok':False,'error':type(exc).__name__+': '+str(exc),'recoverable':False}),file=bus,flush=True)
            return
        print(json.dumps(response,separators=(',',':')),file=bus,flush=True)


if __name__ == '__main__':
    main()

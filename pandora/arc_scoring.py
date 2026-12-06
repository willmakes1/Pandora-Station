"""Host-only ARC RHAE reporting; never included in a visual decision prompt.

Native SDK counters retain level/full-reset semantics. We check the native score
against the published formula, and keep experimental trial statistics separate
from scorecard-style best-per-game aggregation. This is not certification.
"""
from copy import deepcopy
import math
import statistics

METHODOLOGY_URL = 'https://docs.arcprize.org/methodology'
METHODOLOGY_VERSION = 'RHAE-2026-12-03'
SDK_SOURCE_URL = 'https://github.com/arcprize/ARC-AGI/blob/main/arc_agi/scorecard.py'
VERIFIED_SDK_SHA256 = '1cc830e48008bec60b8a98ae14d3e9312e8408f102a9878bad42744aa9e489b7'


def rhae(level_actions, baselines, levels_completed):
    """Published formula in percent, independently checked against native SDK."""
    if (not isinstance(baselines, list) or not baselines
            or any(type(n) is not int or n <= 0 for n in baselines)):
        raise ValueError('Verified positive per-level human baselines are required.')
    if (not isinstance(level_actions, list) or len(level_actions) != len(baselines)
            or any(type(n) is not int or n < 0 for n in level_actions)):
        raise ValueError('Native action counts for every level are required.')
    if type(levels_completed) is not int or not 0 <= levels_completed <= len(baselines):
        raise ValueError('Invalid completed-level count.')
    scores = [min((human / actions) ** 2, 1.15) * 100
              if index < levels_completed and actions > 0 else 0.0
              for index, (human, actions) in enumerate(zip(baselines, level_actions))]
    denominator = len(scores) * (len(scores) + 1) / 2
    weighted = sum(index * score for index, score in enumerate(scores, 1)) / denominator
    # Matches the SDK even for the unusual completed-with-zero-actions case.
    cap = sum(index for index, score in enumerate(scores, 1) if score > 0) / denominator * 100
    return {'score_percent': min(weighted, cap), 'level_scores_percent': scores}


def score_attempt(receipt, outcome):
    """Decorate a native evaluator receipt; unknown/incomplete data is not zero."""
    result = deepcopy(receipt) if isinstance(receipt, dict) else {}
    result.update(methodology_version=METHODOLOGY_VERSION, methodology_url=METHODOLOGY_URL,
                  official_score=False, provisional=outcome not in ('win', 'loss'))
    caveats = list(result.get('caveats') or [])
    caveats.append('Local public-game trial; not a verified or competition-mode leaderboard result.')
    if outcome == 'running':
        caveats.append('Live progress score; the attempt is still running.')
    elif result['provisional']:
        caveats.append('Attempt interrupted or failed: score covers observed progress only.')
    result['caveats'] = list(dict.fromkeys(caveats))
    if result.get('status') != 'available':
        result.update(status='unavailable', score_percent=None,
                      reason=result.get('reason') or 'This run has no native per-level scoring receipt.')
        return result
    try:
        if result.get('sdk_scorecard_sha256') != VERIFIED_SDK_SHA256:
            raise ValueError('Native scorer version has not been checked against the published methodology.')
        calculated = rhae(result.get('level_actions'), result.get('level_baseline_actions'),
                          result.get('levels_completed'))
        native = result.get('score_percent')
        if type(native) not in (int, float) or not math.isfinite(native):
            raise ValueError('Native score is missing or non-finite.')
        if not math.isclose(native, calculated['score_percent'], rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError('Native score does not match the published per-level calculation.')
        result.update(calculated)
        if result.get('run_count', 1) > 1:
            result['caveats'].append('A full reset created multiple native plays; this is the latest play, not a hidden best-of selection.')
    except (ValueError, TypeError, OverflowError) as exc:
        result.update(status='unavailable', score_percent=None, reason=str(exc))
    return result


def available_score(row):
    receipt = row.get('arc_score') or {}
    value = receipt.get('score_percent')
    if (receipt.get('status') == 'available' and type(value) in (int, float)
            and math.isfinite(value) and 0 <= value <= 100):
        return float(value)
    return None


def score_statistics(rows):
    valid = [(row, available_score(row)) for row in rows]
    valid = [(row, score) for row, score in valid if score is not None]
    values = [score for _, score in valid]
    return {'arc_scored_attempts': len(values),
            'arc_unavailable_attempts': len(rows) - len(values),
            'arc_mean_score_percent': statistics.mean(values) if values else None,
            'arc_best_score_percent': max(values) if values else None,
            'arc_incomplete_scores': sum(bool(row['arc_score'].get('provisional')) for row, _ in valid)}


def scorecards(results, model_ids, environment_ids):
    """SDK-style best per environment, then equal-weight mean across games.

Ten independent attempts remain an experiment, not one official evaluation.
Missing games/scores remain missing rather than silently shrinking denominator.
"""
    answer = []
    for model in model_ids:
        games = []
        for environment in environment_ids:
            rows = [row for row in results if row['model_id'] == model and row['environment_id'] == environment]
            valid = [row for row in rows if available_score(row) is not None]
            candidates = []
            for row in valid:
                receipt = row['arc_score']
                native_runs = receipt.get('native_runs') or []
                if native_runs:
                    for index, run in enumerate(native_runs, 1):
                        checked = score_attempt({**receipt, **run, 'native_runs':[], 'run_count':1},
                                                row.get('outcome', 'incomplete'))
                        candidate = {**row, 'arc_score':checked, 'native_run':index}
                        if available_score(candidate) is not None:
                            candidates.append(candidate)
                else:
                    candidates.append({**row, 'native_run':1})
            best = max(candidates, key=lambda row: (available_score(row), not row['arc_score'].get('provisional', False))) if candidates else None
            games.append({'environment_id': environment, 'attempts': len(rows),
                          'score_percent': available_score(best) if best else None,
                          'selected_episode_id': best.get('episode_id') if best else None,
                          'selected_native_run':best.get('native_run') if best else None,
                          'native_runs_considered':len(candidates),
                          'provisional': bool(best and best['arc_score'].get('provisional')),
                          'unavailable_attempts': len(rows) - len(valid)})
        values = [game['score_percent'] for game in games if game['score_percent'] is not None]
        complete = len(values) == len(environment_ids)
        answer.append({'model_id': model, 'official_score': False,
                       'aggregation': 'best_native_play_per_game_then_mean_across_requested_games',
                       'methodology_version': METHODOLOGY_VERSION,
                       'score_percent': statistics.mean(values) if complete and values else None,
                       'observed_games_mean_score_percent': statistics.mean(values) if values else None,
                       'games_scored': len(values), 'games_requested': len(environment_ids),
                       'provisional': not complete or any(game['provisional'] for game in games),
                       'games': games,
                       'label': 'Local scorecard-style aggregation; repeated trials, not a single competition evaluation.'})
    return answer

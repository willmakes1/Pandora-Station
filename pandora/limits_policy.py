"""Optional text and recall budgets shared by settings, prompts and tool readers.

Missing overrides keep the established defaults; positive integers are custom
character caps; zero removes this optional cap. Model context, transport/resource
guards and structural validation are separate. Each active request can freeze a
policy in a ContextVar; changing the GUI never mutates that request's snapshot.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import json
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class LimitSpec:
    key: str
    label: str
    default: int
    group: str
    description: str
    legacy_key: str | None = None


_SPECS = (
    LimitSpec('workspace_read_chars', 'Workspace file page', 32000, 'Reads', 'Default page size for workspace files. Larger files retain offset paging.', 'workspace_read_chars'),
    LimitSpec('self_result_chars', 'Self-knowledge result', 16000, 'Reads', 'Text returned by read_self; full saved records remain available.'),
    LimitSpec('self_source_chars', 'Self-knowledge source', 16000, 'Reads', 'Source excerpts included inside read_self results.'),
    LimitSpec('source_field_chars', 'Source field text', 16000, 'Reads', 'Per-field prose retained in normalized source previews, including market listings. Raw source and truncation notices remain available; identifier/date rules are separate.'),
    LimitSpec('research_record_chars', 'Research record page', 12000, 'Reads', 'Saved research record pages. Default preserves the existing per-call page range.'),
    LimitSpec('research_context_chars', 'Research context', 16000, 'Context', 'Compact research evidence included in an agent request; full records stay saved.'),
    LimitSpec('web_read_chars', 'Web text page', 16000, 'Reads', 'Readable text from allowed websites. Explicit page requests remain supported.'),
    LimitSpec('web_json_page_chars', 'Web data page', 16000, 'Reads', 'Paged structured data retrieved from allowed websites.'),
    LimitSpec('browser_read_chars', 'Browser text page', 16000, 'Reads', 'Visible page text returned by browser inspection.'),
    LimitSpec('automatic_result_chars', 'Automatic tool preview', 12000, 'Context', 'Saved tool results and cited evidence included automatically. Additional records remain available by ID.'),
    LimitSpec('library_read_chars', 'Library read page', 12000, 'Reads', 'Subject-library document text per page.'),
    LimitSpec('guide_read_chars', 'Workflow guide page', 12000, 'Reads', 'Guide excerpts per page. Workspace and host help default to 12,000, up to 24,000 on request. Custom sets one shared cap.'),
    LimitSpec('library_search_chars', 'Library search results', 16000, 'Reads', 'Text excerpts returned by subject-library searches.'),
    LimitSpec('knowledge_bridge_chars', 'Knowledge bridge', 16000, 'Reads', 'Text returned from the configured external knowledge bridge.'),
    LimitSpec('tool_result_chars', 'Tool result preview', 16000, 'Context', 'Tool receipts included in conversation planning; large source artifacts stay saved.'),
    LimitSpec('workspace_result_chars', 'Workspace result envelope', 120000, 'Context', 'Optional text cap on workspace tool responses. Transport and process output guards still apply.'),
    LimitSpec('chat_feedback_chars', 'Conversation feedback', 2200, 'Context', 'Tool feedback retained in the conversation continuation packet.'),
    LimitSpec('route_summary_chars', 'Decision summary', 32000, 'Tool fields', 'Maximum prose length for route/decision summaries; does not set a generation target.'),
    LimitSpec('agenda_chars', 'Agenda text', 65536, 'Tool fields', 'Agenda detail/progress prose. Identifiers, status values and required fields are still validated.'),
    LimitSpec('goal_reason_chars', 'Goal review explanation', 8000, 'Tool fields', 'Public goal-review explanation. An upper bound, not a target, private model thinking or a token budget.'),
    LimitSpec('draft_text_chars', 'Draft content', 262144, 'Tool fields', 'Text supplied to saved drafts; filesystem and resource policies remain in force.'),
    LimitSpec('query_chars', 'Tool query text', 300, 'Tool fields', 'Search/query prose supplied to applicable tools; accepted identifiers and schemas remain validated.'),
)
LIMIT_SPECS = MappingProxyType({spec.key: spec for spec in _SPECS})
LIMIT_MINIMUMS = MappingProxyType({'goal_reason_chars': 8, 'tool_result_chars': 1024,
    'workspace_result_chars': 1024, 'chat_feedback_chars': 1024, 'self_result_chars': 1024,
    'research_context_chars': 1000, 'web_json_page_chars': 1024})


WORKING_MEMORY_DEFAULTS = MappingProxyType({
    'working_memory_details': 16,
    'working_memory_conclusions': 12,
})
WORKING_MEMORY_MAX = 1024


def validate_working_memory(key: str, value: int) -> int:
    if key not in WORKING_MEMORY_DEFAULTS:
        raise ValueError(f'Unknown working memory setting: {key}')
    minimum = 1 if key == 'working_memory_details' else 0
    if type(value) is not int or not minimum <= value <= WORKING_MEMORY_MAX:
        raise ValueError(f'{key}: use an integer from {minimum} to {WORKING_MEMORY_MAX}.')
    return value


def estimated_input_chars(context: int, output: int) -> int:
    """Same preliminary input room for history and recall, before tokenization."""
    reserve = output or min(8192, max(512, context // 4))
    return (context - reserve - 256) * 3


@dataclass(frozen=True)
class WorkingMemoryBudget:
    details: int = WORKING_MEMORY_DEFAULTS['working_memory_details']
    conclusions: int = WORKING_MEMORY_DEFAULTS['working_memory_conclusions']

    @property
    def estimated_chars(self) -> int:
        return self.details * 850 + self.conclusions * 360

    def fit(self, available_chars: int | None) -> WorkingMemoryBudget:
        """Scale optional recall to a fifth of free input, retaining a focal item.

        Estimate the cost of a detailed record and a short cited summary. Callers
        still enforce their actual packet budgets and never truncate stored data.
        """
        if available_chars is None:
            return self
        room = max(0, available_chars // 5)
        cost = self.estimated_chars
        if room >= cost:
            return self
        details = max(1, self.details * room // cost)
        compact = min(self.conclusions * room // cost, max(0, room - details * 850) // 360)
        return WorkingMemoryBudget(details, compact)


@dataclass(frozen=True)
class LimitsPolicy:
    overrides: Mapping[str, int]
    legacy: Mapping[str, int]
    memory: WorkingMemoryBudget = WorkingMemoryBudget()
    input_chars: int | None = None


_CURRENT: ContextVar[LimitsPolicy | None] = ContextVar('pandora_character_limits', default=None)


def validate_limit_overrides(value) -> dict[str, int]:
    """Reject misspelled controls and invalid values rather than silently ignoring them."""
    if not isinstance(value, Mapping):
        raise ValueError('Character limits must be an object of registered keys and integer values.')
    result = {}
    for key, number in value.items():
        if key not in LIMIT_SPECS:
            raise ValueError('Unknown character limit: ' + str(key))
        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise ValueError(f'{key}: use a positive integer, or 0 for Off.')
        if number and number < LIMIT_MINIMUMS.get(key, 1):
            raise ValueError(f'{key}: use at least {LIMIT_MINIMUMS[key]} characters, or 0 for Off.')
        result[key] = number
    return result


def policy_from_settings(settings: Mapping | LimitsPolicy) -> LimitsPolicy:
    if isinstance(settings, LimitsPolicy):
        return settings
    overrides = validate_limit_overrides(settings.get('character_limits', {}))
    legacy = {}
    for key, spec in LIMIT_SPECS.items():
        value = settings.get(spec.legacy_key) if spec.legacy_key else None
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            legacy[key] = value
    memory = WorkingMemoryBudget(**{
        key.removeprefix('working_memory_'): validate_working_memory(key, settings.get(key, default))
        for key, default in WORKING_MEMORY_DEFAULTS.items()
    })
    context = settings.get('agent_context', settings.get('context_size'))
    output = settings.get('agent_max_tokens', settings.get('max_tokens', 512))
    capacity = (estimated_input_chars(context, output)
                if type(context) is int and context > 0 and type(output) is int and output >= 0 else None)
    return LimitsPolicy(MappingProxyType(dict(overrides)), MappingProxyType(legacy), memory, capacity)


@lru_cache(maxsize=1)
def _saved_policy(path: str, modified: int, size: int) -> LimitsPolicy:
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return policy_from_settings(data)
    except (OSError, ValueError, TypeError):
        return policy_from_settings({})


def current_policy(settings=None) -> LimitsPolicy:
    if settings is not None:
        return policy_from_settings(settings)
    scoped = _CURRENT.get()
    if scoped is not None:
        return scoped
    # Read only this tiny configuration file; never initialize a model, database,
    # hardware detector or VM. Guest tools use an explicit request snapshot.
    # Honor an already-loaded host data root (including isolated test stores)
    # without importing the host configuration into standalone guest workers.
    host_config = sys.modules.get('pandora.config')
    data_root = getattr(host_config, 'DATA', None)
    if data_root is None:
        # A standalone host helper still belongs to the selected profile. Never
        # fall back to the original agent's settings before config is imported.
        # Guest bundles need not ship profile management and use request scopes.
        try:
            from .agent_profiles import startup_paths
            data_root = startup_paths(Path(__file__).resolve().parents[1])[0]
        except (ImportError, OSError, ValueError):
            return policy_from_settings({})
    path = Path(data_root) / 'settings.json'
    try:
        stat = path.stat()
    except OSError:
        return policy_from_settings({})
    return _saved_policy(str(path), stat.st_mtime_ns, stat.st_size)


@contextmanager
def limit_scope(settings):
    token = _CURRENT.set(current_policy(settings))
    try:
        yield _CURRENT.get()
    finally:
        _CURRENT.reset(token)


def working_memory_budget(settings=None, *, available_chars: int | None = None) -> WorkingMemoryBudget:
    """Resolve the request snapshot once, constraining it by actual remaining room."""
    policy = current_policy(settings)
    if policy.input_chars is not None:
        available_chars = policy.input_chars if available_chars is None else min(policy.input_chars, available_chars)
    return policy.memory.fit(available_chars)


def limit_mode(key: str, settings=None) -> str:
    LIMIT_SPECS[key]
    overrides = current_policy(settings).overrides
    return 'default' if key not in overrides else 'off' if overrides[key] == 0 else 'custom'


def has_limit_scope() -> bool:
    """Whether this request already owns an immutable policy snapshot."""
    return _CURRENT.get() is not None


def limit_value(key: str, settings=None) -> int | None:
    spec = LIMIT_SPECS[key]
    policy = current_policy(settings)
    value = policy.overrides.get(key, policy.legacy.get(key, spec.default))
    return value or None


def request_limit(key: str, requested=None, *, default=None, maximum=None, settings=None) -> int | None:
    """Resolve an optional paged read without changing existing Default behavior.

    Default retains the reader's existing default/maximum. Custom replaces both
    with the configured cap. Off removes that cap while preserving an explicit
    positive per-call page size. Other output/resource guards remain separate.
    """
    mode = limit_mode(key, settings)
    value = limit_value(key, settings)
    valid_request = isinstance(requested, int) and not isinstance(requested, bool) and requested > 0
    if mode == 'off':
        return requested if valid_request else None
    if mode == 'custom':
        return min(requested, value) if valid_request else value
    preferred = default if default is not None else value
    if key in current_policy(settings).legacy:
        preferred = current_policy(settings).legacy[key]
    chosen = requested if valid_request else preferred
    return min(chosen, maximum) if maximum is not None else chosen


def policy_settings(settings=None) -> dict:
    """Serializable, non-personal snapshot for another worker or the sandbox."""
    policy = current_policy(settings)
    result = {'character_limits': dict(policy.overrides)}
    for key, default in WORKING_MEMORY_DEFAULTS.items():
        value = getattr(policy.memory, key.removeprefix('working_memory_'))
        if value != default:
            result[key] = value
    for key, value in policy.legacy.items():
        legacy_key = LIMIT_SPECS[key].legacy_key
        if legacy_key:
            result[legacy_key] = value
    return result


def overrides_schema() -> dict:
    return {'type': 'object', 'additionalProperties': False,
            'properties': {key: {'type': 'integer', 'anyOf': [{'const': 0}, {'minimum': LIMIT_MINIMUMS.get(key, 1)}],
                                 'description': spec.description + ' Omit for Default; 0 disables this optional cap.'}
                           for key, spec in LIMIT_SPECS.items()}}


def page_limit_schema(key, *, default=None, maximum=None, minimum=1, description='', settings=None):
    """Build a read-size field using the same policy the runtime reader receives."""
    mode = limit_mode(key, settings)
    rule = {'type': 'integer', 'minimum': minimum if mode == 'default' else 1}
    if description:
        rule['description'] = description
    if mode == 'default':
        rule['default'] = request_limit(key, default=default, maximum=maximum, settings=settings)
        if maximum is not None:
            rule['maximum'] = maximum
    elif mode == 'custom':
        rule['default'] = rule['maximum'] = limit_value(key, settings)
    return rule

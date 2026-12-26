"""Pure policy for a cached, turn-pinned coding specialist; never loads weights."""
from pathlib import PurePosixPath

from .cache import DORY2_MODEL_IDS, SPECS, QWEN4_IQ4_XS_ID, QWEN4_MODEL_ID


DEFAULT_SPECIALIST_MODEL = 'qwen36-35b-a3b-q4'
SPECIALIST_MODELS = {
    **{key: SPECS[key].name for key in DORY2_MODEL_IDS},
    QWEN4_MODEL_ID: 'Qwen4-35B-A3B · UD-Q4 · experimental',
    QWEN4_IQ4_XS_ID: 'Qwen4-35B-A3B · UD-IQ4_XS · experimental',
    'qwen38-27b-q4': 'Qwen3.8-27B · UD-Q4 · experimental',
    'qwen38-27b-ai3': 'Qwen3.8-27B · llamAmpere AI3 · experimental',
    'qwen36-35b-a3b-q4': 'Qwen3.6-35B-A3B · Q4',
    'devstral-small-2-q4': 'Devstral Small 2 24B · Q4',
    'gpt-oss-20b-mxfp4': 'gpt-oss-20b · MXFP4',
    'qwen35-9b-q4': 'Qwen3.5-9B · Q4',
    'kimi-linear-48b-q4': 'Kimi Linear 48B-A3B · Q4',
    'nemotron-3-super-120b': 'Nemotron 3 Super 120B',
    'nemotron-3-nano-4b': 'Nemotron 3 Nano 4B',
    'gemma-4-12b-qat': 'Gemma 4 12B · QAT',
}
CODE_SUFFIXES = frozenset({
    '.py', '.pyi', '.pyw', '.js', '.mjs', '.cjs', '.jsx', '.ts', '.tsx',
    '.html', '.htm', '.css', '.scss', '.sass', '.less', '.vue', '.svelte',
    '.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hxx', '.cs', '.rs',
    '.go', '.java', '.kt', '.kts', '.swift', '.rb', '.php', '.lua', '.r',
    '.jl', '.sql', '.sh', '.bash', '.ps1', '.bat', '.cmd', '.scad', '.glsl',
    '.vert', '.frag', '.wgsl', '.hlsl', '.gd', '.vbs', '.pl', '.ex', '.exs',
})
SOURCE_OPERATIONS = frozenset({'write', 'edit', 'append', 'replace_lines'})
EXECUTE_OPERATIONS = frozenset({'execute_code', 'replace_lines_and_run', 'run_python', 'run_blender', 'run_script'})
CAD_DOCUMENTATION = frozenset({'cad_help', 'cad_api', 'blender_help', 'blender_api'})


def available_specialists(discovered_models):
    """Intersect locally discovered IDs with supported text runtimes; no discovery IO."""
    return [identifier for identifier in SPECIALIST_MODELS if identifier in discovered_models]


def specialist_after_primary_change(previous, selected, specialist):
    """Keep an intentionally separate specialist, but follow a matching primary."""
    if previous and specialist == previous and selected in SPECIALIST_MODELS:
        return selected
    return specialist


def choose_specialist(settings, current_model, call=None, *, operation=None, failed_repairs=0, coding_task=False):
    """Recommend an ID for host validation and pinning until this turn ends.

    ``coding_task`` and ``failed_repairs`` must be host-derived. A recommendation
    is not proof weights exist: the controller must resolve its cache before
    loading, retain the same task/evidence/tools, and never acquire a model here.
    """
    if settings.get('coding_specialist_enabled', True) is not True:
        return None
    selected = settings.get('coding_specialist_model', DEFAULT_SPECIALIST_MODEL)
    if not isinstance(selected, str) or selected not in SPECIALIST_MODELS or selected == current_model:
        return None
    if type(failed_repairs) is int and failed_repairs >= 2:
        return selected
    action = call if isinstance(call, str) else call.get('action') if isinstance(call, dict) else None
    if call is None and coding_task is True:
        return selected  # Host-observed saved task; no action or permission is inferred.
    params = (call.get('parameters') or {}) if isinstance(call, dict) else {}
    if not isinstance(params, dict):
        return None
    operation = operation or params.get('operation')
    if operation is not None and not isinstance(operation, str):
        return None
    if action == 'mini_task':
        if operation in EXECUTE_OPERATIONS:
            return selected
        if operation in CAD_DOCUMENTATION and coding_task is True:
            return selected
        if operation in SOURCE_OPERATIONS:
            path = params.get('path', '')
            source_file = isinstance(path, str) and PurePosixPath(path.replace('\\', '/')).suffix.lower() in CODE_SUFFIXES
            if source_file or coding_task is True:
                return selected
    elif action == 'update_skill':
        if coding_task is True or 'code' in params or 'edits' in params:
            return selected
    elif action == 'repair_skill' and operation == 'request':
        return selected
    return None

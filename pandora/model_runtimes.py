"""Model-specific runtime choices; no discovery, downloads or inference."""
import sys

QWEN4_MODEL_ID = 'qwen4-35b-a3b-q4'
QWEN36_MODEL_ID = 'qwen36-35b-a3b-q4'


def runtime_choices(model):
    """Return (stored value, display label) pairs for supported combinations."""
    if isinstance(model, str) and model.startswith('ollama:'):
        return (('ollama', 'Ollama · installed local model'),)
    if sys.platform == 'darwin':
        if model in {'qwen38-27b-ai3', 'gemma4-e2b-huihui-qat'}:
            return ()  # Their packaged custom runtimes are Windows-specific.
        return ((('llama_cpp_qwen4' if model == QWEN4_MODEL_ID else 'auto'),
                 'llama.cpp · native Metal / CPU'),)
    if model == 'gemma4-e2b-huihui-qat':
        return (('auto', 'llama.cpp · Gemma profile'),)
    if model == QWEN4_MODEL_ID:
        return (
            ('llama_cpp_qwen4', 'llama.cpp · Qwen4 native'),
            ('strata', 'Strata · schema tools + vision'),
            ('rustingstrata', 'RustingStrata · experimental'),
        )
    if model == QWEN36_MODEL_ID:
        return (('auto', 'llama.cpp · model default'),
                ('strata', 'Strata · Qwen3.6 MoE · vision'))
    return (('auto', 'llamAmpere · AI3' if model == 'qwen38-27b-ai3'
             else 'llama.cpp · model default'),)


def runtime_engine_for(settings, model=None):
    """Resolve a saved choice without silently substituting another runtime.

    Qwen4 retains its existing setting. Other models use an independent mapping;
    dormant entries are preserved and only the selected model is validated.
    """
    model = settings.get('agent_model', '') if model is None else model
    if model == QWEN4_MODEL_ID:
        from .alternative_runtime import DEFAULT_QWEN4_ENGINE
        engine = settings.get('agent_qwen4_engine', DEFAULT_QWEN4_ENGINE)
        if engine == 'auto':  # Preserve the pre-existing native runtime alias.
            engine = DEFAULT_QWEN4_ENGINE
    else:
        choices = settings.get('agent_model_engines', {})
        if not isinstance(choices, dict):
            raise ValueError('Per-model runtime choices must be a mapping.')
        engine = choices.get(model, 'ollama' if isinstance(model, str) and model.startswith('ollama:') else 'auto')
    if engine not in [value for value, _ in runtime_choices(model)]:
        raise ValueError(f'Runtime {engine!r} is not supported for model {model!r}.')
    return engine


def runtime_tooltip(model):
    if sys.platform == 'darwin':
        return ('macOS uses a locally installed native llama.cpp server with Metal or CPU. '
                'Strata, RustingStrata and llamAmpere are not supported by this Mac package. '
                'The selected GGUF architecture must be supported by your llama.cpp version.')
    if model == QWEN4_MODEL_ID:
        detail = ('Qwen4 supports Strata schema tools and vision or the native llama.cpp runtime. '
                  'Strata image understanding has its own GPU/CPU selection. '
                  'RustingStrata is experimental; incompatible tool combinations fail before loading.')
    elif model == QWEN36_MODEL_ID:
        detail = ('This Qwen3.6 MoE model can use llama.cpp or Strata for text and images. '
                  'Strata uses the cached GGUF, matching local vision projector and locally prepared tokenizer. '
                  'Strata image understanding has its own GPU/CPU selection to preserve reasoning GPU memory.')
    else:
        detail = ('Strata is not supported for this model. The displayed runtime is its existing runtime; '
                  'there is no automatic fallback to a different engine.')
    return detail + ' Choices are saved separately for each model. Restart a trial batch to change its recorded runtime.'

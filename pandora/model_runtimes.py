"""Model-specific runtime choices; no discovery, downloads or inference."""
import sys

from .cache import is_dory_model, QWEN4_MODEL_ID, QWEN4_MODEL_IDS, LFM25_MODEL_ID
from .vision_defaults import GEMMA_IDS

QWEN36_MODEL_ID = 'qwen36-35b-a3b-q4'


def runtime_choices(model):
    """Return (stored value, display label) pairs for supported combinations."""
    if isinstance(model, str) and model.startswith('ollama:'):
        return (('ollama', 'Ollama · installed local model'),)
    if is_dory_model(model):
        from .dory_runtime import hybrid_available, native_available
        choices = (('auto', 'llama.cpp · Dory 2.0'),)
        if hybrid_available():
            choices += (('strata', 'Strata · llama.cpp graph'),)
        if native_available():
            choices += (('strata_dory', 'Strata · Dory CUDA'),)
        return choices
    if sys.platform == 'darwin':
        if model == 'qwen38-27b-ai3' or model in GEMMA_IDS:
            return ()  # Their packaged custom runtimes are Windows-specific.
        return ((('llama_cpp_qwen4' if model in QWEN4_MODEL_IDS else 'auto'),
                 'llama.cpp · native Metal / CPU'),)
    if model in GEMMA_IDS:
        return (('auto', 'llama.cpp · Gemma profile'),)
    if model == LFM25_MODEL_ID:
        return (('auto', 'llama.cpp · LFM2 · local CPU / GPU'),)
    if model in QWEN4_MODEL_IDS:
        choices = (
            ('llama_cpp_qwen4', 'llama.cpp · Qwen4 native'),
            ('strata', 'Strata · schema tools + vision'),
        )
        if model == QWEN4_MODEL_ID:
            choices += (('rustingstrata', 'RustingStrata · experimental'),)
        return choices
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
    if model in QWEN4_MODEL_IDS:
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
    if model == LFM25_MODEL_ID:
        return ('LFM2.5-350M runs its official cached Q8_0 GGUF through the local llama.cpp server. '
                'It is text-only; the publisher documents a 32,768-token context. No remote inference or automatic '
                'download is used. The local llama.cpp build must support the LFM2 architecture.')
    if is_dory_model(model):
        return ('The Dory CUDA engine runs on a single NVIDIA GPU with Q8 KV. '
                'The llama.cpp graph is available directly or through Strata. '
                'Image tasks use the separate vision observer. Existing trials retain their selected runtime.')
    if sys.platform == 'darwin':
        return ('macOS uses a locally installed native llama.cpp server with Metal or CPU. '
                'Strata, RustingStrata and llamAmpere are not supported by this Mac package. '
                'The selected GGUF architecture must be supported by your llama.cpp version.')
    if model in QWEN4_MODEL_IDS:
        detail = ('Qwen4 supports Strata with vision or native llama.cpp. Both quantizations share '
                  'the engine setting. Vision placement is saved per model and applies to both engines on Windows.')
        if model == QWEN4_MODEL_ID:
            detail += ' RustingStrata is experimental.'
        return detail + ' Restart a trial batch to change its recorded runtime.'
    elif model == QWEN36_MODEL_ID:
        detail = ('This Qwen3.6 MoE model can use llama.cpp or Strata for text and images. '
                  'Strata uses the cached GGUF, matching local vision projector and locally prepared tokenizer. '
                  'Strata image understanding has its own GPU/CPU selection to preserve reasoning GPU memory.')
    else:
        detail = ('Strata is not supported for this model. The displayed runtime is its existing runtime; '
                  'there is no automatic fallback to a different engine.')
    return detail + ' Choices are saved separately for each model. Restart a trial batch to change its recorded runtime.'

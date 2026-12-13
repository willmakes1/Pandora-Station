"""Owned offline Qwen3-Omni worker. Imports ML libraries only on prepare/generate.

Thinker and Talker use separately planned GPUs with CPU offload; Code2Wav stays
on the CPU. Audio is returned as a completed WAV, not a realtime audio stream.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import queue
import struct
import sys
import threading
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
try:
    from .agent_profiles import startup_paths
except ImportError:
    from agent_profiles import startup_paths
DATA = startup_paths(ROOT)[0]
MODEL_TYPE = 'qwen3_omni_moe'
PINNED_TRANSFORMERS = '4.57.3'
PINNED_RUNTIME = {'transformers': PINNED_TRANSFORMERS, 'torch': '2.7.1+cu118',
                  'bitsandbytes': '0.50.2', 'accelerate': '1.12.0', 'qwen-omni-utils': '0.0.9',
                  'audioread': '3.1.0'}
MAX_LINE_BYTES = 32 * 1024**2
MIB = 1024**2
CUDA_ALLOCATOR = 'backend:cudaMallocAsync'
TEXT_PREFILL_CHUNK_SIZE = 256
SPEAKERS = ('Chelsie', 'Ethan', 'Aiden')
STYLE_HINTS = {
    'neutral': '',
    'warm': 'Use a warm, friendly conversational delivery.',
    'cheerful': 'Use a cheerful, lightly animated conversational delivery.',
    'calm': 'Use a calm, steady conversational delivery.',
    'serious': 'Use a serious, measured conversational delivery.',
    'gentle': 'Use a gentle, reassuring conversational delivery.',
}
STYLES = tuple(STYLE_HINTS)


class OmniError(RuntimeError):
    pass


class OmniCancelled(OmniError):
    pass


class OmniOutOfMemory(OmniError):
    error_code = 'out_of_memory'
    # Accelerate can leave offloaded parameters on CUDA when forward raises.
    # The host must release this owned process before loading another model.
    memory_recovered = False

    def __init__(self, message, *, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def is_out_of_memory(error):
    return isinstance(error, OmniOutOfMemory) or any(
        cls.__name__ == 'OutOfMemoryError' for cls in type(error).__mro__)


@contextlib.contextmanager
def last_token_logits(thinker):
    """Restrict the pinned Thinker's generation-only vocabulary projection.

    Generation consumes only the last position's logits. Hidden states remain
    intact for native multimodal/Talker conditioning. Never use this around a
    training or teacher-forced scoring call.
    """
    head = getattr(thinker, 'lm_head', None)
    if head is None:
        yield False
        return
    def last_position(module, args):
        hidden, *rest = args
        return (hidden[:, -1:, :], *rest)
    hook = head.register_forward_pre_hook(last_position, prepend=True)
    try:
        yield True
    finally:
        hook.remove()


class CancellationCriteria:
    """HF merges callable criteria into its own StoppingCriteriaList."""
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


def speech_options(speaker='Ethan', style='neutral'):
    if not isinstance(speaker, str) or speaker.strip().casefold() not in {name.casefold() for name in SPEAKERS}:
        raise OmniError('Choose one native Omni speaker: Chelsie, Ethan, or Aiden.')
    if not isinstance(style, str) or style.strip().casefold() not in STYLES:
        raise OmniError('Choose one experimental Omni delivery style: ' + ', '.join(STYLES) + '.')
    canonical = next(name for name in SPEAKERS if name.casefold() == speaker.strip().casefold())
    return canonical, style.strip().casefold()


def speech_prompt(text, style):
    """Talker receives user text; it ignores system segments in the pinned API.

    These bounded hints are experimental conditioning, not native emotion or
    pitch controls. The separately forced output remains the exact supplied text.
    """
    prompt = 'Read the following text aloud exactly, without additions.'
    if STYLE_HINTS[style]:
        prompt += '\nDelivery guidance: ' + STYLE_HINTS[style]
    return prompt + '\nText to read:\n' + text


def validate_runtime():
    for package, expected in PINNED_RUNTIME.items():
        if importlib.metadata.version(package) != expected:
            raise OmniError(f'Use the isolated Omni environment pinned to {package} {expected}.')


def local_path(value, *, directory=False):
    from .storage_budget import _network_path
    path = Path(value)
    if not path.is_absolute() or _network_path(path) or _network_path(path.resolve()):
        raise OmniError('Omni requires absolute local paths; remote locations are disabled.')
    if path.is_symlink() or not (path.is_dir() if directory else path.is_file()):
        raise OmniError('Required local Omni file is missing: ' + path.name)
    return path.resolve()


def model_metadata(value):
    path = local_path(value, directory=True)
    required = ('config.json', 'model.safetensors.index.json',
                'tokenizer_config.json', 'preprocessor_config.json')
    for name in required:
        local_path(path / name)
    if not (path / 'tokenizer.json').is_file():
        local_path(path / 'vocab.json')
        local_path(path / 'merges.txt')
    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    if config.get('model_type') != MODEL_TYPE or not config.get('enable_audio_output', False):
        raise OmniError('Select the complete official Qwen3-Omni Instruct cache with speech components.')
    index = json.loads((path / 'model.safetensors.index.json').read_text(encoding='utf-8'))
    weight_map = index.get('weight_map', {})
    if not isinstance(weight_map, dict) or not weight_map:
        raise OmniError('The Omni safetensors index is empty.')
    if not all(any(name.startswith(prefix) for name in weight_map)
               for prefix in ('thinker.', 'talker.', 'code2wav.')):
        raise OmniError('The cache does not include all Thinker, Talker, and Code2Wav weights.')
    size = 0
    for filename in sorted(set(weight_map.values())):
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith('.safetensors'):
            raise OmniError('Only local safetensors shards from the model index may be loaded.')
        shard = local_path(path / filename)
        with shard.open('rb') as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise OmniError('An Omni safetensors shard is incomplete.')
            header_size = struct.unpack('<Q', prefix)[0]
            if not 2 <= header_size <= 16 * MIB or header_size + 8 > shard.stat().st_size:
                raise OmniError('An Omni safetensors header is invalid or incomplete.')
            header = json.loads(stream.read(header_size))
        tensors = [row for key, row in header.items() if key != '__metadata__']
        try:
            end = max(row['data_offsets'][1] for row in tensors)
        except (KeyError, TypeError, ValueError):
            raise OmniError('An Omni safetensors tensor index is invalid.') from None
        if header_size + 8 + end != shard.stat().st_size:
            raise OmniError('An Omni safetensors shard has incomplete tensor data.')
        size += shard.stat().st_size
    return {'model_dir': str(path), 'available': True, 'weight_bytes': size,
            'weights_include_talker': True, 'audio_implemented': True,
            'supports_audio_output': False, 'audio_validated': False,
            'speakers': list(SPEAKERS), 'speech_styles': list(STYLES),
            'speech_style_control': 'experimental_user_prompt', 'speech_style_validated': False,
            'streaming_audio': False, 'input_modalities': ['text', 'image', 'audio', 'video'],
            'output_modalities': ['text', 'audio'], 'inference_tested': False}


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise OmniError(f'{name} must be an integer from {low} to {high}.')
    return value


def output_budget(context_size, prompt_tokens, requested):
    integer(context_size, 'context_size', 256, 65536)
    integer(requested, 'max_new_tokens', 0, 65536)
    remaining = context_size - prompt_tokens
    if remaining <= 0:
        raise OmniError('The complete Omni input leaves no context space for a response.')
    return remaining if requested == 0 else min(requested, remaining)


def exact_tokens(tokenizer, text):
    if not isinstance(text, str) or not text:
        raise OmniError('Speech requires nonempty text.')
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False) != text:
        raise OmniError('The speech text cannot be represented exactly by the Omni tokenizer.')
    if not tokens or any(token in set(tokenizer.all_special_ids) for token in tokens):
        raise OmniError('Speech text contains a reserved tokenizer token.')
    return tokens


def forced_prefix(tokens, prompt_length, eos_token):
    def allowed(batch_id, input_ids):
        offset = len(input_ids) - prompt_length
        if offset < 0:
            raise OmniError('Speech generation lost its input prefix.')
        return [tokens[offset] if offset < len(tokens) else eos_token]
    return allowed


def text_only_speech_generator(model, torch, inputs, tokens, eos_token, cancel=None):
    """Reuse the pinned native Talker preparation without decoding exact text.

    For plain text, v4.57.3 consumes raw Thinker input embeddings; deeper states
    are only used at multimodal token positions. A real tiny-model test compares
    all Talker inputs against the forced-Thinker path bit-for-bit. Unrecognized,
    padded, batched, or multimodal input retains the reference generation path.
    """
    helpers = ('_get_talker_user_parts', '_get_talker_assistant_parts')
    if not all(hasattr(model, name) for name in helpers):
        return None
    if set(inputs) - {'input_ids', 'attention_mask'}:
        return None
    prompt = inputs['input_ids']
    if prompt.ndim != 2 or prompt.shape[0] != 1:
        return None
    attention = inputs.get('attention_mask')
    if attention is not None and (attention.shape != prompt.shape or not bool(attention.all())):
        return None
    sequences = torch.cat((prompt, prompt.new_tensor([tokens + [eos_token]])), dim=1)
    config = model.config
    for name in ('audio_token_id', 'image_token_id', 'video_token_id'):
        if bool((sequences == getattr(config.thinker_config, name)).any()):
            return None

    def exact_result(input_ids, streamer=None, **unused):
        if cancel is not None and cancel.is_set():
            raise OmniCancelled('Omni generation was cancelled.')
        if not torch.equal(input_ids, prompt):
            raise OmniError('Exact speech input changed during native preparation.')
        # Native generate returns hidden states through the token preceding EOS.
        embeddings = model.thinker.get_input_embeddings()(sequences[:, :-1])
        if cancel is not None and cancel.is_set():
            raise OmniCancelled('Omni generation was cancelled.')
        # This placeholder is never consumed as a deeper state: all multimodal
        # token IDs were rejected above. Repeated references allocate no copies.
        states = ((embeddings,) * (config.talker_config.accept_hidden_layer + 1),)
        if streamer is not None:
            streamer.end()
        return SimpleNamespace(sequences=sequences, hidden_states=states)

    proxy = SimpleNamespace(config=config, has_talker=model.has_talker,
        thinker=SimpleNamespace(generate=exact_result, device=model.thinker.device,
            get_input_embeddings=model.thinker.get_input_embeddings),
        talker=model.talker, code2wav=model.code2wav,
        **{name: getattr(model, name) for name in helpers})

    def generate(**kwargs):
        from transformers import Qwen3OmniMoeForConditionalGeneration
        return Qwen3OmniMoeForConditionalGeneration.generate(proxy, **kwargs)
    return generate


def guarded_talker_generate(generate, *, native_context, context_size, default_eos,
                            cancelled=lambda: False):
    """Reject codec-token truncation before the official pipeline decodes a WAV."""
    def guarded(*args, **kwargs):
        if cancelled():
            raise OmniCancelled('Omni generation was cancelled.')
        prompt_length = int(kwargs['inputs_embeds'].shape[1])
        capacity = min(native_context, context_size())
        remaining = capacity - prompt_length
        if remaining <= 0:
            raise OmniError('The complete speech input exceeds the Talker context capacity.')
        kwargs['max_new_tokens'] = remaining
        result = generate(*args, **kwargs)
        if cancelled():
            raise OmniCancelled('Omni generation was cancelled.')
        sequences = result.sequences if hasattr(result, 'sequences') else result
        eos = kwargs.get('eos_token_id', default_eos)
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        if sequences.shape[-1] == 0 or int(sequences[0, -1]) not in eos:
            raise OmniError('Omni speech reached its generation limit without an audio end marker; no WAV was accepted.')
        return result
    return guarded


def retarget_offload_hook(hook, device):
    """Accelerate otherwise sends every CPU-offloaded block to the first GPU."""
    if getattr(hook, 'offload', False):
        hook.execution_device = device
    for child in getattr(hook, 'hooks', ()):
        retarget_offload_hook(child, device)


def normalized_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise OmniError('Omni requires a nonempty message list.')
    result = []
    for message in messages:
        if not isinstance(message, dict) or message.get('role') not in {'system', 'user', 'assistant', 'tool'}:
            raise OmniError('Invalid Omni conversation role.')
        content = message.get('content', '')
        if isinstance(content, str):
            content = [{'type': 'text', 'text': content}]
        if not isinstance(content, list):
            raise OmniError('Invalid Omni conversation content.')
        checked = []
        for part in content:
            if not isinstance(part, dict):
                raise OmniError('Invalid Omni content item.')
            kind = part.get('type')
            if kind == 'text' and isinstance(part.get('text'), str):
                checked.append({'type': 'text', 'text': part['text']})
                continue
            if kind == 'image_url':
                kind, value = 'image', part.get('image_url', {}).get('url')
            else:
                value = part.get(kind) if kind in {'image', 'audio', 'video'} else None
            if kind not in {'image', 'audio', 'video'} or not isinstance(value, str):
                raise OmniError('Omni supports text and local image, audio, or video inputs.')
            if kind == 'image' and value.startswith(('data:image/png;base64,', 'data:image/jpeg;base64,',
                                                      'data:image/webp;base64,')):
                if len(value) > 20 * MIB:
                    raise OmniError('The inline Omni image is too large.')
            else:
                value = str(local_path(value))
            checked.append({'type': kind, kind: value})
        row = {'role': message['role'], 'content': checked}
        for key in ('tool_calls', 'tool_call_id', 'name'):
            if key in message:
                row[key] = message[key]
        result.append(row)
    return result


def output_path(value):
    path = Path(value).resolve()
    from .storage_budget import _network_path
    if not path.is_relative_to(DATA.resolve()) or _network_path(path) or path.suffix.lower() != '.wav':
        raise OmniError('Omni audio output must be a WAV inside the project user_data folder.')
    if path.exists():
        raise OmniError('The requested Omni audio output already exists.')
    return path


def module_device(name, mapping):
    matches = [(key, value) for key, value in mapping.items() if not key or name == key or name.startswith(key + '.')]
    if not matches:
        raise OmniError('The Omni device map does not cover every model parameter.')
    return max(matches, key=lambda item: len(item[0]))[1]


def component_memory_budget(gpu, free_bytes, largest_fp16_block):
    # The first real load exhausted 12 GiB with 7.95 GiB live tensors and
    # 3.38 GiB fragmented native-allocator reservations. NF4 conversion and
    # host-offload transfers need headroom beyond the static INT4 estimate.
    transfer = int(largest_fp16_block) + (1536 if gpu == 0 else 768) * MIB
    reserve = max((3072 if gpu == 0 else 1536) * MIB, transfer)
    budget = free_bytes - reserve
    if gpu == 0:
        budget = min(budget, 7 * 1024**3)
    if budget < 512 * MIB:
        raise OmniError(f'CUDA{gpu} has {free_bytes // MIB} MiB free; Omni needs at least '
                        f'{reserve // MIB + 512} MiB for this component and offload buffers.')
    return budget, reserve


def plan_component(component, torch, gpu, free_bytes, cpu_bytes, infer_map, compute_sizes, int4):
    """Estimate NF4 GPU placement with unquantized FP16 host offload weights.

    Transformers 4.57.3 casts skipped BNB modules to _pre_quantization_dtype;
    the worker explicitly loads that dtype as float16. Code2Wav is separate.
    """
    names = dict(component.named_modules())
    skip = [name for name, module in names.items() if isinstance(module, torch.nn.Linear)
            and (name.startswith(('audio_tower', 'visual')) or name == 'lm_head' or name.endswith('.gate'))]
    quantized = {name for name, module in names.items() if isinstance(module, torch.nn.Linear) and name not in skip}
    special = {name: torch.float16 for name, _ in component.named_parameters()
               if name.rsplit('.', 1)[0] not in quantized}
    sizes = compute_sizes(component, dtype=torch.float16)
    blocks = [size for name, size in sizes.items()
              if name.startswith('model.layers.') and name.count('.') == 2]
    largest_block = int(max(blocks, default=0))
    gpu_budget, reserve = component_memory_budget(gpu, free_bytes, largest_block)
    mapping = infer_map(component, max_memory={gpu: gpu_budget, 'cpu': cpu_bytes}, dtype=int4,
                        special_dtypes=special,
                        no_split_module_classes=['Qwen3OmniMoeThinkerTextDecoderLayer',
                            'Qwen3OmniMoeTalkerDecoderLayer', 'Qwen3OmniMoeAudioEncoderLayer',
                            'Qwen3OmniMoeVisionBlock'], clean_result=False)
    if any(value == 'disk' or value not in (gpu, 'cpu') for value in mapping.values()):
        raise OmniError('The full Omni model does not fit the selected GPU and available RAM; disk offload is disabled.')
    cpu_required = sum(parameter.numel() * 2 for name, parameter in component.named_parameters()
                       if module_device(name, mapping) == 'cpu')
    if cpu_required > cpu_bytes:
        raise OmniError('Omni CPU offload requires more available RAM than the safe allocation budget.')
    return mapping, skip, cpu_required, {'gpu_weight_budget_bytes': gpu_budget,
        'gpu_load_reserve_bytes': reserve, 'largest_fp16_decoder_bytes': largest_block}


class OmniWorker:
    def __init__(self, model_dir, *, context_size=65536, threads=8):
        self.model_dir = Path(model_dir)
        self.context_size = integer(context_size, 'context_size', 256, 65536)
        self.threads = integer(threads, 'threads', 1, 64)
        self.model = self.processor = self.torch = None
        self.placement = {}
        self.load_plan = {}
        self.audio_validated = self.inference_tested = False
        self._hooks = []
        self._cancel = None

    def _plan(self, *, capacity_estimate=False):
        """Inspect a meta model and NVML snapshots without loading any weights."""
        validate_runtime()
        from .offline import enforce_offline
        enforce_offline()
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = CUDA_ALLOCATOR
        import torch
        import psutil
        from accelerate import init_empty_weights, infer_auto_device_map
        from accelerate.utils import CustomDtype, compute_module_sizes
        from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration
        from .gpu_devices import memory_snapshot, validate_selector
        selectors = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
        if len(selectors) != 2 or len(set(selectors)) != 2 or any(not value.startswith('GPU-') for value in selectors):
            raise OmniError('Expose the reasoning GPU UUID first and the distinct speech GPU UUID second.')
        snapshots = [memory_snapshot(validate_selector(value)) for value in selectors]
        free = [snapshot['free'] for snapshot in snapshots]
        if capacity_estimate:
            free[0] = snapshots[0]['total'] - 1536 * MIB
        local_path(self.model_dir / 'config.json')
        config = Qwen3OmniMoeConfig.from_pretrained(str(self.model_dir), local_files_only=True, trust_remote_code=False)
        config.enable_audio_output = True
        with init_empty_weights():
            skeleton = Qwen3OmniMoeForConditionalGeneration(config)
        cpu_budget = min(96 * 1024**3, int(psutil.virtual_memory().available) - 8 * 1024**3)
        code2wav_bytes = sum(parameter.numel() * 4 for parameter in skeleton.code2wav.parameters())
        cpu_budget -= code2wav_bytes
        if cpu_budget <= 0:
            raise OmniError('Insufficient available system RAM for full Omni audio.')
        device_map, skip = {'code2wav': 'cpu'}, ['code2wav']
        summary = {'weights_loaded': False, 'cuda_initialized': torch.cuda.is_initialized(),
                   'capacity_estimate': capacity_estimate,
                   'requires_existing_reasoner_unload': capacity_estimate,
                   'gpu_uuids': selectors, 'gpu_free_bytes': free,
                   'host_weight_dtype': 'float16', 'code2wav_dtype': 'float32',
                   'code2wav_cpu_bytes': code2wav_bytes, 'components': {}}
        for prefix, gpu in (('thinker', 0), ('talker', 1)):
            component = getattr(skeleton, prefix)
            mapping, excluded, used_cpu, budgets = plan_component(component, torch, gpu, free[gpu], cpu_budget,
                infer_auto_device_map, compute_module_sizes, CustomDtype.INT4)
            device_map.update({prefix + ('.' + key if key else ''): value for key, value in mapping.items()})
            skip.extend(prefix + '.' + key for key in excluded)
            summary['components'][prefix] = {'gpu_index': gpu, 'cpu_weight_bytes': used_cpu, **budgets,
                'gpu_modules': sum(value == gpu for value in mapping.values()),
                'cpu_modules': sum(value == 'cpu' for value in mapping.values())}
            cpu_budget -= used_cpu
        summary['remaining_cpu_budget_bytes'] = cpu_budget
        summary['total_cpu_weight_bytes'] = code2wav_bytes + sum(row['cpu_weight_bytes'] for row in summary['components'].values())
        summary['cuda_initialized'] = torch.cuda.is_initialized()
        del skeleton
        gc.collect()
        return config, device_map, skip, summary

    def preflight(self, *, capacity_estimate=False):
        return self._plan(capacity_estimate=capacity_estimate)[3]

    def gpu_memory(self):
        if self.torch is None or not self.torch.cuda.is_initialized():
            return {'cuda_initialized': False}
        from .gpu_devices import memory_snapshot
        backend = self.torch.cuda.memory.get_allocator_backend()
        rows = []
        for index, selector in enumerate(os.environ['CUDA_VISIBLE_DEVICES'].split(',')):
            physical = memory_snapshot(selector)
            rows.append({'index': index, 'uuid': selector,
                'physical_total_bytes': physical['total'], 'physical_free_bytes': physical['free'],
                'physical_used_bytes': physical['used'],
                'torch_allocated_bytes': self.torch.cuda.memory_allocated(index),
                'torch_reserved_bytes': self.torch.cuda.memory_reserved(index),
                'torch_peak_allocated_bytes': self.torch.cuda.max_memory_allocated(index)})
        return {'cuda_initialized': True, 'allocator': backend, 'gpus': rows,
                'allocator_statistics_limited': backend == 'cudaMallocAsync',
                'headroom_source': 'NVML physical dedicated memory'}

    def metadata(self):
        result = model_metadata(self.model_dir)
        result.update(context_size=self.context_size, loaded=self.model is not None,
                      placement=self.placement, audio_validated=self.audio_validated,
                      load_plan=self.load_plan, gpu_memory=self.gpu_memory(),
                      supports_audio_output=self.audio_validated, inference_tested=self.inference_tested)
        return result

    def prepare(self, request):
        self.context_size = integer(request.get('context_size', self.context_size), 'context_size', 256, 65536)
        threads = integer(request.get('threads', self.threads), 'threads', 1, 64)
        if self.model is not None:
            self.torch.set_num_threads(threads)
            self.threads = threads
            return self.metadata()
        model_metadata(self.model_dir)  # Fail before importing CUDA or allocating anything.
        validate_runtime()
        from .offline import enforce_offline
        enforce_offline()
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[key] = str(threads)
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = CUDA_ALLOCATOR
        import torch
        from transformers import (BitsAndBytesConfig,
                                  Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor)
        torch.set_num_threads(threads)
        self.torch = torch
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise OmniError('The full Omni profile requires the selected reasoning and speech GPUs.')
        config, device_map, skip, self.load_plan = self._plan()
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
            llm_int8_enable_fp32_cpu_offload=True, llm_int8_skip_modules=skip)
        try:
            model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(str(self.model_dir), config=config,
                local_files_only=True, trust_remote_code=False, use_safetensors=True,
                torch_dtype=torch.float16, attn_implementation='sdpa', device_map=device_map,
                quantization_config=quantization, low_cpu_mem_usage=True, offload_buffers=True)
            model.eval()
            # Release unused conversion buffers before running any requests.
            torch.cuda.empty_cache()
            processor = Qwen3OmniMoeProcessor.from_pretrained(str(self.model_dir),
                local_files_only=True, trust_remote_code=False)
            # Code2Wav uses chunked_decode directly, outside Accelerate's forward
            # hook; keep the whole codec resident on CPU in full precision.
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(model.code2wav, recurse=True)
            model.code2wav.to(device='cpu', dtype=torch.float32)
            self.model, self.processor, self.torch = model, processor, torch
            self.threads, self.placement = threads, {key: str(value) for key, value in device_map.items()}
            for module in model.talker.modules():
                if hasattr(module, '_hf_hook'):
                    retarget_offload_hook(module._hf_hook, torch.device('cuda:1'))
            # One official helper calls the Talker projection with Thinker
            # embeddings directly. Move the input before any module wrapper.
            for name in ('text_projection', 'hidden_projection'):
                module = getattr(model.talker, name)
                def align(current, args):
                    target = model.talker.device
                    return tuple(value.to(target) if torch.is_tensor(value) else value for value in args)
                self._hooks.append(module.register_forward_pre_hook(align, prepend=True))
            model.talker.generate = guarded_talker_generate(model.talker.generate,
                native_context=config.talker_config.text_config.max_position_embeddings,
                context_size=lambda: self.context_size, default_eos=model.talker.generation_config.eos_token_id,
                cancelled=lambda: self._cancel is not None and self._cancel.is_set())
            def check_codec_cancel(current, args):
                if self._cancel is not None and self._cancel.is_set():
                    raise OmniCancelled('Omni generation was cancelled.')
            self._hooks.append(model.code2wav.register_forward_pre_hook(check_codec_cancel, prepend=True))
        except BaseException:
            self.unload()
            raise
        return self.metadata()

    def unload(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self.model = self.processor = None
        self.placement = {}
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_initialized():
            self.torch.cuda.empty_cache()
        return {'loaded': False, 'audio_validated': self.audio_validated}

    def _inputs(self, messages, *, enable_thinking=False):
        from qwen_omni_utils import process_mm_info
        messages = normalized_messages(messages)
        template_options = {} if enable_thinking is None else {'enable_thinking': enable_thinking}
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                    **template_options)
        audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
        inputs = self.processor(text=prompt, audio=audios, images=images, videos=videos,
                                use_audio_in_video=True, return_tensors='pt', padding=True)
        return inputs.to(self.model.thinker.device).to(self.model.thinker.dtype)

    def generate(self, request, emit, cancel=None):
        try:
            self._generate(request, emit, cancel)
        except BaseException as exc:
            if not is_out_of_memory(exc):
                raise
            message = str(exc)
            diagnostics = getattr(exc, 'diagnostics', None) or {'traceback': traceback.format_exc()}
            # Drop failed forward frames before collecting model/activation
            # references. Never retain the original CUDA traceback in a queue.
            traceback.clear_frames(exc.__traceback__)
            exc.__traceback__ = exc.__context__ = exc.__cause__ = None
            try:
                self.unload()
            finally:
                raise OmniOutOfMemory(message, diagnostics=diagnostics) from None

    def _generate(self, request, emit, cancel=None):
        started = time.monotonic()
        action = request.get('action', 'generate')
        speaker, style = speech_options(request.get('speaker', 'Ethan'), request.get('speech_style', 'neutral'))
        exact = request.get('text') if action == 'speak' else None
        if action == 'speak' and (not isinstance(exact, str) or not exact):
            raise OmniError('Speech requires nonempty text.')
        cancel = cancel or threading.Event()
        self._cancel = cancel
        def cancelled():
            if not cancel.is_set():
                return False
            emit('complete', text='', finish_reason='cancelled', metrics={
                'agent_generation_state': 'cancelled', 'agent_finish_reason': 'cancelled',
                'agent_total_seconds': time.monotonic() - started})
            return True
        if cancelled():
            return
        self.prepare(request)
        if cancelled():
            return
        if action == 'transcribe':
            messages = [{'role': 'user', 'content': [
                {'type': 'audio', 'audio': str(local_path(request['audio_path']))},
                {'type': 'text', 'text': 'Transcribe the speech exactly in its original language. Return only the transcript.'}]}]
        elif action == 'speak':
            messages = [{'role': 'user', 'content': speech_prompt(exact, style)}]
        else:
            messages = request.get('messages')
        # Exact speech never decodes a free-form response. Keep the official
        # plain assistant prefix so empty reasoning markers do not reach Talker.
        thinking = (None if action == 'speak' else bool(request.get('enable_thinking', False))
                    if action == 'generate' else False)
        inputs = self._inputs(messages, enable_thinking=thinking)
        prompt_length = int(inputs['input_ids'].shape[-1])
        requested = request.get('max_new_tokens', request.get('max_tokens', 0))
        budget = output_budget(self.context_size, prompt_length, requested)
        return_audio = action == 'speak' or bool(request.get('return_audio', False))
        destination = output_path(request['output_path']) if return_audio else None
        tokenizer = self.processor.tokenizer
        from transformers import TextIteratorStreamer
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=.25,
                                        clean_up_tokenization_spaces=False)
        temperature = request.get('temperature', 0.0)
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise OmniError('temperature must be a finite number from 0 to 2.')
        top_p = request.get('top_p', .9)
        if type(top_p) not in (int, float) or not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise OmniError('top_p must be a finite number above 0 and at most 1.')
        top_k = integer(request.get('top_k', 20), 'top_k', 0, 500)
        kwargs = dict(inputs, return_audio=return_audio, thinker_max_new_tokens=budget,
                      thinker_return_dict_in_generate=True, thinker_streamer=streamer,
                      thinker_do_sample=temperature > 0, talker_do_sample=False,
                      thinker_stopping_criteria=[CancellationCriteria(cancel)],
                      talker_stopping_criteria=[CancellationCriteria(cancel)],
                      speaker=speaker, use_audio_in_video=True)
        # Native chunked prefill retains every token in the dynamic KV cache.
        # Qwen's multimodal merge and Talker hidden-state collection require a
        # complete initial forward, so keep their official path unchanged.
        prefill_chunk_size = (TEXT_PREFILL_CHUNK_SIZE if not return_audio
                              and set(inputs) <= {'input_ids', 'attention_mask'}
                              and prompt_length > TEXT_PREFILL_CHUNK_SIZE else None)
        if prefill_chunk_size is not None:
            kwargs['thinker_prefill_chunk_size'] = prefill_chunk_size
        if temperature > 0:
            kwargs.update(thinker_temperature=float(temperature), thinker_top_p=float(top_p), thinker_top_k=top_k)
        if exact is not None:
            target = exact_tokens(tokenizer, exact)
            if len(target) + 1 > output_budget(self.context_size, prompt_length, 0):
                raise OmniError('The exact speech text exceeds the available context budget.')
            kwargs.update(thinker_prefix_allowed_tokens_fn=forced_prefix(target, prompt_length, tokenizer.eos_token_id),
                          thinker_max_new_tokens=len(target) + 1, thinker_do_sample=False,
                          thinker_repetition_penalty=1.0)
            for key in ('thinker_temperature', 'thinker_top_p', 'thinker_top_k'):
                kwargs.pop(key, None)
        generation = self.model.generate
        direct_speech = None
        if exact is not None:
            direct_speech = text_only_speech_generator(self.model, self.torch, inputs, target,
                                                       tokenizer.eos_token_id, cancel)
            if direct_speech is not None:
                generation = direct_speech
        result, failure = [], []
        def run():
            try:
                with self.torch.inference_mode(), last_token_logits(self.model.thinker):
                    result.append(generation(**kwargs))
            except BaseException as exc:
                # An exception object retains its forward frames and GPU
                # tensors. Transfer only scalar diagnostics across threads.
                oom = is_out_of_memory(exc)
                failure.append((type(exc).__name__, str(exc), oom,
                                traceback.format_exc() if oom else None))
                streamer.end()
        emit('start', context_size=self.context_size, return_audio=return_audio,
             prompt_tokens=prompt_length, prefill_chunk_size=prefill_chunk_size)
        inference_started = time.monotonic()
        thread = threading.Thread(target=run, name='omni-generation', daemon=True)
        thread.start()
        first_token = None
        while True:
            try:
                text = next(streamer)
            except queue.Empty:
                if not thread.is_alive():
                    break
                continue
            except StopIteration:
                break
            if text:
                first_token = first_token or time.monotonic()
                if action != 'speak' and not cancel.is_set():
                    emit('token', text=text)
        thread.join()
        if failure:
            name, message, oom, failure_stack = failure[0]
            if oom:
                raise OmniOutOfMemory(f'{name}: {message}', diagnostics={
                    'prompt_tokens': prompt_length, 'prefill_chunk_size': prefill_chunk_size,
                    'traceback': failure_stack})
        if cancelled():
            return
        if failure:
            raise OmniError(f'{name}: {message}')
        generated, audio = result[0] if isinstance(result[0], tuple) else (result[0], None)
        sequences = generated.sequences if hasattr(generated, 'sequences') else generated
        new_ids = sequences[0, prompt_length:]
        text = tokenizer.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if exact is not None and text != exact:
            raise OmniError('Omni changed the forced speech text; no audio was accepted.')
        finished = time.monotonic()
        metrics = {'agent_prompt_tokens': prompt_length, 'agent_output_tokens': int(new_ids.shape[-1]),
                   'agent_prefill_chunk_size': prefill_chunk_size,
                   'agent_context_capacity': self.context_size,
                   'agent_first_token_seconds': (first_token - started) if first_token else None,
                   'agent_generation_seconds': finished - inference_started,
                   'agent_total_seconds': finished - started,
                   'agent_generation_state': 'complete'}
        metrics['agent_tokens_per_second'] = metrics['agent_output_tokens'] / max(.001, metrics['agent_generation_seconds'])
        if exact is not None:
            metrics['agent_speech_path'] = 'direct_text_embeddings' if direct_speech else 'forced_thinker'
            metrics['agent_thinker_decoding_skipped'] = direct_speech is not None
            metrics['exact_text_embedding_fastpath'] = direct_speech is not None
        stop_ids = getattr(self.model.thinker.generation_config, 'eos_token_id', tokenizer.eos_token_id)
        stop_ids = set(stop_ids if isinstance(stop_ids, (list, tuple)) else [stop_ids]) | {tokenizer.eos_token_id}
        stopped = len(new_ids) > 0 and int(new_ids[-1]) in stop_ids
        finish_reason = ('stop' if stopped else 'length' if len(new_ids) >= kwargs['thinker_max_new_tokens'] else 'unknown')
        metrics.update(agent_finish_reason=finish_reason,
                       agent_generation_state='complete' if finish_reason == 'stop' else finish_reason)
        data = {'text': text, 'metrics': metrics, 'finish_reason': finish_reason}
        if return_audio:
            if audio is None:
                raise OmniError('The complete Omni model returned no audio; no voice fallback was used.')
            samples = audio.detach().float().cpu().reshape(-1).numpy()
            import numpy as np
            import soundfile as sf
            if samples.size == 0 or not np.isfinite(samples).all():
                raise OmniError('Omni returned empty or nonfinite audio.')
            if float(np.max(np.abs(samples))) < 1e-5:
                raise OmniError('Omni returned silent audio; no speech output was accepted.')
            if cancelled():
                return
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as output:
                sf.write(output, samples, 24000, format='WAV', subtype='PCM_16')
            if cancel.is_set():
                destination.unlink()  # This request created the file exclusively.
                cancelled()
                return
            self.audio_validated = True
            data.update(audio_path=str(destination), sample_rate=24000,
                        audio_seconds=samples.size / 24000, exact_text=exact is not None,
                        audio_finish_reason='stop', speaker=speaker, speech_style=style,
                        exact_text_embedding_fastpath=direct_speech is not None,
                        speech_style_control='experimental_user_prompt' if style != 'neutral' else 'none',
                        speech_style_validated=False)
        self.inference_tested = True
        emit('complete', **data)

    def handle(self, request, emit, cancel=None):
        action = request.get('action')
        if action == 'metadata':
            emit('complete', metadata=self.metadata())
        elif action == 'preflight':
            emit('complete', metadata=self.preflight(capacity_estimate=request.get('capacity_estimate') is True))
        elif action == 'prepare':
            emit('complete', metadata=self.prepare(request))
        elif action == 'unload':
            emit('complete', metadata=self.unload())
        elif action in ('generate', 'transcribe', 'speak'):
            self.generate(request, emit, cancel)
        else:
            raise OmniError('Unknown Omni worker action.')


def serve(worker, source, output):
    """Keep stdin responsive to cancellation while one request owns inference.

    Cancel is a control record, not another inference request. Its only reply is
    the original request's terminal event, with finish_reason='cancelled'.
    """
    pending = queue.Queue()
    cancellations = {}
    lock = threading.Lock()

    def read():
        try:
            while line := source.readline(MAX_LINE_BYTES + 1):
                try:
                    if len(line.encode('utf-8')) > MAX_LINE_BYTES:
                        raise OmniError('Omni request exceeds the protocol size limit.')
                    request = json.loads(line)
                    if not isinstance(request, dict):
                        raise OmniError('Every Omni request must be an object.')
                    if request.get('action') == 'cancel':
                        target = request.get('target_request_id')
                        if type(target) not in (str, int):
                            raise OmniError('Cancellation needs the original request ID.')
                        with lock:
                            event = cancellations.get(target)
                            if event is not None:
                                event.set()
                        continue
                    request_id = request.get('request_id')
                    if type(request_id) not in (str, int):
                        raise OmniError('Every Omni request needs a scalar request_id.')
                    with lock:
                        if request_id in cancellations:
                            raise OmniError('The request ID is already active.')
                        event = cancellations[request_id] = threading.Event()
                    pending.put((request, event, None))
                except Exception as exc:
                    pending.put(({}, None, exc))
        finally:
            pending.put(None)

    threading.Thread(target=read, name='omni-requests', daemon=True).start()
    while (item := pending.get()) is not None:
        request, cancel, failure = item
        request_id = request.get('request_id')
        def emit(event, **values):
            output.write(json.dumps({'event': event, 'request_id': request_id, **values}, ensure_ascii=False) + '\n')
            output.flush()
        try:
            if failure is not None:
                raise failure
            with contextlib.redirect_stdout(sys.stderr):
                if cancel.is_set():
                    emit('complete', text='', finish_reason='cancelled')
                else:
                    worker.handle(request, emit, cancel)
        except Exception as exc:
            if is_out_of_memory(exc):
                emit('error', error=f'{type(exc).__name__}: {exc}',
                     error_code='out_of_memory', memory_recovered=False, model_loaded=False,
                     diagnostics=getattr(exc, 'diagnostics', {}))
            elif cancel is not None and cancel.is_set():
                emit('complete', text='', finish_reason='cancelled')
            else:
                emit('error', error=f'{type(exc).__name__}: {exc}', model_loaded=getattr(worker, 'model', None) is not None)
        finally:
            with lock:
                cancellations.pop(request_id, None)
            worker._cancel = None
    worker.unload()


class WindowsPipeLines:
    """Read owned anonymous-pipe lines without blocking a Windows stdin read.

    A blocking read on stdin can deadlock native DLL imports (NumPy, SciPy)
    on this Windows/Python runtime. Polling available bytes leaves the handle
    free during imports while the request thread still handles cancellation.
    """
    def __init__(self, source):
        import ctypes
        from ctypes import wintypes
        import msvcrt
        self.ctypes = ctypes
        self.handle = wintypes.HANDLE(msvcrt.get_osfhandle(source.fileno()))
        self.api = ctypes.WinDLL('kernel32', use_last_error=True)
        self.api.PeekNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                         ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        self.api.PeekNamedPipe.restype = wintypes.BOOL
        self.api.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        self.api.ReadFile.restype = wintypes.BOOL
        self.dword = wintypes.DWORD
        self.pending = bytearray()
        self.ended = False

    def readline(self, limit):
        while not self.ended:
            newline = self.pending.find(b'\n')
            if newline >= 0 or len(self.pending) >= limit:
                break
            available = self.dword()
            if not self.api.PeekNamedPipe(self.handle, None, 0, None, self.ctypes.byref(available), None):
                error = self.ctypes.get_last_error()
                if error in (109, 232):  # writer closed / no pipe connection
                    self.ended = True
                    break
                raise self.ctypes.WinError(error)
            if not available.value:
                time.sleep(.01)
                continue
            count = min(available.value, 65536, limit - len(self.pending))
            buffer, received = self.ctypes.create_string_buffer(count), self.dword()
            if not self.api.ReadFile(self.handle, buffer, count, self.ctypes.byref(received), None):
                raise self.ctypes.WinError(self.ctypes.get_last_error())
            self.pending.extend(buffer.raw[:received.value])
        newline = self.pending.find(b'\n')
        count = min(limit, newline + 1 if newline >= 0 else len(self.pending))
        result = bytes(self.pending[:count])
        del self.pending[:count]
        return result.decode('utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--context-size', type=int, default=65536)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args(argv)
    # Explicit diagnostics only: Python thread stacks identify startup stalls
    # without logging prompts, generated tokens, or changing model execution.
    diagnostic_stacks = os.environ.get('PANDORA_OMNI_DIAGNOSTIC_STACKS') == '1'
    if diagnostic_stacks:
        import faulthandler
        faulthandler.enable(file=sys.stderr)
        faulthandler.dump_traceback_later(30, repeat=True, file=sys.stderr)
    from .offline import enforce_offline
    enforce_offline()
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = CUDA_ALLOCATOR
    worker = OmniWorker(args.model_dir, context_size=args.context_size, threads=args.threads)
    source = WindowsPipeLines(sys.stdin) if os.name == 'nt' else sys.stdin
    try:
        serve(worker, source, sys.stdout)
    finally:
        if diagnostic_stacks:
            faulthandler.cancel_dump_traceback_later()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

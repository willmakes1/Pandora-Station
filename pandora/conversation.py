"""Local Ollama chat and sentence buffering. This module never pulls a model."""
from __future__ import annotations

import ipaddress
import http.client
import json
import math
import os
import re
import socket
import struct
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from .generation_diagnostics import tracked_generation
from .harness_templates import compile_provider_request
from .limits_policy import estimated_input_chars


MODEL_TIMEOUT = 48 * 60 * 60
MAX_CONTEXT = 262144

_ROUTE_REPAIR_NOTICE = ContextVar('route_repair_notice', default=None)


@contextmanager
def route_repair_notice(callback):
    """Scope a UI progress hook to the current request, including delegated clients."""
    token = _ROUTE_REPAIR_NOTICE.set(callback)
    try:
        yield
    finally:
        _ROUTE_REPAIR_NOTICE.reset(token)


class LocalServiceError(RuntimeError):
    def __init__(self, *args, failure_kind=None, status_code=None):
        super().__init__(*args)
        self.failure_kind = failure_kind
        self.status_code = status_code


class LocalGenerationError(LocalServiceError):
    """An unfinished provider response; partial text has no execution authority."""
    def __init__(self, message, *, finish_reason='error', partial_text='', metrics=None, recoverable=False):
        super().__init__(message)
        self.finish_reason = finish_reason
        self.partial_text = partial_text
        self.metrics = dict(metrics or {})
        self.recoverable = bool(recoverable)


def _object_schema(**properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def _reply_messages(messages):
    """Scope this inference to a user-facing outcome while preserving evidence."""
    instruction = (
        'CURRENT INFERENCE PHASE: The host has selected a user-facing reply. '
        'Answer the original user request briefly in natural language using the supplied observations. '
        'Tool selection and execution belong to other phases. Return reply text only, without tool envelopes, '
        'tool-call markup or another proposed action. Claim a file change, execution, test or completion only '
        'when its actual supplied receipt confirms it. If requested work failed or remains pending, '
        'state that outcome and the relevant blocker honestly. This phase instruction overrides earlier '
        'instructions to choose a tool for this inference.')
    result = [dict(row) for row in messages]
    index = next((i for i, row in enumerate(result) if row.get('role') == 'system'), None)
    if index is None:
        result.insert(0, {'role': 'system', 'content': instruction})
    else:
        result[index]['content'] = str(result[index].get('content', '')) + '\n\n' + instruction
    return result


def validated_sampling(temperature=0., top_p=.9, top_k=20, max_tokens=None,
                       context_size=4096, *, enable_thinking=False):
    """Validate user-facing sampler controls before constructing local requests."""
    if max_tokens is None:
        max_tokens = 2048 if enable_thinking else 512
    values = dict(temperature=temperature, top_p=top_p, top_k=top_k,
                  max_tokens=max_tokens, context_size=context_size)
    for name, low, high in (("temperature", 0, 2), ("top_p", .01, 1)):
        value = values[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be from {low} to {high}.")
    for name, low, high in (("top_k", 0, 100), ("max_tokens", 0, 65536),
                            ("context_size", 1024, MAX_CONTEXT)):
        if type(values[name]) is not int or not low <= values[name] <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return values


def loopback_url(value: str) -> str:
    """Canonicalize a literal loopback HTTP endpoint; never resolve arbitrary DNS."""
    try:
        parsed = urlsplit(value.strip())
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid local service address.") from exc
    if (parsed.scheme != "http" or not host or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or parsed.path not in ("", "/")):
        raise ValueError("Use an HTTP loopback address without a path, credentials, or query.")
    if host.lower() == "localhost":
        host = "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("Only localhost or a literal loopback IP is allowed.") from exc
    if not address.is_loopback:
        raise ValueError("Only local loopback services are allowed.")
    authority = f"[{address}]" if address.version == 6 else str(address)
    return f"http://{authority}" + (f":{port}" if port is not None else "")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise LocalServiceError("The local service attempted a redirect; redirects are blocked.")


def _remote_model(item: dict) -> bool:
    name = str(item.get("name", item.get("model", ""))).lower()
    return bool(item.get("remote_host") or item.get("remote_model")
                or name.endswith("-cloud") or name.endswith(":cloud"))


class OllamaClient:
    service_name = "Ollama"
    supports_operation_routes = True
    supports_payload_mode_routes = True
    supports_tool_reconsideration = True

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = MODEL_TIMEOUT,
                 enable_thinking: bool = False, cpu_only: bool = False,
                 num_threads: int | None = None, keep_alive: str | int = -1,
                 temperature: float = 0., top_p: float = .9, top_k: int = 20,
                 max_tokens: int | None = None, context_size: int = 4096, model_id=None):
        self.base_url = loopback_url(base_url)
        self.model_id = model_id
        self._active_cancel = None
        self.timeout = timeout
        self.enable_thinking = bool(enable_thinking)
        self.cpu_only = bool(cpu_only)
        if num_threads is not None and (type(num_threads) is not int or not 1 <= num_threads <= 256):
            raise ValueError("Local CPU thread count must be an integer from 1 to 256, or omitted.")
        if not ((type(keep_alive) is int and keep_alive == -1)
                or (isinstance(keep_alive, str) and re.fullmatch(r"[1-9][0-9]{0,4}[smh]", keep_alive))):
            raise ValueError("Model keep-alive must be -1 for residency until release, or a positive duration such as 30m.")
        self.num_threads = num_threads
        self.keep_alive = keep_alive
        self.sampling = validated_sampling(temperature, top_p, top_k, max_tokens, context_size,
                                           enable_thinking=self.enable_thinking)
        self.last_metrics = {}
        # Do not let HTTP_PROXY route a loopback request to a remote service.
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _open(self, path: str, payload=None, timeout=None, *, cancel=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers={"Content-Type": "application/json", "Accept": "application/json"}
        if getattr(self, '_api_key', None):
            headers['Authorization']='Bearer '+self._api_key
        if cancel is not None:
            return self._inference_response(path, body, headers, cancel)
        request = Request(self.base_url + path, data=body,
                          headers=headers)
        try:
            return self._opener.open(request, timeout=timeout or self.timeout)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            if isinstance(getattr(exc, "reason", None), ConnectionRefusedError):
                hint = ("Use Start Ollama in Agent Config or start your configured service." if self.service_name == "Ollama"
                        else "Choose llama.cpp · cached models to launch locally, or start your external server.")
                raise LocalServiceError(f"No {self.service_name} server at {self.base_url}. {hint}") from exc
            raise LocalServiceError(f"Local {self.service_name} request failed: {exc}") from exc

    @contextmanager
    def _inference_response(self, path, body, headers, cancel):
        endpoint = urlsplit(self.base_url)
        connection = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=min(5, self.timeout))
        finished = threading.Event()
        response = None
        try:
            try:
                if not cancel.is_set():
                    connection.connect()
                    sock = connection.sock
                    # Winsock select() with a Python-level 48-hour timeout can
                    # stay asleep after a cross-thread shutdown. Use blocking
                    # I/O with the OS receive/send timeout and close on Stop.
                    sock.setblocking(True)
                    whole = int(self.timeout)
                    limit = (max(1, int(self.timeout * 1000)) if os.name == "nt" else
                             struct.pack("@ll", whole, int((self.timeout - whole) * 1_000_000)))
                    for option in (socket.SO_RCVTIMEO, socket.SO_SNDTIMEO):
                        sock.setsockopt(socket.SOL_SOCKET, option, limit)

                    def interrupt():
                        while not finished.wait(.05):
                            if cancel.is_set():
                                try:
                                    sock.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass
                                descriptor = sock.detach()
                                if descriptor != -1:
                                    socket.close(descriptor)
                                return

                    threading.Thread(target=interrupt, daemon=True).start()
                    connection.request("POST", path, body, headers)
                    response = connection.getresponse()
                    if response.status != 200 and not cancel.is_set():
                        detail = response.read(2048).decode("utf-8", "replace")
                        raise LocalServiceError(f"Local {self.service_name} returned HTTP {response.status}: {detail}",
                                                status_code=response.status)
            except (OSError, http.client.HTTPException) as exc:
                if not cancel.is_set():
                    raise LocalServiceError(f"Local {self.service_name} request failed: {exc}") from exc
            yield None if cancel.is_set() else response
        finally:
            finished.set()
            if response is not None:
                response.close()
            connection.close()

    def _json(self, path: str, payload=None):
        with self._open(path, payload, timeout=min(15, self.timeout)) as response:
            return json.load(response)

    def models(self) -> list[str]:
        entries = self._json("/api/tags").get("models", [])
        return sorted({str(item["name"]) for item in entries
                       if item.get("name") and not _remote_model(item)})

    def _validate_model(self, model: str) -> None:
        if model not in self.models():
            raise LocalServiceError("Choose a model already installed in the local Ollama cache.")
        # A renamed cloud model can evade a name check. Inspect metadata before inference.
        details = self._json("/api/show", {"model": model})
        if _remote_model(details):
            raise LocalServiceError("Cloud-backed models are disabled. Select a local model.")
        capabilities = details.get("capabilities")
        if capabilities is not None and "completion" not in capabilities:
            raise LocalServiceError("This installed model does not support chat/completion.")
        from .model_context import context_from_metadata
        native = context_from_metadata(details.get('model_info', {}))
        requested = getattr(self, 'requested_context_size', self.sampling['context_size'])
        self.requested_context_size = requested
        self.native_context_size = native
        self.sampling['context_size'] = min(requested, native) if native else requested

    def _options(self) -> dict:
        options = {"num_predict": self.sampling["max_tokens"] or -1,
                   "num_ctx": self.sampling["context_size"],
                   **{key: self.sampling[key] for key in ("temperature", "top_p", "top_k")}}
        if self.cpu_only:
            # Reserve the small GPU for speech without changing server settings.
            options["num_gpu"] = 0
        if self.num_threads is not None:
            options["num_thread"] = self.num_threads
        return options

    def prepare_context(self, model):
        """Resolve local Ollama capacity before the controller budgets evidence."""
        if self.service_name == 'Ollama':
            self._validate_model(model)

    @property
    def options(self):
        return dict(self.sampling, enable_thinking=self.enable_thinking)

    def cancel(self):
        event = self._active_cancel
        if event is not None:
            event.set()

    def close(self):
        self.cancel()
        if self.model_id:
            self.unload(self.model_id)

    def status(self):
        records = self._json('/api/tags').get('models', [])
        row = next((r for r in records if r.get('name') == self.model_id and not _remote_model(r)), None)
        return {'ready': row is not None, 'profile': {'model': {'sha256': row.get('digest', '') if row else ''}}}

    def unload(self, model: str) -> None:
        """Release one installed local model explicitly requested by this app.

        Ollama is a shared service: the controller must track which models it
        used and call this on quit/model switch, never after individual turns
        or for unrelated resident models. No server-wide setting is changed.
        """
        self._validate_model(model)
        event = self._json("/api/generate", {"model": model, "keep_alive": 0, "stream": False})
        if not isinstance(event, dict) or event.get("error"):
            raise LocalServiceError(str(event.get("error", "Invalid local unload response"))
                                    if isinstance(event, dict) else "Invalid local unload response")
        if event.get("remote_host") or event.get("remote_model"):
            raise LocalServiceError("Unexpected remote inference metadata; stopped.")
        if not event.get("done"):
            raise LocalServiceError("Local model unload did not complete.")

    def _record_server_metrics(self, event: dict) -> None:
        for source, target in (("load_duration", "agent_load_seconds"),
                               ("prompt_eval_duration", "agent_prompt_eval_seconds"),
                               ("eval_duration", "agent_generation_seconds"),
                               ("total_duration", "agent_server_total_seconds")):
            value = event.get(source)
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                self.last_metrics[target] = value / 1_000_000_000
        for source, target in (("prompt_eval_count", "agent_prompt_tokens"),
                               ("eval_count", "agent_output_tokens")):
            value = event.get(source)
            if type(value) is int and value >= 0:
                self.last_metrics[target] = value
        duration = self.last_metrics.get("agent_generation_seconds", 0)
        # A single prefill token can report near-zero eval time; its apparent
        # throughput is not a meaningful decode-speed measurement.
        if duration > 0 and self.last_metrics.get("agent_output_tokens", 0) > 1:
            self.last_metrics["agent_tokens_per_second"] = self.last_metrics["agent_output_tokens"] / duration

    def warm(self, model: str, cancel: threading.Event, system_prompt: str | None = None) -> dict:
        """Load an installed local model and optionally prefill its exact policy.

        Call on a worker thread. Empty-message chat is Ollama's documented preload
        operation. An optional complete system prompt primes the prefix cache with
        one discarded token; it never enters conversation history. Placement,
        context and thread options match subsequent turns.
        """
        self.last_metrics = {}
        if cancel.is_set():
            return {}
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise ValueError("The system prompt must be text.")
        prefill_messages(system_prompt, self.sampling)  # Reject known oversize before metadata IO.
        started = time.perf_counter()
        self._validate_model(model)
        messages = prefill_messages(system_prompt, self.sampling)
        if cancel.is_set():
            return {}
        options = self._options()
        if messages:
            options["num_predict"] = 1
        payload = {"model": model, "messages": messages, "stream": False,
                   "think": False if messages else self.enable_thinking,
                   "keep_alive": self.keep_alive, "options": options}
        # Model loading can exceed the short metadata timeout used by _json.
        with self._open("/api/chat", payload, cancel=cancel) as response:
            if response is None:
                return {}
            try:
                event = json.load(response)
            except (OSError, ValueError) as exc:
                if cancel.is_set():
                    return {}
                raise LocalServiceError(f"Local model warm-up failed: {exc}") from exc
        if cancel.is_set():
            return {}
        if not isinstance(event, dict) or event.get("error"):
            raise LocalServiceError(str(event.get("error", "Invalid local warm-up response")) if isinstance(event, dict) else "Invalid local warm-up response")
        if event.get("remote_host") or event.get("remote_model"):
            raise LocalServiceError("Unexpected remote inference metadata; stopped.")
        if event.get("message", {}).get("tool_calls"):
            raise LocalServiceError("This conversation has no tool executor; a tool call was requested.")
        if not event.get("done"):
            raise LocalServiceError("Local model warm-up did not complete.")
        self._record_server_metrics(event)
        self.last_metrics["agent_warmup_seconds"] = time.perf_counter() - started
        if messages:
            self.last_metrics["agent_prefill_seconds"] = self.last_metrics.get("agent_prompt_eval_seconds", 0)
        return dict(self.last_metrics)

    def stream_chat(self, model: str, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        yield from self._ollama_chat(model, messages, cancel)

    def stream_chat_fast(self, model, messages, cancel):
        """A spoken answer without a private thinking pass, for this request only."""
        yield from self._ollama_chat(model, messages, cancel, thinking=False)

    def _structured_json(self, model, messages, cancel, schema):
        raw = ''.join(self._ollama_chat(model, messages, cancel, schema=schema))
        if cancel.is_set():
            return None
        try:
            from .reflection import _unique_object
            return json.loads(raw, object_pairs_hook=_unique_object,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON number')))
        except ValueError as exc:
            raise LocalServiceError('The local model returned incomplete structured data.') from exc

    def stream_route(self, model, messages, cancel, actions=None):
        from .conversation_router import ROUTE_ACTIONS
        from .operation_routes import enabled_route_choices
        names = sorted(enabled_route_choices(ROUTE_ACTIONS - {'reply'} if actions is None else actions) | {'reply'})
        schema = _object_schema(action={'type': 'string', 'enum': names})
        try:
            value = self._structured_json(model, messages, cancel, schema)
        except LocalServiceError as exc:
            # A completed selector can reject a plain label before JSON parsing.
            # Keep incomplete streams, transport errors and cancellations out.
            if (exc.failure_kind != 'response_format' or cancel.is_set()
                    or not isinstance(getattr(exc, 'public_response', None), str)):
                raise
            value = None
            rejected = exc
        else:
            if cancel.is_set():
                return
            if isinstance(value, dict) and set(value) == {'action'} and value['action'] in names:
                yield value['action']
                return
            from .schema_correction import route_rejection
            from .structured_response import schema_diagnostics
            rejected = route_rejection(self, schema_diagnostics(value, schema), schema)
        from .schema_correction import recover_route
        selected = recover_route(self, model, value, schema, cancel, original=messages, rejection=rejected,
                                 notice=_ROUTE_REPAIR_NOTICE.get())
        if cancel.is_set():
            return
        if selected is None:
            raise rejected
        yield selected

    def stream_tool(self, model, messages, cancel, action, *, catalog=None, operation=None, payload_mode=None, allow_reconsider=False):
        from .conversation_tools import CONVERSATION_ACTIONS, TOOL_SCHEMAS, validate_tool_call
        from .operation_routes import validate_selected_operation, operation_schema, validate_operation_binding
        if action not in CONVERSATION_ACTIONS:
            raise ValueError('Unknown selected conversation action.')
        validate_selected_operation(action, operation)
        if payload_mode is not None and (action != 'mini_task' or operation is None):
            raise ValueError('A payload mode requires a selected workspace operation.')
        if catalog is not None:
            from .tool_grounding import validate_catalog
            validate_catalog(catalog)
        from .capability_registry import parameter_schema
        if type(allow_reconsider) is not bool:
            raise ValueError('allow_reconsider must be a boolean.')
        parameters = parameter_schema(action, operation=operation, catalog=catalog)
        if payload_mode is not None:
            parameters = operation_schema(operation, payload_mode=payload_mode)
        schema = _object_schema(action={'type': 'string', 'enum': [action]}, parameters=parameters)
        if allow_reconsider:
            from .tool_reconsideration import SCHEMA
            schema = {'anyOf':[schema, _object_schema(reconsider=SCHEMA)]}
        value = self._structured_json(model, messages, cancel, schema)
        if payload_mode is not None and cancel.is_set():
            return
        if allow_reconsider and isinstance(value, dict) and set(value)=={'reconsider'}:
            from .tool_reconsideration import validate
            yield '[reconsider]' + json.dumps(validate(value['reconsider']), ensure_ascii=False)
            return
        if value is not None:
            # The backend constrains the envelope; the existing host validator
            # owns every argument and enabled-action boundary before dispatch.
            value = validate_tool_call(json.dumps(value, ensure_ascii=False), [action])
            validate_operation_binding(value, operation, payload_mode=payload_mode)
            if payload_mode is not None:
                from .tool_grounding import validate_grounded_call
                validate_grounded_call(value, catalog)
            yield '[tool]' + json.dumps(value, ensure_ascii=False)

    def stream_reply(self, model, messages, cancel):
        yield from self._reply_protocol(self.stream_chat(model, _reply_messages(messages), cancel), cancel)

    def stream_reply_fast(self, model, messages, cancel):
        yield from self._reply_protocol(self.stream_chat_fast(model, _reply_messages(messages), cancel), cancel)

    def _reply_protocol(self, stream, cancel):
        from .conversation_tools import ConversationToolStream
        parser = ConversationToolStream([], allow_plain_reply=True)
        marked = False
        pending = ''
        markers = ('[tool]', '<tool_call>', '<function=')
        try:
            for chunk in stream:
                pending += parser.feed(chunk)
                if any(marker in pending for marker in markers):
                    raise LocalServiceError('The model mixed a tool request into a reply. That tool was not executed.')
                held = max((length for marker in markers for length in range(1, len(marker))
                            if pending.endswith(marker[:length])), default=0)
                text = pending[:-held] if held else pending
                pending = pending[-held:] if held else ''
                if text:
                    if not marked:
                        yield '[reply]'
                        marked = True
                    yield text
        finally:
            stream.close()
        if not cancel.is_set():
            parser.finish()
            tail = pending + parser.drain_reply_tail()
            if tail:
                if not marked:
                    yield '[reply]'
                yield tail

    def stream_route_summary(self, model, messages, cancel, actions=None, *, allow_unavailable=False):
        from .conversation_router import ROUTE_ACTIONS, route_summary_limit
        from .conversation_tools import _enabled
        names = sorted(_enabled(ROUTE_ACTIONS - {'reply'} if actions is None else actions) | {'reply'})
        if allow_unavailable:
            names.append('unavailable')
        limit = route_summary_limit()
        schema = _object_schema(request={'type': 'string', 'minLength': 1,
            **({'maxLength': limit} if limit is not None else {})},
            action={'type': 'string', 'enum': names})
        value = self._structured_json(model, messages, cancel, schema)
        if value is not None:
            yield json.dumps(value, ensure_ascii=False)

    def stream_plan(self, model, messages, cancel):
        from .reflection_grammar import IDLE_PLAN_ACTIONS
        yield from self.stream_grounded_plan(model, messages, cancel, catalog={'skills': [], 'tasks': []},
                                             actions=IDLE_PLAN_ACTIONS)

    def stream_grounded_plan(self, model, messages, cancel, *, catalog, actions=None):
        from .reflection_grammar import IDLE_PLAN_ACTIONS, grounded_idle_grammar
        from .reflection import validate_plan
        from .operation_routes import pinned_operation, pinned_payload_mode, operation_schema, validate_operation_binding
        operation = pinned_operation(actions)
        payload_mode = pinned_payload_mode(actions)
        grounded_idle_grammar(catalog, actions)  # Validate the same host action/catalog contract.
        names = sorted(IDLE_PLAN_ACTIONS if actions is None else actions)
        from .capability_registry import parameter_schema
        from .reflection_grammar import IDLE_APPRAISAL_FIELDS
        appraisal={'type':'object','properties':{k:{'type':'number','minimum':-.08,'maximum':.08} for k in IDLE_APPRAISAL_FIELDS},'additionalProperties':False}
        schema={'anyOf':[_object_schema(intent={'type':'string'},action={'type':'string','enum':[name]},
            parameters=(operation_schema(operation, payload_mode=payload_mode) if name == 'mini_task' and payload_mode
                else parameter_schema(name,operation=operation,catalog=catalog,idle=True)),appraisal=appraisal,summary={'type':'string'}) for name in names]}
        value = self._structured_json(model, messages, cancel, schema)
        if value is not None:
            value = validate_plan(value)
            validate_operation_binding(value, operation, payload_mode=payload_mode)
            if value['action'] not in names:
                raise LocalServiceError('The local model selected an unavailable planning action.')
            yield json.dumps(value, ensure_ascii=False)

    def _structured_evidence(self, model, messages, cancel, schema):
        if bounded_messages(messages, **conversation_budget(self.sampling)) != messages:
            raise LocalServiceError('The complete evidence must fit in the configured context.')
        value = self._structured_json(model, messages, cancel, schema)
        if value is not None:
            yield json.dumps(value, ensure_ascii=False)

    def stream_agenda_decision(self, model, messages, cancel, schema):
        """Text-only schema transport. No visual aliases or model-supplied permissions."""
        yield from self._structured_evidence(model, messages, cancel, schema)

    def stream_goal_assessment(self, model, messages, cancel, choices, evidence_ids):
        from .goal_review import assessment_schema
        schema = assessment_schema(choices, evidence_ids)
        yield from self._structured_evidence(model, messages, cancel, schema)

    def stream_draft_review(self, model, messages, cancel, criteria_count, passage_count):
        from .draft_goal_review import review_grammar
        review_grammar(criteria_count, passage_count)
        check = _object_schema(finding={'type': 'string', 'enum': ['met', 'gap', 'external']},
            passage={'type': 'integer', 'minimum': 1, 'maximum': passage_count}, assessment={'type': 'string'})
        schema = _object_schema(checks={'type': 'array', 'items': check, 'minItems': criteria_count, 'maxItems': criteria_count},
            verdict={'type': 'string', 'enum': ['ready', 'revise', 'blocked']}, required_change={'type': 'string'})
        yield from self._structured_evidence(model, messages, cancel, schema)

    def stream_draft_operation(self, model, messages, cancel, group_count):
        from .draft_target_edits import edit_operations
        value = self._structured_json(model, messages, cancel,
            _object_schema(operation={'type': 'string', 'enum': list(edit_operations(group_count))}))
        if value is not None:
            yield value['operation']

    def stream_draft_removals(self, model, messages, cancel, group_count):
        from .draft_target_edits import removal_grammar
        removal_grammar(group_count)
        schema = _object_schema(remove_groups={'anyOf': [{'type': 'string', 'enum': ['all']},
            {'type': 'array', 'items': {'type': 'integer', 'minimum': 1, 'maximum': group_count}, 'minItems': 1, 'maxItems': group_count}]})
        yield from self._structured_evidence(model, messages, cancel, schema)

    def stream_draft_edits(self, model, messages, cancel):
        edit = _object_schema(first={'type': 'integer', 'minimum': 1}, last={'type': 'integer', 'minimum': 1},
                              replacement={'type': 'string'})
        yield from self._structured_evidence(model, messages, cancel,
            _object_schema(edits={'type': 'array', 'items': edit, 'maxItems': 8}))

    def stream_peer_work(self, model, messages, cancel):
        from .peer_work_protocol import PARAMETERS, parse_action
        branches = [_object_schema(action={'type': 'string', 'enum': [action]}, summary={'type': 'string'},
                    parameters=_object_schema(**{name: {'type': 'string'} for name in fields}))
                    for action, fields in PARAMETERS.items()]
        raw = ''.join(self._structured_evidence(model, messages, cancel, {'oneOf': branches}))
        if not cancel.is_set():
            yield json.dumps(parse_action(raw), ensure_ascii=False)

    def _ollama_chat(self, model, messages, cancel, *, schema=None, thinking=None):
        self._active_cancel = cancel
        try:
            yield from self._ollama_request(model, messages, cancel, schema=schema, thinking=thinking)
        finally:
            self._active_cancel = None

    @compile_provider_request("schema")
    @tracked_generation
    def _ollama_request(self, model, messages, cancel, *, schema=None, thinking=None):
        from .agent_runtime import current_planning_reasoning
        self.last_metrics = {}
        if cancel.is_set():
            return
        started = time.perf_counter()
        self._validate_model(model)
        self.last_metrics["agent_metadata_seconds"] = time.perf_counter() - started
        if cancel.is_set():
            return
        planning = current_planning_reasoning()
        if thinking is None:
            thinking = self.enable_thinking if planning is None else planning
        bounded = bounded_messages(messages, **conversation_budget(self.sampling))
        if schema is not None and bounded != messages:
            raise LocalServiceError('The complete tool evidence does not fit this model context; no request was sent.')
        payload = {"model": model, "messages": bounded, "stream": True,
                   "think": thinking, "keep_alive": self.keep_alive,
                   "options": self._options()}
        if schema is not None:
            payload.update(format=schema)
            payload['options']['temperature'] = 0.
        with self._open("/api/chat", payload, cancel=cancel) as response:
            if response is None:
                return
            completed = False
            try:
                while not cancel.is_set():
                    line = response.readline(4 * 1024 * 1024 + 1)
                    if not line:
                        break
                    if len(line) > 4 * 1024 * 1024:
                        raise LocalServiceError("Local service sent an oversized response record.")
                    event = json.loads(line)
                    if event.get("error"):
                        raise LocalServiceError(str(event["error"]))
                    if event.get("remote_host") or event.get("remote_model"):
                        raise LocalServiceError("Unexpected remote inference metadata; stopped.")
                    message = event.get("message", {})
                    thinking_text = message.get('thinking')
                    if isinstance(thinking_text, str) and thinking_text:
                        self._generation_tracker.observe_reasoning(len(thinking_text), text=thinking_text)
                    if message.get("tool_calls"):
                        raise LocalServiceError("This conversation has no tool executor; a tool call was requested.")
                    text = message.get("content", "")
                    if text and not cancel.is_set():
                        self.last_metrics.setdefault("agent_first_token_seconds", time.perf_counter() - started)
                        yield text
                    if event.get("done"):
                        self._record_server_metrics(event)
                        reason = event.get("done_reason")
                        self.last_metrics['agent_finish_reason'] = reason or 'stop'
                        if reason in {"length", "max_tokens", "max_length", "token_limit"}:
                            raise self._generation_tracker.failure("Local answer reached its token limit and is incomplete.", reason, recoverable=True)
                        if reason and reason not in {"stop", "eos", "eos_token"}:
                            raise self._generation_tracker.failure(f"Local answer did not complete normally ({reason}); it is incomplete.", reason)
                        completed = True
                        break
                if not completed and not cancel.is_set():
                    raise self._generation_tracker.failure("Local chat ended before completion; the answer is incomplete.", 'incomplete_stream', recoverable=True)
            except (OSError, ValueError) as exc:
                if not cancel.is_set():
                    raise LocalServiceError(f"Local chat stream failed: {exc}") from exc
            finally:
                self.last_metrics["agent_total_seconds"] = time.perf_counter() - started


def _request_image_urls(messages):
    """Compare validated inputs in memory. No copies of pixels or URLs in diagnostics."""
    return tuple(part['image_url']['url'] for message in messages
                 if isinstance(message.get('content'), list)
                 for part in message['content'] if part.get('type') == 'image_url')


class LlamaCppClient(OllamaClient):
    """Chat with an already running local llama.cpp server using its SSE API.

    This client never launches a server or supplies a remote model identifier.
    Start llama-server with an explicit cached GGUF path; /v1/models must advertise
    the selected model. An OpenAI-compatible wire format does not use OpenAI.
    """
    service_name = "llama.cpp"

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = MODEL_TIMEOUT,
                 enable_thinking: bool = False, *, supports_images=False, api_key=None, min_p=0., **sampling):
        # Accept conventional /v1 suffix while keeping all other path/query checks.
        parsed = urlsplit(base_url.strip())
        if parsed.path in {"/v1", "/v1/"}:
            base_url = parsed._replace(path="").geturl()
        super().__init__(base_url, timeout, enable_thinking=enable_thinking, **sampling)
        if type(supports_images) is not bool or (api_key is not None and (not isinstance(api_key,str) or not re.fullmatch(r'[A-Za-z0-9_-]{32,128}',api_key))):
            raise ValueError('Invalid explicit model capabilities or local authentication.')
        self.supports_images=supports_images
        self._api_key=api_key
        # llama.cpp min-p: drop tokens below this fraction of the most likely token's probability.
        if type(min_p) not in (int, float) or not math.isfinite(min_p) or not 0 <= min_p <= 1:
            raise ValueError('min_p must be from 0 to 1.')
        self.sampling['min_p'] = float(min_p)

    def models(self) -> list[str]:
        return sorted({str(item["id"]) for item in self._json("/v1/models").get("data", [])
                       if item.get("id") and not _remote_model(item)})

    def status(self):
        return {'ready': self.model_id in self.models(), 'profile': {'model': {'sha256': ''}}}

    def close(self):
        self.cancel()

    def unload(self, model: str) -> None:
        raise LocalServiceError("The external llama.cpp server controls model residency; Ollama unload does not apply.")

    def warm(self, model: str, cancel: threading.Event, system_prompt: str | None = None) -> dict:
        # llama-server loads its explicit local GGUF at startup. Optional prefix
        # preparation uses its existing local completion endpoint, never Ollama's.
        self.last_metrics = {}
        if cancel.is_set():
            return {}
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise ValueError("The system prompt must be text.")
        messages = prefill_messages(system_prompt, self.sampling)
        started = time.perf_counter()
        if model not in self.models():
            raise LocalServiceError("Select the cached model loaded by the local llama.cpp server.")
        if cancel.is_set():
            return {}
        if messages:
            payload = {"model": model, "messages": messages, "stream": False,
                       "max_tokens": 1, "chat_template_kwargs": {"enable_thinking": False}}
            with self._open("/v1/chat/completions", payload, cancel=cancel) as response:
                if response is None:
                    return {}
                try:
                    event = json.load(response)
                except (OSError, ValueError) as exc:
                    if cancel.is_set():
                        return {}
                    raise LocalServiceError(f"Local model prefill failed: {exc}") from exc
            if cancel.is_set():
                return {}
            if not isinstance(event, dict) or event.get("error") or event.get("remote_host") or event.get("remote_model") or not event.get("choices"):
                raise LocalServiceError("Local llama.cpp system-prompt prefill failed.")
        self.last_metrics["agent_warmup_seconds"] = time.perf_counter() - started
        return dict(self.last_metrics)

    def stream_chat(self, model: str, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        yield from self._stream_chat(model,messages,cancel)

    def stream_chat_fast(self, model, messages, cancel):
        yield from self._stream_chat(model, messages, cancel, thinking=False)

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        """Constrain a public image decision without the text-only tool route.

        This stays on the multimodal chat endpoint. The server constrains the
        answer's JSON while retaining its normal reasoning channel; the caller
        must still validate every result before allowing an environment action.
        Unsupported servers fail explicitly, never silently retry unstructured.
        """
        yield from self._stream_structured_response(model, messages, cancel, response_schema, visual=True)

    def _structured_json(self, model, messages, cancel, schema, *, visual=False, thinking=None):
        """Use this provider's schema transport, never the inherited Ollama route."""
        raw = ''.join(self._stream_structured_response(model, messages, cancel, schema,
                                                       visual=visual, thinking=thinking))
        if cancel.is_set():
            return None
        try:
            from .reflection import _unique_object
            return json.loads(raw, object_pairs_hook=_unique_object,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON number')))
        except ValueError as exc:
            raise LocalServiceError('The local model returned incomplete structured data.') from exc

    def _stream_structured_response(self, model, messages, cancel, response_schema, *, visual=False, thinking=None):
        """Share schema validation without requiring images for text corrections."""
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError
        from .agent_runtime import current_planning_reasoning
        from .local_schema_refs import validate_local_schema_refs
        if cancel.is_set():
            return
        if visual and not self.supports_images:
            raise LocalServiceError('Structured visual decisions require an explicit local vision capability.',
                                    failure_kind='configuration')
        try:
            schema = json.loads(json.dumps(response_schema, allow_nan=False))
            if not isinstance(schema, dict):
                raise ValueError('The response schema must be an object.')
            validate_local_schema_refs(schema)
            Draft202012Validator.check_schema(schema)
        except (TypeError, ValueError, RecursionError, SchemaError) as exc:
            raise LocalServiceError('Invalid self-contained visual response schema.', failure_kind='configuration') from exc
        visible = [{'role': row.get('role'), 'content': row.get('content', '')} for row in messages]
        if bounded_messages(messages, **conversation_budget(self.sampling), allow_images=visual) != visible:
            raise LocalServiceError('The complete visual decision must fit in the configured context.', failure_kind='context')
        planning = current_planning_reasoning()
        if thinking is None:
            thinking = self.enable_thinking if planning is None else planning
        self._active_cancel = cancel
        try:
            yield from self._llama_request(model, messages, cancel, thinking=thinking,
                                          response_schema=schema)
        finally:
            self._active_cancel = None

    def stream_route(self, model: str, messages: list[dict], cancel: threading.Event, actions=None) -> Iterator[str]:
        """Use the same host-owned action shortlist as the native client."""
        from .conversation_router import route_grammar
        previous = getattr(self, '_reasoning_budget_scope', None)
        self._reasoning_budget_scope = 'route'
        try:
            yield from self._stream_chat(model, messages, cancel, grammar=route_grammar(actions))
        finally:
            self._reasoning_budget_scope = previous

    def stream_tool(self, model: str, messages: list[dict], cancel: threading.Event, action: str, *, catalog=None, operation=None, payload_mode=None, allow_reconsider=False) -> Iterator[str]:
        from .conversation_grammar import selected_tool_grammar
        # This builder validates the action/catalog; no model-supplied grammar.
        grammar = selected_tool_grammar(action, catalog=catalog, operation=operation,
                                        payload_mode=payload_mode, allow_reconsider=allow_reconsider)
        stream = self._stream_chat(model, messages, cancel, grammar=grammar)
        if payload_mode is None:
            yield from stream
            return
        # GBNF constrains the outer tool envelope. Embedded JSON remains a
        # string on the wire, so validate its canonical mode before emission.
        from .conversation_tools import ConversationToolStream
        from .operation_routes import validate_operation_binding
        from .tool_grounding import validate_grounded_call
        from .tool_reconsideration import SelectionReconsideration
        parser = ConversationToolStream([action], allow_plain_reply=False, allow_reconsider=allow_reconsider)
        chunks = []
        try:
            for chunk in stream:
                if cancel.is_set():
                    return
                parser.feed(chunk)
                chunks.append(chunk)
            if cancel.is_set():
                return
            try:
                call = parser.finish()
            except SelectionReconsideration:
                # The existing parser validated this explicitly permitted
                # alternative. Preserve its envelope for the controller.
                yield ''.join(chunks)
                return
            if call is None:
                raise LocalServiceError('The selected payload mode requires a tool call.')
            validate_operation_binding(call, operation, payload_mode=payload_mode)
            validate_grounded_call(call, catalog)
            yield ''.join(chunks)
        finally:
            close = getattr(stream, 'close', None)
            if callable(close):
                close()

    def stream_route_summary(self, model, messages, cancel, actions=None, *, allow_unavailable=False):
        from .conversation_router import route_summary_grammar
        previous = getattr(self, '_reasoning_budget_scope', None)
        self._reasoning_budget_scope = 'route'
        try:
            yield from self._stream_chat(model, messages, cancel,
                grammar=route_summary_grammar(actions, allow_unavailable=allow_unavailable))
        finally:
            self._reasoning_budget_scope = previous

    def stream_requirements(self, model, messages, cancel, actions, *, quotes_only=False):
        from .task_requirements import goal_quotes_grammar, requirements_grammar
        if type(quotes_only) is not bool:
            raise ValueError('quotes_only must be a boolean.')
        grammar = goal_quotes_grammar() if quotes_only else requirements_grammar(actions)
        yield from self._stream_chat(model, messages, cancel, grammar=grammar)

    def stream_reply(self, model: str, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        messages = _reply_messages(messages)
        if not self.enable_thinking:
            from .conversation_grammar import REPLY_GRAMMAR
            yield from self._reply_protocol(self._stream_chat(model, messages, cancel, grammar=REPLY_GRAMMAR,
                                                              allow_reply_images=True), cancel)
            return
        # The SSE parser keeps reasoning_content private. The common reply
        # adapter rejects an embedded tool envelope before it reaches speech.
        yield from self._reply_protocol(self.stream_chat(model, messages, cancel), cancel)

    def stream_reply_fast(self, model, messages, cancel):
        from .conversation_grammar import REPLY_GRAMMAR
        yield from self._reply_protocol(self._stream_chat(model, _reply_messages(messages), cancel,
            grammar=REPLY_GRAMMAR, allow_reply_images=True, thinking=False), cancel)

    def stream_plan(self, model: str, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        yield from self._stream_chat(model,messages,cancel,idle_plan=True)

    def stream_grounded_plan(self, model, messages, cancel, *, catalog, actions=None):
        from .reflection_grammar import grounded_idle_grammar
        yield from self._stream_chat(model, messages, cancel, idle_plan=True,
                                    grammar=grounded_idle_grammar(catalog, actions))

    def _complete_evidence(self, model, messages, cancel, grammar):
        if bounded_messages(messages, **conversation_budget(self.sampling)) != messages:
            raise LocalServiceError('The complete evidence must fit in the configured context.')
        yield from self._stream_chat(model, messages, cancel, grammar=grammar)

    def stream_peer_work(self, model, messages, cancel):
        from .peer_work_protocol import work_grammar
        yield from self._complete_evidence(model, messages, cancel, work_grammar())

    def stream_draft_review(self, model, messages, cancel, criteria_count, passage_count):
        from .draft_goal_review import review_grammar
        yield from self._complete_evidence(model, messages, cancel, review_grammar(criteria_count, passage_count))

    def stream_draft_operation(self, model, messages, cancel, group_count):
        from .draft_target_edits import operation_grammar
        yield from self._complete_evidence(model, messages, cancel, operation_grammar(group_count))

    def stream_draft_removals(self, model, messages, cancel, group_count):
        from .draft_target_edits import removal_grammar
        yield from self._complete_evidence(model, messages, cancel, removal_grammar(group_count))

    def stream_draft_edits(self, model, messages, cancel):
        from .draft_target_edits import edit_grammar
        yield from self._complete_evidence(model, messages, cancel, edit_grammar())

    def stream_goal_assessment(self, model, messages, cancel, choices, evidence_ids):
        from .goal_review import grammar
        yield from self._complete_evidence(model, messages, cancel, grammar(choices, evidence_ids))

    def _completion_request(self, payload, cancel):
        return "/v1/chat/completions", payload

    def _completion_event(self, event, path):
        return event

    def _stream_chat(self, model: str, messages: list[dict], cancel: threading.Event, *, idle_plan=False, grammar=None, allow_reply_images=False, thinking=None) -> Iterator[str]:
        from .agent_runtime import current_planning_reasoning
        self._active_cancel = cancel
        try:
            planning = current_planning_reasoning()
            think_before_action = (self.enable_thinking if planning is None else planning) if thinking is None else thinking
            if think_before_action and (idle_plan or grammar) and not allow_reply_images:
                # Seek a short recommendation first. Its text has no action authority.
                # The second pass uses the same evidence and the host's exact grammar.
                brief = {'role': 'user', 'content': 'Summarize the next useful action and its supporting evidence in one short sentence. This is a recommendation only.'}
                analysis_request = [*messages, brief]
                if bounded_messages(analysis_request, **conversation_budget(self.sampling)) == analysis_request:
                    prior_progress = getattr(self, 'generation_progress_context', None)
                    self.generation_progress_context = dict(prior_progress or {}, generation_pass='advisory')
                    try:
                        note = ''.join(self._stream_chat(model, analysis_request, cancel, thinking=True))[:640]
                    except LocalServiceError as exc:
                        if 'token limit' not in str(exc):
                            raise
                        # A failed advisory pass supplies no evidence.
                        # The constrained decision still gets its own turn.
                        note = ''
                    finally:
                        self.generation_progress_context = prior_progress
                    informed = [*messages, {'role': 'assistant', 'content': note},
                                {'role': 'user', 'content': 'Return the originally requested action format using the evidence above.'}]
                    if note and bounded_messages(informed, **conversation_budget(self.sampling)) == informed:
                        messages = informed
            self._active_cancel = cancel
            yield from self._llama_request(model, messages, cancel, idle_plan=idle_plan,
                                          grammar=grammar, allow_reply_images=allow_reply_images,
                                          thinking=thinking)
        finally:
            self._active_cancel = None

    @compile_provider_request("response_schema")
    @tracked_generation
    def _llama_request(self, model, messages, cancel, *, idle_plan=False, grammar=None, allow_reply_images=False, thinking=None, response_schema=None):
        self.last_metrics = {}
        if cancel.is_set():
            return
        started = time.perf_counter()
        if model not in self.models():
            raise LocalServiceError("Select the cached model loaded by the local llama.cpp server.")
        self.last_metrics["agent_metadata_seconds"] = time.perf_counter() - started
        if cancel.is_set():
            return
        if thinking is None:
            thinking = self.enable_thinking
        payload = {"model": model, "messages": bounded_messages(messages, **conversation_budget(self.sampling), allow_images=self.supports_images and not idle_plan and (grammar is None or allow_reply_images)), "stream": True,
                   **{key: self.sampling[key] for key in ("temperature", "top_p", "top_k", "max_tokens")},
                   "min_p": self.sampling.get("min_p", 0.),
                   "chat_template_kwargs": {"enable_thinking": thinking}}
        payload['seed']=0
        payload['stream_options']={'include_usage':True}
        if not self.sampling['max_tokens']:
            payload.pop('max_tokens')
        if thinking and grammar is None and not idle_plan and self.sampling['max_tokens']:
            # Leave part of the configured generation budget for a visible answer.
            # This spelling works on the pinned Windows build and newer servers.
            payload['thinking_budget_tokens'] = self.sampling['max_tokens'] * 3 // 4
        if idle_plan and grammar is None:
            from .reflection_grammar import IDLE_PLAN_GRAMMAR
            grammar = IDLE_PLAN_GRAMMAR
        if grammar is not None:
            payload.update(grammar=grammar,temperature=0.,chat_template_kwargs={'enable_thinking':False})
        if response_schema is not None:
            if grammar is not None or idle_plan:
                raise LocalServiceError('Visual response schemas cannot be combined with text-only tool grammars.')
            # llama.cpp reads json_schema.schema for this type; a top-level
            # schema is silently treated as an empty, unconstrained schema.
            payload['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'pandora_response', 'strict': True, 'schema': response_schema}}
            self.last_metrics['agent_response_format'] = 'json_schema'
        self.last_metrics['agent_submitted_text_characters'] = sum(
            len(m['content']) if isinstance(m.get('content'), str) else
            sum(len(p.get('text', '')) for p in m.get('content', []) if isinstance(p, dict) and p.get('type') == 'text')
            for m in payload['messages'])
        expected_images = _request_image_urls(payload['messages']) if self.supports_images else ()
        template_started = time.perf_counter()
        path, payload = self._completion_request(payload, cancel)
        self.last_metrics['agent_template_seconds'] = time.perf_counter() - template_started
        tracker = getattr(self, '_generation_tracker', None)
        if tracker is not None:
            tracker.request_controls(payload)
        if cancel.is_set():
            return
        if expected_images:
            # A provider may rewrite the system prompt for its output schema.
            # Never send a decision with silently changed or reordered frames.
            intact = expected_images == _request_image_urls(payload.get('messages', ()))
            self.last_metrics.update(agent_request_image_count=len(expected_images),
                                     agent_request_images_intact=intact)
            if not intact:
                raise LocalServiceError('The provider template changed the visual inputs before submission.',
                                        failure_kind='configuration')
        with self._open(path, payload, cancel=cancel) as response:
            if response is None:
                return
            completed = False
            saw_finish = False
            event_lines = []
            pending_failure = None

            def parse_event(data):
                nonlocal completed, saw_finish, pending_failure
                if data.strip() == "[DONE]":
                    completed = True
                    return ""
                event = json.loads(data)
                self.last_metrics.setdefault('agent_first_server_event_seconds', time.perf_counter() - started)
                if event.get("error"):
                    raise LocalServiceError(str(event["error"]))
                if event.get("remote_host") or event.get("remote_model"):
                    raise LocalServiceError("Unexpected remote inference metadata; stopped.")
                event = self._completion_event(event, path)
                usage=event.get('usage') or {}
                for source,target in (('prompt_tokens','agent_prompt_tokens'),('completion_tokens','agent_output_tokens')):
                    value=usage.get(source)
                    if type(value) is int and value>=0:self.last_metrics[target]=value
                timings=event.get('timings') or {}
                for source,target in (('cache_n','agent_reused_prefix_tokens'),('prompt_n','agent_processed_prompt_tokens'),
                                      ('draft_n','agent_draft_tokens'),('draft_n_accepted','agent_accepted_draft_tokens')):
                    value=timings.get(source)
                    if type(value) is int and value>=0:self.last_metrics[target]=value
                for source,target in (('predicted_per_second','agent_tokens_per_second'),('predicted_ms','agent_generation_seconds'),('prompt_ms','agent_prompt_eval_seconds'),
                                      ('prompt_per_second','agent_prompt_tokens_per_second')):
                    value=timings.get(source)
                    if type(value) in (int,float) and math.isfinite(value) and value>=0:self.last_metrics[target]=value/(1000 if source.endswith('_ms') else 1)
                content = []
                for choice in event.get("choices", []):
                    if choice.get("index", 0) != 0:
                        continue
                    reason = choice.get("finish_reason")
                    delta = choice.get("delta", {})
                    reasoning_text = delta.get('reasoning_content') or delta.get('reasoning')
                    if isinstance(reasoning_text, str) and reasoning_text:
                        self._generation_tracker.observe_reasoning(len(reasoning_text), text=reasoning_text)
                    if reason and pending_failure is None:
                        self.last_metrics['agent_finish_reason'] = reason
                    if reason in {"length", "max_tokens", "max_length", "token_limit"}:
                        # A final SSE event may contain both its last delta and
                        # the length stop. Preserve that outward text too.
                        if not delta.get('tool_calls'):
                            self._generation_tracker.accept(delta.get('content'))
                        pending_failure = ("Local answer reached its token limit and is incomplete.", reason, True)
                        saw_finish = True
                        continue
                    if reason and reason not in {"stop", "eos", "eos_token"}:
                        if not delta.get('tool_calls'):
                            self._generation_tracker.accept(delta.get('content'))
                        pending_failure = (f"Local answer did not complete normally ({reason}); it is incomplete.", reason, False)
                        saw_finish = True
                        continue
                    if reason:
                        saw_finish = True
                    if delta.get("tool_calls"):
                        raise LocalServiceError("This conversation has no tool executor; a tool call was requested.")
                    text = delta.get("content")
                    if isinstance(text, str) and pending_failure is None:
                        content.append(text)
                return "".join(content)

            try:
                while not cancel.is_set() and not completed:
                    line = response.readline(4 * 1024 * 1024 + 1)
                    if not line:
                        if event_lines:
                            text = parse_event("\n".join(event_lines))
                            if text and not cancel.is_set():
                                self.last_metrics.setdefault("agent_first_token_seconds", time.perf_counter() - started)
                                yield text
                        break
                    if len(line) > 4 * 1024 * 1024:
                        raise LocalServiceError("Local service sent an oversized SSE line.")
                    decoded = line.decode("utf-8").rstrip("\r\n")
                    if not decoded:
                        if event_lines:
                            text = parse_event("\n".join(event_lines))
                            event_lines.clear()
                            if text and not cancel.is_set():
                                self.last_metrics.setdefault("agent_first_token_seconds", time.perf_counter() - started)
                                yield text
                    elif decoded.startswith("data:"):
                        event_lines.append(decoded[5:].lstrip(" "))
                        if sum(map(len, event_lines)) > 4 * 1024 * 1024:
                            raise LocalServiceError("Local service sent an oversized SSE event.")
                    # SSE comments, event IDs, and retry hints carry no assistant text.
                if pending_failure is not None and not cancel.is_set():
                    message, reason, recoverable = pending_failure
                    raise self._generation_tracker.failure(message, reason, recoverable=recoverable)
                if not (completed or saw_finish) and not cancel.is_set():
                    raise self._generation_tracker.failure("Local chat ended before completion; the answer is incomplete.", 'incomplete_stream', recoverable=True)
            except (OSError, ValueError) as exc:
                if not cancel.is_set():
                    raise LocalServiceError(f"Local chat stream failed: {exc}") from exc
            finally:
                self.last_metrics["agent_total_seconds"] = time.perf_counter() - started


def prefill_messages(system_prompt, sampling):
    if not system_prompt:
        return []
    # Modern Jinja templates require a user turn. This private request primes
    # the unchanged system prefix and neither turn is saved to chat history.
    return bounded_messages([{"role": "system", "content": system_prompt},
                             {"role": "user", "content": "Ready?"}],
                            **conversation_budget(sampling | {"max_tokens": 1}))


def conversation_budget(settings: dict) -> dict:
    """Scale retained history with context while reserving generated output.

    Character counts are conservative preliminary bounds, not tokenization.
    Native decoding still checks its exact token count before yielding output.
    Accept GUI settings or a client's validated sampler dictionary.
    """
    context = settings.get('agent_context', settings.get('context_size', 16384))
    output = settings.get('agent_max_tokens', settings.get('max_tokens', 512))
    if type(context) is not int or not 512 <= context <= MAX_CONTEXT:
        raise LocalServiceError(f'Context window must contain 512 to {MAX_CONTEXT} tokens.', failure_kind='configuration')
    if type(output) is not int or output < 0:
        raise LocalServiceError('The generated-token budget must be nonnegative; zero uses available context.',
                                failure_kind='configuration')
    # Reserve room before paging input. This does not cap generation.
    max_chars = estimated_input_chars(context, output)
    if max_chars < 128 * 3:
        raise LocalServiceError('Increase the context window or reduce maximum generated tokens to leave room for the request.',
                                failure_kind='context')
    return {'max_chars': max_chars,
            'max_turns': max(12, min(384, (context // 4096) * 12))}


def bounded_messages(messages: list[dict], max_chars: int = 16000, max_turns: int = 12, *, allow_images=False, preserve_cache_boundary=False, preserve_tool_metadata=False) -> list[dict]:
    """Keep the system instruction and the newest complete messages within a limit."""
    if max_chars <= 0 or max_turns <= 0:
        raise ValueError("History limits must be positive.")
    valid=[];costs={};image_count=0
    for m in messages:
        if m.get('role') not in {'system','user','assistant'}:continue
        content=m.get('content','')
        if isinstance(content,list):
            if not allow_images or m['role']!='user':raise LocalServiceError('This model/message role does not permit image input.')
            from .vision_messages import validate_content, MAX_IMAGES, MultimodalTextBudgetError
            try:content,cost,images,_=validate_content(content, max_text_chars=max_chars)
            except MultimodalTextBudgetError as exc:raise LocalServiceError(str(exc), failure_kind='context') from exc
            except ValueError as exc:raise LocalServiceError(str(exc)) from exc
            image_count+=images
            if image_count>MAX_IMAGES:raise LocalServiceError('The conversation exceeds its image count limit.')
        else:content=str(content);cost=len(content)
        row={'role':m['role'],'content':content}
        # Local native optimization metadata; never becomes model text or an
        # HTTP-provider field. Only the actual boolean opts into this boundary.
        if preserve_cache_boundary and m.get('cache_boundary') is True:
            row['cache_boundary'] = True
        # Retain host-only evidence when rebuilding an in-process conversation.
        # Provider-facing callers use the default False, so this never becomes
        # an HTTP field or native model text. Never infer metadata from content.
        if preserve_tool_metadata:
            from copy import deepcopy
            if m.get('_request_anchor') is True:
                row['_request_anchor'] = True
            if isinstance(m.get('_tool_receipt'), dict):
                row['_tool_receipt'] = deepcopy(m['_tool_receipt'])
            if isinstance(m.get('_observed_record_ids'), list):
                row['_observed_record_ids'] = deepcopy(m['_observed_record_ids'])
        valid.append(row);costs[id(row)]=cost
    system = next((m for m in valid if m["role"] == "system"), None)
    if system and len(system["content"]) > max_chars:
        raise LocalServiceError(f"The complete system prompt exceeds the local context character budget ({max_chars}). Shorten it or configure a larger model context and history budget; it was not truncated.", failure_kind='context')
    budget = max_chars - (len(system["content"]) if system else 0)
    chosen = []
    for message in reversed([m for m in valid if m["role"] != "system"][-max_turns:]):
        if costs[id(message)] > budget:
            if not chosen and budget > 0:
                raise LocalServiceError(f"The current request and complete system prompt exceed the local context character budget ({max_chars}). Shorten them or configure a larger model context and history budget; they were not truncated.", failure_kind='context')
            if not chosen:
                raise LocalServiceError("The complete system prompt leaves no room for the current request in the local model context. Shorten it or configure a larger context; the request was not truncated.", failure_kind='context')
            break
        chosen.append(message)
        budget -= costs[id(message)]
    chosen.reverse()
    while len(chosen) > 1 and chosen[0]["role"] == "assistant":
        chosen.pop(0)
    return ([system] if system else []) + chosen


def build_messages(persona: str, history: list[dict], user_text: str) -> list[dict]:
    system = ("You are a helpful local voice assistant. Answer clearly and briefly for spoken conversation. "
              "Keep factual claims accurate and express uncertainty when needed. "
              "The following is a fictional performance style, not a claim to be a real person: " + persona)
    return bounded_messages([{"role": "system", "content": system}, *history,
                             {"role": "user", "content": user_text}])


class SentenceChunker:
    """Buffer generated text into useful speech segments without losing characters."""
    def __init__(self, min_chars: int = 80, max_chars: int = 160, first_min_chars: int = 12,
                 first_max_chars: int = 80, later_clause_pauses: bool = False):
        if not 0 < first_min_chars <= min_chars <= max_chars:
            raise ValueError("Invalid sentence buffer sizes.")
        self.min_chars, self.max_chars = min_chars, max_chars
        self.first_min_chars = first_min_chars
        self.first_max_chars = min(first_max_chars, max_chars)
        self.later_clause_pauses = later_clause_pauses
        if not first_min_chars <= self.first_max_chars:
            raise ValueError("Invalid first sentence buffer size.")
        self._emitted = False
        self.buffer = ""

    def _sentence_boundary(self, match) -> bool:
        if match.group("punct") != ".":
            return True
        prefix = self.buffer[:match.start() + 1]
        # Titles, initials, and dotted abbreviations are not sentence boundaries.
        # Be conservative with an address such as 'User.' in a partial stream.
        if re.search(r"\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc)\.$", prefix, re.IGNORECASE):
            return False
        return not re.search(r"(?:\b[A-Z]\.|(?:\b[A-Za-z]\.){2,})$", prefix)

    def feed(self, text: str) -> list[str]:
        self.buffer += text
        chunks = []
        while self.buffer:
            cut = None
            minimum = self.min_chars if self._emitted else self.first_min_chars
            maximum = self.max_chars if self._emitted else self.first_max_chars
            # Require whitespace after punctuation, so decimal points and tokens are not split.
            for match in re.finditer(r'(?P<punct>[.!?])[\"\u201d\u2019\)]?\s+|(?P<clause>[,;:])\s+|\n+', self.buffer):
                if match.group("clause"):
                    # A short first natural pause can start speech earlier. Wait
                    # for the next character so numeric groups like '12, 345'
                    # are never mistaken for a clause boundary mid-stream.
                    if (self._emitted and not self.later_clause_pauses) or match.end() < max(24, minimum) or match.end() == len(self.buffer):
                        continue
                    if self.buffer[match.start() - 1:match.start()].isdigit() and self.buffer[match.end()].isdigit():
                        continue
                if minimum <= match.end() <= maximum and self._sentence_boundary(match):
                    cut = match.end()
                    break
            if cut is None and len(self.buffer) > maximum:
                cut = self.buffer.rfind(" ", minimum, maximum)
                # Do not leave an honorific on one side and its name on the other.
                while cut >= minimum and (
                    re.search(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr)\.?$", self.buffer[:cut], re.IGNORECASE)
                    or (re.search(r"\d,$", self.buffer[:cut]) and self.buffer[cut + 1:cut + 2].isdigit())
                ):
                    cut = self.buffer.rfind(" ", minimum, cut)
                cut = cut + 1 if cut >= minimum else maximum
            if cut is None:
                break
            part, self.buffer = self.buffer[:cut], self.buffer[cut:]
            if part.strip():
                chunks.append(part)
                self._emitted = True
        return chunks

    def flush(self) -> list[str]:
        remaining, self.buffer = self.buffer, ""
        return [remaining] if remaining.strip() else []

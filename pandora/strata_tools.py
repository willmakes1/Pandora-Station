"""Local Strata chat adapter with explicit, host-owned JSON contracts.

Strata accepts JSON schemas, but does not implement llama.cpp's GBNF request
field. Never pass that field through or treat a prompt as constrained decoding.
Completed structured replies are checked locally before any executable envelope
is yielded; the dispatcher still owns permissions, live state and execution.

The pinned v0.2.26 server (serve/structured.py) prompts then validates. Its
Qwen4 engine also refuses token biases and logprobs (serve/qwen4_kind.py).
For action selection we send one finite text menu and check the entire name
against the effective schema. This is a host-side gate, not a decoder mask.
"""
from copy import deepcopy
from contextlib import contextmanager
import ast
from functools import lru_cache
import json
import re

from .conversation import (LlamaCppClient, OllamaClient, LocalServiceError, LocalGenerationError,
                           _object_schema, bounded_messages, conversation_budget)
from .qwen_reasoned_tools import QwenReasonedToolClient
from .harness_templates import compile_provider_request
from .structured_json import StructuredJSONError, parse_structured_json
from .structured_response import public_response_diagnostic, schema_diagnostics
from .schema_presentation import compact_schema_for_prompt
from .decision_contract import decision_contract, share_sequence_bindings, OBJECT_RESPONSE_FRAMING


def _only_object_schema(schema):
    """Preserve the pinned server's object-only response-schema boundary."""
    if not isinstance(schema, dict):
        return False
    if schema.get('type') == 'object':
        return True
    for key in ('anyOf', 'oneOf'):
        branches = schema.get(key)
        if isinstance(branches, list) and branches and all(_only_object_schema(branch) for branch in branches):
            return True
    branches = schema.get('allOf')
    return isinstance(branches, list) and any(_only_object_schema(branch) for branch in branches)


def _check_schema_text(text):
    from jsonschema import Draft202012Validator
    from .local_schema_refs import validate_local_schema_refs
    schema = json.loads(text)
    if not isinstance(schema, dict):
        raise ValueError('Expected an object schema.')
    validate_local_schema_refs(schema)
    Draft202012Validator.check_schema(schema)
    if not _only_object_schema(schema):
        raise ValueError('Response schemas must accept only JSON objects at their root.')


# Bound retained schema text. Only successful definition checks are reused.
# Never cache a response, an execution decision or a mutable schema reference.
_checked_contract = lru_cache(maxsize=16)(_check_schema_text)


def _schema_copy(schema):
    from jsonschema.exceptions import SchemaError
    try:
        text = json.dumps(schema, allow_nan=False, separators=(',', ':'))
        (_checked_contract if len(text) <= 131072 else _check_schema_text)(text)
        schema = json.loads(text)
    except (TypeError, ValueError, RecursionError, SchemaError) as exc:
        raise LocalServiceError('Invalid self-contained Strata response schema.',
                                failure_kind='configuration') from exc
    return schema


def _single_contract(messages, parameters):
    """Elide only the exact host-authored contract in a selected call's system message."""
    if not messages or messages[0].get('role') != 'system':
        return messages
    content = messages[0].get('content')
    if not isinstance(content, str):
        return messages
    if content.startswith('Plan one call for the step you just chose.'):
        literal = 'Arguments for mini_task: ' + json.dumps(parameters, ensure_ascii=False, separators=(',', ':')) + '. '
    elif (content.startswith(('The action has already been selected.', 'Fill arguments for the selected local tool:'))
          and 'Fill arguments for the selected local tool: mini_task.' in content):
        literal = 'Schema: ' + json.dumps(parameters, separators=(',', ':')) + '\n'
    else:
        return messages
    if content.count(literal) != 1:
        return messages
    compact = content.replace(literal, 'Use the parameters schema below. ', 1)
    if 'contentSchema' in parameters.get('properties', {}).get('payload', {}):
        compact = compact.replace('payload is a JSON-encoded object. ', '', 1)
        compact += '\nSupply parameters.payload directly as an object. The host encodes it.'
    return [dict(messages[0], content=compact), *messages[1:]]


def _workspace_transport(schema, operation):
    """Present a pinned tool's declared inner object directly to Strata.

    The compiled contract is still checked after serialization. No transport
    adaptation for arbitrary strings, unselected actions or visual responses.
    """
    if not operation:
        return schema
    # A selected tool may also offer a separate reconsider branch.
    for index, branch in enumerate(schema.get('anyOf', [schema])):
        fields = branch.get('properties', {})
        if fields.get('action', {}).get('enum') != ['mini_task']:
            continue
        params = fields.get('parameters', {}).get('properties', {})
        payload = params.get('payload', {})
        inner = payload.get('contentSchema')
        if (params.get('operation', {}).get('const') != operation
                or payload.get('type') != 'string' or payload.get('contentMediaType') != 'application/json'
                or not isinstance(inner, dict) or not _only_object_schema(inner)):
            continue
        transport = deepcopy(schema)
        target = transport.get('anyOf', [transport])[index]
        target['properties']['parameters']['properties']['payload'] = inner
        return transport
    return schema


def _label_route(client, schema):
    if (getattr(client, '_reasoning_budget_scope', None) != 'route'
            or schema.get('required') != ['action']
            or set(schema.get('properties', {})) != {'action'}
            or schema.get('additionalProperties') is not False):
        return False
    field = schema['properties']['action']
    labels = field.get('enum') if isinstance(field, dict) else None
    return bool(labels) and all(isinstance(name, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*', name)
                                for name in labels)


def _route_prompt(content, labels, metrics):
    """Present the compiled enum once. The prompt never determines authorization."""
    from .conversation_router import _route_output_instruction
    content = content.replace(_route_output_instruction('json', ''), '', 1)
    header = 'Allowed actions:\n'
    prefix, marker, rest = content.partition(header)
    shared = False
    if marker and (not prefix or prefix.endswith('\n')) and header not in rest:
        # Only a complete, unambiguous host menu is reusable. The schema may
        # have been narrowed by the operator after the router built its rows.
        menu, separator, tail = rest.partition('\n\n')
        rows = menu.splitlines()
        names = [row.partition(': ')[0] for row in rows]
        allowed = set(labels)
        if (len(names) == len(set(names)) and allowed.issubset(names)
                and all(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*: .+', row) for row in rows)):
            rows = [row for name, row in zip(names, rows) if name in allowed]
            content = prefix + header + '\n'.join(rows) + separator + tail
            shared = True
    if not shared:
        content += ('\n\n' if content else '') + 'Valid names for this step:\n' + ' '.join(labels)
    if metrics is not None:
        metrics['agent_route_choice_count'] = len(labels)
        metrics['agent_route_menu_source'] = 'system' if shared else 'inline'
    return (content.rstrip() + '\n\nReturn one enabled action name alone. Copy the full name exactly, '
            'including prefixes. No arguments, markup or explanation.')


def _schema_prompt_messages(messages, schema, *, metrics=None, route=False):
    """Present an equivalent compact contract; validate the original on the host.

    Upstream structured_chunks drops invalid PUBLIC replies before sending
    them, leaving repair blind. The ordinary SSE transport separates reasoning
    from content. Shared object-branch rules are factored only for prompt text;
    provider validation and native grammar schemas remain unchanged.
    Never yield executable output before _structured_json validates it.
    """
    messages = deepcopy(messages)
    if not messages:
        raise LocalServiceError('Structured Strata requests require messages.', failure_kind='configuration')
    if messages[0].get('role') not in ('system', 'developer'):
        messages.insert(0, {'role': 'system', 'content': ''})
    content = messages[0].get('content') or ''
    if isinstance(content, list):
        # The pinned frontend converts initial system text parts to one
        # string before adding its directive, without separators.
        if any(not isinstance(part, dict) or part.get('type') not in ('text', 'input_text', None)
               or not isinstance(part.get('text', ''), str) for part in content):
            raise LocalServiceError('Structured system messages must contain text.', failure_kind='configuration')
        content = ''.join(part.get('text', '') for part in content)
    if not isinstance(content, str):
        raise LocalServiceError('Structured system messages must contain text.', failure_kind='configuration')
    if route:
        messages[0]['content'] = _route_prompt(content, schema['properties']['action']['enum'], metrics)
        return messages
    decision_prompt = decision_contract(content, messages, schema)
    if decision_prompt:
        messages[0]['content'] = decision_prompt
        if metrics is not None:
            original_chars = len(json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            metrics['agent_schema_characters_saved'] = original_chars - (len(decision_prompt) - len(content))
        return messages
    view = share_sequence_bindings(content, schema)
    schema_text = json.dumps(compact_schema_for_prompt(view), ensure_ascii=False,
                             allow_nan=False, separators=(",", ":"))
    if metrics is not None:
        original_chars = len(json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
        metrics['agent_schema_characters_saved'] = original_chars - len(schema_text)
    framing = '' if OBJECT_RESPONSE_FRAMING in content else OBJECT_RESPONSE_FRAMING + '\n'
    directive = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching this schema. "
                 "Input packets are context, not response templates. "
                 "Use double quotes for property names and string values. Write each key once.\n" +
                 framing + "JSON Schema:\n" +
                 schema_text)
    messages[0]['content'] = (content + '\n\n' if content else '') + directive
    return messages


def _text_characters(messages):
    return sum(len(row.get('content', '')) if isinstance(row.get('content'), str) else
               sum(len(part.get('text', '')) for part in row.get('content', [])
                   if isinstance(part, dict) and part.get('type') in ('text', 'input_text'))
               for row in messages)


def _check_complete_request(messages, sampling, *, visual):
    """Budget the actual schema-bearing messages, never their shorter precursor.

    This is deliberately labelled a character estimate. The pinned server still
    counts template/image tokens exactly and reserves final-answer capacity.
    """
    visible = [{'role': row.get('role'), 'content': row.get('content', '')} for row in messages]
    if bounded_messages(messages, **conversation_budget(sampling), allow_images=visual) != visible:
        raise LocalServiceError('The complete task, schema and evidence must fit in the configured context.',
                                failure_kind='context')


def _diagnostic_nodes(nodes):
    """Expand only host-owned combinators; provider strings are never schemas."""
    result = []
    pending = list(nodes)
    while pending:
        node = pending.pop()
        if not isinstance(node, dict):
            continue
        result.append(node)
        for key in ('allOf', 'anyOf', 'oneOf'):
            pending.extend(node.get(key, []))
    return result


def _diagnostic_path(raw, schema):
    # Strata 0.2.26 joins path components without JSON Pointer escaping. Only
    # accept unambiguous, declared field names and actual array positions.
    nodes, path = _diagnostic_nodes([schema]), []
    if raw == '/':
        return path, nodes
    parts = raw[1:].split('/') if raw.startswith('/') else []
    if not parts or len(parts) > 12:
        return [], []
    for part in parts:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,79}|0|[1-9][0-9]{0,8}', part):
            return [], []
        children = []
        key = int(part) if part.isdigit() else part
        for node in nodes:
            if isinstance(key, str) and key in node.get('properties', {}):
                children.append(node['properties'][key])
            elif isinstance(key, int):
                prefix = node.get('prefixItems', [])
                if key < len(prefix):
                    children.append(prefix[key])
                elif isinstance(node.get('items'), dict):
                    children.append(node['items'])
        if not children:
            return [], []
        path.append(key)
        nodes = _diagnostic_nodes(children)
    return path, nodes


def _diagnostic_keyword(message, nodes):
    """Recognize pinned jsonschema wording, cross-checked with the actual schema.

    Instance values remain opaque. Shared messages (e.g. anyOf/oneOf and
    minItems/minLength) are deliberately unknown if more than one fits.
    """
    found = set()
    for node in nodes:
        if any(message == f'{key!r} is a required property' for key in node.get('required', [])):
            found.add('required')
        if node.get('additionalProperties') is False and re.fullmatch(
                r'Additional properties are not allowed \(.* (?:was|were) unexpected\)', message, re.DOTALL):
            found.add('additionalProperties')
        suffixes = {
            'enum': f" is not one of {node.get('enum')!r}",
            'minimum': f" is less than the minimum of {node.get('minimum')!r}",
            'maximum': f" is greater than the maximum of {node.get('maximum')!r}",
            'exclusiveMinimum': f" is less than or equal to the minimum of {node.get('exclusiveMinimum')!r}",
            'exclusiveMaximum': f" is greater than or equal to the maximum of {node.get('exclusiveMaximum')!r}",
            'anyOf': ' is not valid under any of the given schemas',
            'oneOf': ' is not valid under any of the given schemas',
            'uniqueItems': ' has non-unique elements',
            'pattern': f" does not match {node.get('pattern')!r}",
        }
        if 'type' in node:
            types = node['type'] if isinstance(node['type'], list) else [node['type']]
            suffixes['type'] = ' is not of type ' + ', '.join(repr(t) for t in types)
        for key in ('minItems', 'minLength'):
            suffixes[key] = ' should be non-empty' if node.get(key) == 1 else ' is too short'
        for key in ('maxItems', 'maxLength'):
            suffixes[key] = ' is expected to be empty' if node.get(key) == 0 else ' is too long'
        for key, suffix in suffixes.items():
            if key in node and message.endswith(suffix):
                found.add(key)
        if 'const' in node and message == f"{node['const']!r} was expected":
            found.add('const')
    return next(iter(found)) if len(found) == 1 else 'provider_schema'


def _provider_validation(message, schema, *, arguments=False):
    """Return only compact categories/schema locations, never server output."""
    detail = {'validator': 'provider_schema', 'path': [], 'category': 'unknown'}
    if not isinstance(message, str):
        return detail
    if message.startswith('model did not return valid JSON: '):
        detail.update(category='invalid_json', validator='json')
        if arguments:
            detail['phase'] = 'parse'
    elif message.startswith('structured output was incomplete (finish_reason='):
        match = re.fullmatch(r'structured output was incomplete \(finish_reason=([^)]*)\); increase the output budget', message)
        if match:
            detail['category'] = 'incomplete'
            if match[1] in {'length', 'stop', 'cancel', 'error', 'disconnect', 'timeout'}:
                detail['finish_reason'] = match[1]
    elif message.startswith('model output failed the JSON Schema at '):
        raw_path, delimiter, reason = message[len('model output failed the JSON Schema at '):].partition(': ')
        if delimiter:
            detail['category'] = 'schema_violation'
            detail['path'], nodes = _diagnostic_path(raw_path, schema)
            detail['validator'] = _diagnostic_keyword(reason, nodes)
            if arguments and detail['validator'] != 'provider_schema':
                detail['phase'] = 'schema'
                if detail['validator'] == 'additionalProperties':
                    # The server withholds the object. Never scrape unknown keys from
                    # its message or choose between conflicting branches.
                    choices = {tuple(sorted(node.get('properties', {}))) for node in nodes
                               if node.get('additionalProperties') is False}
                    if len(choices) == 1:
                        detail['allowed_fields'] = list(next(iter(choices)))
                elif detail['validator'] == 'required':
                    detail['missing_fields'] = sorted({key for node in nodes for key in node.get('required', ())
                                                       if reason == f'{key!r} is a required property'})
    return detail


def _grounded_parameters(action, catalog=None, operation=None, *, idle=False):
    """Use registry fields plus observed identifiers, never parse generated GBNF."""
    from .capability_registry import parameter_schema
    from .tool_grounding import validate_catalog
    schema = parameter_schema(action, operation=operation, catalog=catalog, idle=idle)
    if catalog is None:
        return schema
    catalog = validate_catalog(catalog)

    def bind(fields, source=schema):
        result = deepcopy(source)
        if 'anyOf' in result:
            result['anyOf'] = [bind(fields, branch) for branch in result['anyOf']]
        else:
            for key, value in fields.items():
                if key in result.get('properties', {}):
                    result['properties'][key] = dict(result['properties'][key], enum=value)
        return result

    if action == 'mini_task' and catalog.get('local_website_edit'):
        from .local_website import SITE_PATH
        if operation not in (None, 'write'):
            raise ValueError('The pinned website write cannot select another workspace operation.')
        return bind({'path': [SITE_PATH]}, parameter_schema(action, operation='write'))
    if action in {'show_image', 'remove_artifact'} and 'image_ids' in catalog:
        ids = catalog['image_ids']
        if action == 'show_image' and ids and not catalog.get('explicit_image_target'):
            ids = ['latest', *ids]
        if not ids:
            raise ValueError('No saved images are available.')
        return bind({'id': ids})
    if action == 'remove_knowledge' and 'knowledge_targets' in catalog:
        rows = catalog['knowledge_targets']
        if not rows:
            raise ValueError('No active knowledge targets are available.')
        return {'anyOf': [bind({key: [value] for key, value in row.items()}) for row in rows]}
    if action == 'export_draft':
        ids = [row['id'] for row in catalog.get('drafts', [])]
        if not ids:
            raise ValueError('No observed draft is available for export.')
        return bind({'id': ids})
    if action in {'read_skill', 'run_skill', 'test_skill'}:
        rows = [r for r in catalog['skills'] if action == 'read_skill' or r['enabled']]
        if not rows:
            raise ValueError('No available saved skill; discover one before using this tool.')
        schema = bind({'id': [r['id'] for r in rows]})
        # Pair-specific revisions/test provenance are checked by the same host
        # grounding validator used by all other backends before emission.
    if action == 'write_draft':
        ids = catalog.get('revisable_draft_ids', [r['id'] for r in catalog.get('drafts', [])])
        branches = []
        for branch in schema['anyOf']:
            if 'from_skill_result' in branch['properties']:
                sources = catalog.get('skill_outputs', [])
                variants = [bind({'from_skill_result': [r['id']], 'source_sha256': [r['sha256']]}, branch)
                            for r in sources]
            else:
                variants = [deepcopy(branch)]
            for variant in variants:
                if 'required_draft_parent' in catalog:
                    variant['properties']['revises'] = {'type': 'string', 'enum': [catalog['required_draft_parent']]}
                    variant['required'].append('revises')
                elif ids:
                    variant['properties']['revises']['enum'] = ids
                else:
                    variant['properties'].pop('revises', None)
                branches.append(variant)
        schema = {'anyOf': branches}
    return schema


class StrataToolClient(QwenReasonedToolClient):
    # Every structured call injects its complete contract into the prompt below.
    # Callers can omit duplicate built-in field guides without assuming that a
    # schema passed only to a native constrained decoder is visible to the model.
    response_schema_in_prompt = True
    service_name = 'Strata'
    supports_payload_mode_routes = True
    supports_route_pages = True
    tool_argument_format = 'json'  # stream_tool adds [tool] only after full validation.

    def __init__(self, *args, reasoning_effort='xhigh', **kwargs):
        if reasoning_effort not in ('low', 'high', 'xhigh'):
            raise ValueError('Unsupported Qwen4 thinking effort.')
        kwargs.setdefault('temperature', 1.0)
        kwargs.setdefault('top_p', .95)
        kwargs.setdefault('top_k', 20)
        kwargs.setdefault('min_p', 0.)
        super().__init__(*args, **kwargs)
        self.reasoning_effort = reasoning_effort

    @contextmanager
    def _open(self, path, payload=None, timeout=None, *, cancel=None):
        observed = None
        log = getattr(self, '_coordinated_log_path', None)
        if log is not None and path == '/v1/chat/completions' and payload is not None:
            from .strata_runtime import coordinated_request_probe
            observed = coordinated_request_probe(log)
            self.generation_runtime_metrics['agent_strata_coordinated_effective'] = False
        try:
            with super()._open(path, payload, timeout, cancel=cancel) as response:
                yield response
        finally:
            if observed is not None:
                self.generation_runtime_metrics['agent_strata_coordinated_effective'] = observed()

    def _completion_request(self, payload, cancel):
        if 'grammar' in payload:
            raise LocalServiceError('Strata requires a typed JSON schema; raw GBNF is unsupported.',
                                    failure_kind='configuration')
        payload = dict(payload)
        template = dict(payload.get('chat_template_kwargs') or {})
        thinking = bool(template.get('enable_thinking'))
        from .cache import is_dory_model, is_dory_q4_model
        dory = is_dory_model(payload.get('model'))
        if dory:
            # Resolve depth once for this generation. Only the local engine
            # consumes it. The model template accepts a thinking switch only.
            from .dory_runtime import pass_loops
            depth = pass_loops(getattr(self, 'dory_loops', 4), thinking=thinking,
                               effort=self._effective_reasoning_effort(), routine=False,
                               routine_effort=self.routine_reasoning_effort)
            payload['dory_loops'] = depth
            self.last_metrics['agent_dory_loops'] = depth
            template = {'enable_thinking': thinking}
            payload.pop('reasoning_effort', None)
        else:
            effort = self._effective_reasoning_effort() if thinking else 'none'
            template.update(enable_thinking=thinking, reasoning_effort=effort)
            payload['reasoning_effort'] = effort
            self.last_metrics['agent_reasoning_effort'] = effort
        payload['chat_template_kwargs'] = template
        cap = payload.pop('thinking_budget_tokens', None)
        if thinking:
            budget = self._reasoning_budget(payload.get('max_tokens'))
            payload['reasoning_budget_tokens'] = min(cap, budget) if cap is not None else budget
        else:
            payload.pop('reasoning_budget_tokens', None)
            self.last_metrics['agent_reasoning_budget_tokens'] = 0
            self.last_metrics['agent_reasoning_budget_scope'] = getattr(self, '_routine_reasoning_scope', None) or 'disabled'
        response = payload.pop('response_format', None)
        if response is not None:
            wrapper = response.get('json_schema') if isinstance(response, dict) else None
            if (not isinstance(response, dict) or response.get('type') != 'json_schema'
                    or not isinstance(wrapper, dict) or 'schema' not in wrapper):
                raise LocalServiceError('Unsupported Strata structured-output contract.', failure_kind='configuration')
            schema = _schema_copy(wrapper['schema'])
            before_schema = _text_characters(payload['messages'])
            route = _label_route(self, schema)
            payload['messages'] = _schema_prompt_messages(payload['messages'], schema, metrics=self.last_metrics,
                route=route)
            _check_complete_request(payload['messages'], self.sampling, visual=self.supports_images)
            submitted = _text_characters(payload['messages'])
            self.last_metrics['agent_submitted_text_characters'] = submitted
            self.last_metrics['agent_schema_text_characters'] = max(0, submitted - before_schema)
            self.last_metrics['agent_context_preflight_method'] = 'complete_text_estimate_server_tokenizes'
            self.last_metrics['agent_context_capacity'] = self.sampling['context_size']
            self.last_metrics['agent_requested_reasoning_budget_tokens'] = self.reasoning_budget_tokens if thinking else 0
            self.last_metrics['agent_structured_reasoning_protocol'] = (
                'strata_host_finite_menu' if route else 'strata_host_json_schema')
            self.last_metrics['agent_schema_validation_location'] = 'host'
        # Dory's worker checks prefix and loop compatibility for both states.
        payload['cache_prompt'] = not dory or getattr(self, 'dory_prompt_cache', False)
        return LlamaCppClient._completion_request(self, payload, cancel)

    # Qwen's raw-completion parser is deliberately bypassed. The shared native
    # SSE parser observes reasoning_content separately from public answer text.
    def _completion_event(self, event, path):
        event = LlamaCppClient._completion_event(self, event, path)
        for choice in event.get('choices', []):
            if choice.get('index', 0) == 0 and choice.get('finish_reason'):
                self.last_metrics['agent_provider_finish_reason'] = choice['finish_reason']
        return event

    def _llama_request(self, *args, **kwargs):
        try:
            yield from LlamaCppClient._llama_request(self, *args, **kwargs)
        except LocalServiceError as exc:
            # Strata can reject its own buffered answer before sending public
            # deltas. Translate only its exact structured-output error code;
            # transport failures and invalid request schemas remain failures.
            provider_error = exc
            if (isinstance(exc, LocalGenerationError) and exc.finish_reason == 'service_error'
                    and isinstance(exc.__cause__, LocalServiceError)):
                # The shared generation tracker wraps service exceptions. Its
                # wrapper does not retain HTTP status or configuration kinds.
                provider_error = exc.__cause__
                if provider_error.failure_kind:
                    raise provider_error from None
            if kwargs.get('response_schema') is not None and not provider_error.failure_kind:
                raw = str(provider_error)
                if provider_error.status_code is not None:
                    raw = raw[raw.find('{'):] if '{' in raw else ''
                try:
                    try:
                        error = json.loads(raw)
                    except ValueError:
                        error = ast.literal_eval(raw)
                except (ValueError, SyntaxError, RecursionError):
                    error = None
                if isinstance(error, dict):
                    error = error.get('error', error)
                if (isinstance(error, dict) and error.get('code') == 'structured_output_failed'
                        and error.get('type') == 'structured_output_failed'):
                    failure = LocalServiceError('Strata could not validate its structured answer; no action was emitted.',
                                                failure_kind='response_format', status_code=provider_error.status_code)
                    failure.public_response = ''  # Rejected output was not sent by the server.
                    phase = (getattr(self, 'generation_progress_context', None) or {}).get('phase')
                    failure.response_validation = _provider_validation(error.get('message'), kwargs['response_schema'],
                        arguments=phase in ('arguments', 'idle_agenda_arguments'))
                    self.last_metrics['agent_response_validation'] = deepcopy(failure.response_validation)
                    self.last_metrics['agent_structured_validation'] = 'rejected'
                    from .generation_diagnostics import record_structured_result
                    record_structured_result(self, error=failure, schema=kwargs['response_schema'])
                    # The chained provider exception can contain the entire
                    # rejected answer. Keep it out of persisted tracebacks.
                    raise failure from None
            raise

    def _effective_thinking(self, thinking=None):
        from .agent_runtime import current_planning_reasoning
        planning = current_planning_reasoning()
        return ((self.enable_thinking if planning is None else planning)
                if thinking is None else thinking)

    def _stream_chat(self, model, messages, cancel, *, idle_plan=False, grammar=None,
                     allow_reply_images=False, thinking=None):
        if grammar is not None:
            raise LocalServiceError('Strata requires a typed JSON schema; raw GBNF is unsupported.',
                                    failure_kind='configuration')
        if idle_plan:
            yield from self.stream_plan(model, messages, cancel)
            return
        self._active_cancel = cancel
        try:
            yield from self._llama_request(model, messages, cancel,
                                          thinking=self._effective_thinking(thinking))
        finally:
            self._active_cancel = None

    @compile_provider_request("schema")
    def _structured_json(self, model, messages, cancel, schema, *, visual=False, thinking=None,
                         workspace_operation=None, idle_plan=False):
        """Buffer one complete public object; no invalid prefix reaches a tool."""
        if cancel.is_set():
            return None
        if visual and not self.supports_images:
            raise LocalServiceError('Structured visual decisions require an explicit local vision capability.',
                                    failure_kind='configuration')
        canonical = _schema_copy(schema)
        schema = _workspace_transport(canonical, workspace_operation)
        route = _label_route(self, schema)
        presented = _schema_prompt_messages(messages, schema, route=route)
        if (idle_plan and len(messages) == 2 and messages[0].get('role') == 'system'
                and messages[1].get('role') == 'user'):
            # The planner priced its own instructions, before the provider
            # compiled overrides and appended the grounded schema. Reserve the
            # complete final system text before paging any optional evidence.
            from .idle_evidence import fit_plan_evidence
            remaining = conversation_budget(self.sampling)['max_chars'] - len(presented[0]['content'])
            content = fit_plan_evidence(messages[1]['content'], remaining)
            if content != messages[1]['content']:
                messages = [messages[0], dict(messages[1], content=content)]
                presented[1]['content'] = content
        _check_complete_request(presented, self.sampling, visual=visual)
        effective = self._effective_thinking(thinking)
        routine = self._routine_structure() if thinking is None and not visual else None
        previous = getattr(self, '_routine_reasoning_scope', None)
        self._routine_reasoning_scope = routine if effective and routine else None
        self._active_cancel = cancel
        try:
            raw = ''.join(self._llama_request(model, messages, cancel,
                thinking=effective and not (routine and self.routine_reasoning_effort == 'off'), response_schema=schema))
            if cancel.is_set():
                return None
            # The shared tracker supplies a default "stop" for [DONE]-only
            # streams. Require the provider's actual marker at this boundary.
            if self.last_metrics.get('agent_provider_finish_reason') not in {'stop', 'eos', 'eos_token'}:
                raise LocalGenerationError('Strata structured output has no successful completion marker.',
                    finish_reason='incomplete_stream', partial_text=raw, metrics=dict(self.last_metrics))
            validation = None
            try:
                labels = schema.get('properties', {}).get('action', {}).get('enum', ()) if route else ()
                if route and raw.strip() in labels:
                    # No token extraction or fuzzy matching. The entire response
                    # must be one exact label and pass the effective host schema.
                    value = {'action': raw.strip()}
                    self.last_metrics['agent_route_protocol'] = 'exact_label'
                else:
                    parsed = parse_structured_json(raw)
                    self.last_metrics['agent_structured_json'] = deepcopy(parsed.audit)
                    value = parsed.value
                    if isinstance(value, str) and value in labels:
                        value = {'action': value}
                        self.last_metrics['agent_route_protocol'] = 'quoted_label'
                # Observer-assisted text reasoners use the same decision
                # contract without receiving pixels. The schema, not image
                # transport, determines whether exact alias shorthand applies.
                from .visual_response_schema import canonicalize_declared_aliases
                value, aliases = canonicalize_declared_aliases(value, schema)
                if aliases:
                    self.last_metrics['agent_reference_normalizations'] = aliases
                params = value.get('parameters') if isinstance(value, dict) else None
                if (schema is not canonical and isinstance(params, dict)
                        and isinstance(params.get('payload'), dict)):
                    validation = schema_diagnostics(value, schema)
                    if validation is None:
                        # Preserve source bytes, including embedded quotes, escapes,
                        # line endings and Unicode. Never infer a mode or target.
                        params['payload'] = json.dumps(params['payload'], ensure_ascii=False,
                                                       allow_nan=False, separators=(',', ':'))
                        self.last_metrics['agent_payload_transport'] = 'object'
                if validation is None:
                    # Older clients may still emit the original encoded string.
                    # Both paths keep operator narrowing and all dispatcher checks.
                    validation = schema_diagnostics(value, canonical)
            except (ValueError, RecursionError) as exc:
                if isinstance(exc, StructuredJSONError):
                    self.last_metrics['agent_structured_json'] = deepcopy(exc.audit)
                validation = public_response_diagnostic(raw, schema)
            if validation is not None:
                self.last_metrics['agent_structured_validation'] = 'rejected'
                failure = LocalServiceError('Strata returned invalid structured data; no action was emitted.',
                                            failure_kind='response_format')
                failure.public_response = raw
                # This is a host rejection after a successful provider stop,
                # not an unfinished stream or an upstream transport failure.
                # Consumers may request one scoped correction without treating
                # the rejected content as validated evidence or an action.
                failure.response_complete = True
                if route:
                    failure.route_labels = tuple(labels)
                failure.response_validation = validation
                from .generation_diagnostics import record_structured_result
                record_structured_result(self, error=failure, schema=schema)
                # Full diagnostics can include generated keys and dynamic enum values.
                # Keep them out of argument telemetry and subsequent correction prompts.
                phase = (getattr(self, 'generation_progress_context', None) or {}).get('phase')
                self.last_metrics['agent_response_validation'] = deepcopy(
                    getattr(failure, 'response_validation_summary', {}) if phase in ('arguments', 'idle_agenda_arguments')
                    else validation)
                raise failure from None
            self.last_metrics['agent_structured_validation'] = 'accepted'
            from .generation_diagnostics import record_structured_result
            record_structured_result(self)
            return value
        finally:
            self._active_cancel = None
            self._routine_reasoning_scope = previous

    def repair_structured_response(self, model, public_response, schema, cancel, *, diagnostic=None,
                                   failed_fingerprints=()):
        from .structured_response import repair_structured_response
        return repair_structured_response(self, model, public_response, schema, cancel,
            diagnostic=diagnostic, failed_fingerprints=failed_fingerprints)

    def _structured_evidence(self, model, messages, cancel, schema):
        value = self._structured_json(model, messages, cancel, schema)
        if value is not None and not cancel.is_set():
            yield json.dumps(value, ensure_ascii=False)

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        value = self._structured_json(model, messages, cancel, response_schema, visual=True)
        if value is not None and not cancel.is_set():
            yield json.dumps(value, ensure_ascii=False)

    def stream_route(self, model, messages, cancel, actions=None):
        previous = getattr(self, '_reasoning_budget_scope', None)
        self._reasoning_budget_scope = 'route'
        try:
            yield from OllamaClient.stream_route(self, model, messages, cancel, actions)
        finally:
            self._reasoning_budget_scope = previous

    def stream_route_summary(self, model, messages, cancel, actions=None, *, allow_unavailable=False):
        previous = getattr(self, '_reasoning_budget_scope', None)
        self._reasoning_budget_scope = 'route_summary'
        try:
            yield from OllamaClient.stream_route_summary(self, model, messages, cancel, actions,
                                                         allow_unavailable=allow_unavailable)
        finally:
            self._reasoning_budget_scope = previous

    def stream_tool(self, model, messages, cancel, action, *, catalog=None, operation=None, payload_mode=None, allow_reconsider=False):
        from .conversation_tools import CONVERSATION_ACTIONS, validate_tool_call
        from .operation_routes import validate_selected_operation, validate_operation_binding, operation_schema
        from .tool_grounding import validate_grounded_call
        if action not in CONVERSATION_ACTIONS:
            raise ValueError('Unknown selected conversation action.')
        if type(allow_reconsider) is not bool:
            raise ValueError('allow_reconsider must be a boolean.')
        validate_selected_operation(action, operation)
        if payload_mode is not None and (action != 'mini_task' or operation is None):
            raise ValueError('A payload mode requires a selected workspace operation.')
        parameters = _grounded_parameters(action, catalog, operation)
        if payload_mode is not None:
            parameters = operation_schema(operation, payload_mode=payload_mode)
        schema = _object_schema(action={'type': 'string', 'enum': [action]},
            parameters=parameters)
        if allow_reconsider:
            from .tool_reconsideration import SCHEMA
            schema = {'type': 'object', 'anyOf': [schema, _object_schema(reconsider=SCHEMA)]}
        if operation:
            messages = _single_contract(messages, parameters)
        value = self._structured_json(model, messages, cancel, schema, workspace_operation=operation)
        if value is None or cancel.is_set():
            return
        if allow_reconsider and set(value) == {'reconsider'}:
            from .tool_reconsideration import validate
            yield '[reconsider]' + json.dumps(validate(value['reconsider']), ensure_ascii=False)
            return
        value = validate_tool_call(json.dumps(value, ensure_ascii=False), [action])
        validate_operation_binding(value, operation, payload_mode=payload_mode)
        validate_grounded_call(value, catalog)
        if not cancel.is_set():
            yield '[tool]' + json.dumps(value, ensure_ascii=False)

    stream_reasoned_tool = stream_tool
    stream_reply = OllamaClient.stream_reply
    stream_reply_fast = OllamaClient.stream_reply_fast
    stream_plan = OllamaClient.stream_plan
    stream_goal_assessment = OllamaClient.stream_goal_assessment
    stream_draft_review = OllamaClient.stream_draft_review
    stream_draft_operation = OllamaClient.stream_draft_operation
    stream_draft_removals = OllamaClient.stream_draft_removals
    stream_draft_edits = OllamaClient.stream_draft_edits
    stream_peer_work = OllamaClient.stream_peer_work

    def stream_grounded_plan(self, model, messages, cancel, *, catalog, actions=None):
        from .reflection_grammar import IDLE_PLAN_ACTIONS, IDLE_APPRAISAL_FIELDS, is_pinned_draft_correction
        from .reflection import validate_plan
        from .tool_grounding import validate_catalog, available_route_actions, validate_grounded_call
        from .operation_routes import pinned_operation, pinned_payload_mode, operation_schema, validate_operation_binding
        operation = pinned_operation(actions)
        payload_mode = pinned_payload_mode(actions)
        catalog = validate_catalog(catalog)
        catalog.setdefault('test_suites', [])
        names = IDLE_PLAN_ACTIONS if actions is None else actions
        if (not isinstance(names, (list, tuple)) or not names
                or any(not isinstance(name, str) or name not in IDLE_PLAN_ACTIONS for name in names)):
            raise ValueError('Idle planning requires known idle actions.')
        names = available_route_actions(sorted(set(names)), catalog)
        if not names:
            raise ValueError('No available idle action.')
        pinned = is_pinned_draft_correction(catalog, actions)
        appraisal = {'type': 'object', 'properties': {} if pinned else {
            key: {'type': 'number', 'minimum': -.08, 'maximum': .08} for key in IDLE_APPRAISAL_FIELDS},
            'additionalProperties': False}
        schema = {'type': 'object', 'anyOf': [_object_schema(
            intent={'type': 'string', 'minLength': 1, **({'maxLength': 96} if pinned else {})},
            action={'type': 'string', 'enum': [name]},
            parameters=(operation_schema(operation, payload_mode=payload_mode) if name == 'mini_task' and payload_mode
                else _grounded_parameters(name, catalog, operation=operation, idle=True)), appraisal=appraisal,
            summary={'type': 'string', 'minLength': 1, **({'maxLength': 160} if pinned else {})}) for name in names]}
        if operation and names == ['mini_task']:
            parameters = schema['anyOf'][0]['properties']['parameters']
            messages = _single_contract(messages, parameters)
        value = self._structured_json(model, messages, cancel, schema, workspace_operation=operation, idle_plan=True)
        if value is not None and not cancel.is_set():
            value = validate_plan(value)
            validate_operation_binding(value, operation, payload_mode=payload_mode)
            validate_grounded_call({'action': value['action'], 'parameters': value['parameters']}, catalog)
            yield json.dumps(value, ensure_ascii=False)

    def stream_requirements(self, model, messages, cancel, actions, *, quotes_only=False):
        from .conversation_tools import _enabled
        if type(quotes_only) is not bool:
            raise ValueError('quotes_only must be a boolean.')
        quote = {'type': 'string', 'minLength': 1, 'maxLength': 300}
        if quotes_only:
            schema = _object_schema(goals={'type': 'array', 'items': quote, 'maxItems': 8, 'uniqueItems': True})
        else:
            from .capability_registry import parameter_schema
            names = sorted(_enabled(actions))
            if not names:
                raise ValueError('A requirement proposal needs available actions.')
            branches = []
            for name in names:
                if name in {'read_skill', 'run_skill'}:
                    match = parameter_schema(name)
                elif name == 'read_self':
                    match = parameter_schema(name)
                    for key in ('limit', 'offset'):
                        match['properties'].pop(key)
                elif name == 'write_draft':
                    match = {'type': 'object', 'properties': {'title': {'type': 'string'},
                        'text': {'type': 'string'}, 'revises': {'type': 'string'}},
                        'required': ['title'], 'additionalProperties': False}
                elif name == 'export_draft':
                    match = {'anyOf': [_object_schema(), parameter_schema(name)]}
                else:
                    match = _object_schema()
                branches.append(_object_schema(action={'type': 'string', 'enum': [name]}, quote=quote,
                    match=match, source_step={'type': 'integer', 'minimum': -1, 'maximum': 5}))
            schema = _object_schema(steps={'type': 'array', 'maxItems': 6, 'items': {'anyOf': branches}},
                                    unhandled={'type': 'array', 'items': quote, 'maxItems': 4})
        yield from self._structured_evidence(model, messages, cancel, schema)

    def _complete_evidence(self, model, messages, cancel, grammar):
        raise LocalServiceError('Strata requires a typed JSON schema; raw GBNF is unsupported.',
                                failure_kind='configuration')


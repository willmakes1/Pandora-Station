"""Operator-owned connector catalog and constrained optional HTTP MCP tools.

Native capabilities remain their ordinary tools. Remote connectors start off,
cannot execute local commands, and never supply prompts or model permissions.
"""
from __future__ import annotations

from copy import deepcopy
import base64
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import socket
import threading
import time
from urllib.parse import urlsplit
import uuid

PROTOCOL = '2025-06-18'
MAX_MESSAGE_BYTES = 2 * 1024**2
MAX_DEFINITION_BYTES = 2 * 1024**2
_LOCK = threading.RLock()
_SESSIONS = {}

from .connector_contract import CONNECTOR_OPERATIONS, connector_schema


class ConnectorError(ValueError):
    def __init__(self, category, message, *, outcome_unknown=False):
        super().__init__(message)
        self.category = category
        self.outcome_unknown = outcome_unknown
        self.details = {'category': category, 'outcome_unknown': outcome_unknown,
                        'retry_automatically': False}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _load_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON field')
            result[key] = value
        return result
    def finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError('Nonfinite JSON number')
        return value
    return json.loads(raw, object_pairs_hook=pairs, parse_float=finite,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON number')))


def _digest(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _name(value, label='id'):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', value):
        raise ValueError(label + ' must be a short name containing letters, digits, dots, hyphens or underscores')
    return value


def _schema(value):
    from jsonschema import Draft202012Validator
    if not isinstance(value, dict) or value.get('type') != 'object':
        raise ValueError('Tool schemas must describe an object')
    encoded = _json(value)
    if len(encoded.encode('utf8')) > 128 * 1024:
        raise ValueError('Tool schema exceeds the connector definition budget')
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > 32:
            raise ValueError('Tool schema nesting is too deep')
        if isinstance(item, dict):
            if any(key in item for key in ('$ref', '$dynamicRef', '$recursiveRef')):
                raise ValueError('This connector supports inline schemas only; references must be resolved before approval')
            pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            pending.extend((child, depth + 1) for child in item)
    Draft202012Validator.check_schema(value)
    return deepcopy(value)


def _tool(value, *, imported=False):
    if not isinstance(value, dict) or set(value) - {'name', 'description', 'input_schema', 'output_schema', 'approved', 'schema_hash'}:
        raise ValueError('Unexpected connector tool fields')
    description = value.get('description', '')
    if not isinstance(description, str) or len(description) > 4000:
        raise ValueError('Tool description must be at most 4000 characters')
    result = {'name': _name(value.get('name'), 'tool name'), 'description': description,
              'input_schema': _schema(value.get('input_schema'))}
    if value.get('output_schema') is not None:
        result['output_schema'] = _schema(value['output_schema'])
    result['schema_hash'] = _digest(result)
    if 'schema_hash' in value and value['schema_hash'] != result['schema_hash']:
        raise ValueError('Tool schema fingerprint changed')
    result['approved'] = False if imported else value.get('approved') is True
    return result


def validate_definition(value, *, imported=False):
    from .agent_web_policy import normalize_url
    if not isinstance(value, dict) or set(value) - {'format', 'version', 'id', 'name', 'endpoint', 'auth', 'credential_ref', 'enabled', 'tools'}:
        raise ValueError('Unexpected connector definition fields; commands, environment variables and secrets are not accepted')
    if value.get('format', 'pandora-connector') != 'pandora-connector' or value.get('version', 1) != 1:
        raise ValueError('Unsupported connector definition version')
    endpoint, _ = normalize_url(value.get('endpoint'))
    if urlsplit(endpoint).query or urlsplit(value['endpoint']).fragment or len(endpoint) > 2000:
        raise ValueError('Use an HTTPS endpoint without query tokens or fragments; credentials belong in the credential vault')
    name = value.get('name', value.get('id', ''))
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        raise ValueError('Choose a connector name of 1–100 characters')
    auth = value.get('auth', 'none')
    if auth not in {'none', 'basic', 'bearer'}:
        raise ValueError('Authentication must be none, basic or bearer; OAuth negotiation is not implemented')
    credential = '' if imported else value.get('credential_ref', '')
    if credential:
        _name(credential, 'credential reference')
    tools = value.get('tools', [])
    if not isinstance(tools, list) or len(tools) > 128:
        raise ValueError('A connector may declare up to 128 tools; import only the needed tools')
    checked = [_tool(tool, imported=imported) for tool in tools]
    if len({tool['name'] for tool in checked}) != len(checked):
        raise ValueError('Connector tool names must be unique')
    result = {'format': 'pandora-connector', 'version': 1, 'id': _name(value.get('id')),
              'name': name.strip(), 'endpoint': endpoint, 'auth': auth, 'credential_ref': credential,
              'enabled': False if imported else value.get('enabled') is True, 'tools': checked}
    if result['enabled'] and (not any(tool['approved'] for tool in checked) or auth != 'none' and not credential):
        raise ValueError('Enabling requires approved tools and the configured credential reference')
    if len(_json(result).encode('utf8')) > MAX_DEFINITION_BYTES:
        raise ValueError('Connector definition exceeds its storage budget')
    return result


def native_catalog():
    from .workspace_registry import WORKSPACE_REGISTRY
    groups = {'Documents': ('document_',), 'Design': ('blender_', 'design_', 'cad_', 'slice_', 'validate_gcode'),
              'Research': ('research', 'market_research', 'read_web', 'web_search'),
              'Browser': ('browser_',), 'Files and code': ('read', 'write', 'list', 'execute_code', 'run_python', 'replace_lines')}
    return [{'name': name, 'kind': 'native', 'operations': sorted(operation for operation in WORKSPACE_REGISTRY
                if any(operation == prefix or prefix.endswith('_') and operation.startswith(prefix) for prefix in prefixes)),
             'permissions': 'Existing operation and sandbox permissions apply'} for name, prefixes in groups.items()]


class ConnectorRegistry:
    def __init__(self, root=None):
        from .config import DATA
        self.root = Path(root) if root is not None else DATA / 'connectors'

    def _path(self, name):
        from .agent_profiles import _unlinked
        return _unlinked(self.root / name)

    def read(self):
        path = self._path('registry.json')
        if not path.exists():
            return []
        if path.stat().st_size > 16 * 1024**2:
            raise ValueError('Connector registry exceeds its storage budget')
        value = _load_json(path.read_text('utf8'))
        if not isinstance(value, dict) or set(value) != {'version', 'connectors'} or value['version'] != 1:
            raise ValueError('Invalid connector registry')
        if not isinstance(value['connectors'], list) or len(value['connectors']) > 64:
            raise ValueError('Invalid connector count')
        rows = [validate_definition(row) for row in value['connectors']]
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError('Duplicate connector ID')
        return rows

    def get(self, identifier):
        _name(identifier)
        row = next((row for row in self.read() if row['id'] == identifier), None)
        if row is None:
            raise ValueError('Unknown connector ID; use connector_list first')
        return row

    def save(self, value, *, imported=False):
        from .agent_profiles import _write
        checked = validate_definition(value, imported=imported)
        with _LOCK:
            rows = self.read()
            existing = next((row for row in rows if row['id'] == checked['id']), None)
            if imported and existing is not None:
                raise ValueError('Imported connector ID already exists; rename it before import')
            rows = [row for row in rows if row['id'] != checked['id']]
            if len(rows) >= 64:
                raise ValueError('Connector registry is full')
            document = {'version': 1, 'connectors': [*rows, checked]}
            if len(_json(document).encode('utf8')) > 16 * 1024**2:
                raise ValueError('Connector registry exceeds its storage budget')
            _write(self._path('registry.json'), document)
        return checked

    def remove(self, identifier):
        from .agent_profiles import _write
        with _LOCK:
            self.get(identifier)
            _write(self._path('registry.json'), {'version': 1, 'connectors': [row for row in self.read() if row['id'] != identifier]})

    def export_definition(self, identifier):
        return validate_definition(self.get(identifier), imported=True)

    def diagnostics(self, row):
        from .agent_web_policy import check_url
        messages = []
        try:
            check_url(row['endpoint'], interaction=True)
        except (ValueError, PermissionError):
            messages.append('Web access, autonomous interaction and this domain must be allowed')
        if not row['enabled']:
            messages.append('Connector is disabled')
        if not any(tool['approved'] for tool in row['tools']):
            messages.append('No tools are approved')
        if row['auth'] != 'none':
            try:
                from .private_credential_vault import get_credential_vault
                entries = get_credential_vault().list_credentials()
                origin = 'https://' + urlsplit(row['endpoint']).netloc
                if not any(item['id'] == row['credential_ref'] and item.get('origin') == origin for item in entries):
                    messages.append('Choose an available credential bound to this HTTPS origin')
            except Exception:
                messages.append('Credential metadata is unavailable')
        return {'ready': not messages, 'checks': messages or ['Local permissions and saved definitions are ready'],
                'network_tested': False}

    def catalog(self, identifier=None):
        if identifier is not None:
            row = self.get(identifier)
            return {'connector_id': row['id'], 'name': row['name'], 'enabled': row['enabled'],
                    'tools': [tool for tool in row['tools'] if tool['approved']],
                    'diagnostics': self.diagnostics(row), 'descriptions_are_untrusted': True}
        return {'native': native_catalog(), 'connectors': [{'id': row['id'], 'name': row['name'],
            'enabled': row['enabled'], 'approved_tools': sum(tool['approved'] for tool in row['tools']),
            'diagnostics': self.diagnostics(row)} for row in self.read()],
            'network_contacted': False, 'configuration_owned_by': 'user'}


def reset_imported_grants(root):
    """Imported private profiles retain definitions but never remote authority."""
    from .agent_profiles import _write
    registry = ConnectorRegistry(root)
    path = registry._path('registry.json')
    if path.exists():
        rows = [validate_definition(row, imported=True) for row in registry.read()]
        _write(path, {'version': 1, 'connectors': rows})


def _credentials(row):
    if row['auth'] == 'none':
        return {}
    from .private_credential_vault import get_credential_vault
    try:
        secret = get_credential_vault().resolve_credential(row['credential_ref'], row['endpoint'])
        if row['auth'] == 'basic':
            if ':' in secret['username']:
                raise ValueError()
            value = base64.b64encode((secret['username'] + ':' + secret['password']).encode('utf8')).decode('ascii')
            return {'Authorization': 'Basic ' + value}
        token = secret['password']
        if not token or any(ord(char) <= 32 or ord(char) >= 127 for char in token):
            raise ValueError()
        return {'Authorization': 'Bearer ' + token}
    except Exception:
        raise ConnectorError('credentials_unavailable', 'Connector credentials are unavailable or bound to another origin') from None


def _rpc_result(value, request_id):
    if (not isinstance(value, dict) or value.get('jsonrpc') != '2.0' or value.get('id') != request_id
            or ('result' in value) == ('error' in value)):
        raise ConnectorError('invalid_protocol_response', 'Server returned an unsupported or mismatched response')
    if 'error' in value:
        # Server error messages can echo submitted secrets or attacker instructions.
        raise ConnectorError('remote_protocol_error', 'Remote server reported a protocol error; no automatic retry')
    if not isinstance(value['result'], dict):
        raise ConnectorError('invalid_protocol_response', 'Server result must be an object')
    return value['result']


def _reject_credential_echo(result, headers):
    authorization = headers.get('Authorization', '')
    if not authorization:
        return
    secrets = [authorization]
    if authorization.startswith('Bearer '):
        secrets.append(authorization[7:])
    elif authorization.startswith('Basic '):
        secrets.append(authorization[6:])
        decoded = base64.b64decode(authorization[6:]).decode('utf8')
        secrets.extend(decoded.split(':', 1))
    pending = [result]
    while pending:
        value = pending.pop()
        if isinstance(value, str) and any(secret and secret in value for secret in secrets):
            raise ConnectorError('credential_in_response', 'Server response contained credential material and was withheld')
        if isinstance(value, dict):
            pending.extend(value.keys()); pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


def _post(row, message, *, session=None, cancel=None, check=None, interaction=True):
    """Pinned public HTTPS; redirects, cookies and compressed bodies are refused."""
    from . import agent_web_policy, public_web, web_access_guard
    endpoint = row['endpoint']
    submitted = False
    def authorized():
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Connector request cancelled')
        if check:
            check()
        agent_web_policy.check_url(endpoint, interaction=interaction)
    authorized()
    body = _json(message).encode('utf8')
    if len(body) > MAX_MESSAGE_BYTES:
        raise ConnectorError('request_too_large', 'Connector request exceeds the transport budget')
    guard = web_access_guard.get_guard()
    guard.wait(endpoint, cancel=cancel, check=authorized)
    parsed = urlsplit(endpoint)
    try:
        addresses = public_web.public_addresses(parsed.hostname)
    except OSError:
        guard.block(endpoint, 'network_error')
        raise ConnectorError('network_error', 'Connector DNS lookup failed; the source is on cooldown') from None
    connection = public_web._PinnedHTTPS(parsed.hostname, addresses[0])
    headers = {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream',
               'Accept-Encoding': 'identity', 'Connection': 'close',
               'User-Agent': 'PandoraStationConnector/1.0', 'MCP-Protocol-Version': PROTOCOL,
               **_credentials(row)}
    if session:
        headers['Mcp-Session-Id'] = session
    finished, revoked = threading.Event(), []
    def monitor():
        while not finished.wait(.1):
            try:
                authorized()
            except Exception as exc:
                revoked.append(exc)
                try:
                    if connection.sock:
                        connection.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                connection.close()
                return
    watcher = threading.Thread(target=monitor, name='Pandora connector permission watch', daemon=True)
    watcher.start()
    try:
        authorized()
        # Never retry a POST against another address: it may already have run.
        submitted = True
        connection.request('POST', parsed.path or '/', body=body, headers=headers)
        response = connection.getresponse()
        if response.status in {403, 429} or response.status >= 500:
            reason = 'rate_limited' if response.status == 429 else 'access_denied' if response.status == 403 else 'source_unavailable'
            details = guard.block(endpoint, reason, response.status,
                                  public_web._retry_after_seconds(response.getheader('Retry-After')))
            raise ConnectorError(reason, 'Connector source is blocked or on cooldown; review Connections before retrying',
                                 outcome_unknown=message.get('method') == 'tools/call')
        if response.status == 404 and session:
            raise ConnectorError('session_expired', 'Connector session expired; the tool was not automatically replayed',
                                 outcome_unknown=message.get('method') == 'tools/call')
        if 'id' not in message:
            if response.status != 202:
                raise ConnectorError('invalid_protocol_response', 'Server did not accept the initialization notification')
            return {}, session
        if response.status != 200:
            raise ConnectorError('http_error', 'Connector returned HTTP' + str(response.status) + '; redirects and automatic retries are disabled',
                                 outcome_unknown=message.get('method') == 'tools/call')
        identity = response.getheader('Mcp-Session-Id') or session
        if identity is not None and (len(identity) > 1024 or not re.fullmatch(r'[\x21-\x7e]+', identity)):
            raise ConnectorError('invalid_protocol_response', 'Server returned an invalid session identifier')
        if response.getheader('Content-Encoding', 'identity') not in {'identity', ''}:
            raise ConnectorError('unsupported_transport', 'Compressed MCP responses are not supported')
        media = response.getheader('Content-Type', '').split(';')[0].strip().lower()
        if media == 'application/json':
            chunks, size = [], 0
            while True:
                authorized()
                chunk = response.read(min(65536, MAX_MESSAGE_BYTES + 1 - size))
                if not chunk:
                    break
                size += len(chunk); chunks.append(chunk)
                if size > MAX_MESSAGE_BYTES:
                    raise ConnectorError('response_too_large', 'Connector response exceeds the transport budget')
            result = _rpc_result(_load_json(b''.join(chunks)), message['id'])
        elif media == 'text/event-stream':
            size, event = 0, []
            while True:
                authorized()
                line = response.readline(min(65536, MAX_MESSAGE_BYTES + 1 - size))
                if not line:
                    raise ConnectorError('incomplete_response', 'MCP stream ended without the requested result')
                size += len(line)
                if size > MAX_MESSAGE_BYTES:
                    raise ConnectorError('response_too_large', 'Connector stream exceeds the transport budget')
                text = line.decode('utf8').rstrip('\r\n')
                if text.startswith('data:'):
                    event.append(text[5:].lstrip(' '))
                elif not text and event:
                    value = _load_json('\n'.join(event)); event = []
                    if isinstance(value, dict) and value.get('method') == 'notifications/tools/list_changed':
                        raise ConnectorError('tool_catalog_changed', 'Server tools changed; review and approve the new definitions')
                    if isinstance(value, dict) and value.get('method'):
                        # No roots, sampling, elicitation or remote instructions.
                        raise ConnectorError('unsupported_server_message', 'Server-initiated requests and notifications are not supported')
                    result = _rpc_result(value, message['id']); break
        else:
            raise ConnectorError('unsupported_transport', 'Server must return JSON or an MCP response event stream')
        authorized()
        _reject_credential_echo(result, headers)
        return result, identity
    except ConnectorError as exc:
        if submitted and message.get('method') == 'tools/call':
            exc.outcome_unknown = True; exc.details['outcome_unknown'] = True
        raise
    except (InterruptedError, PermissionError):
        if submitted and message.get('method') == 'tools/call':
            raise ConnectorError('interrupted_tool_call', 'Tool call was interrupted; its remote outcome is unknown. Do not blindly retry.', outcome_unknown=True) from None
        raise
    except (OSError, http.client.HTTPException):
        if revoked:
            if submitted and message.get('method') == 'tools/call':
                raise ConnectorError('interrupted_tool_call', 'Tool call was interrupted; its remote outcome is unknown. Do not blindly retry.', outcome_unknown=True) from None
            raise revoked[0]
        guard.block(endpoint, 'network_error')
        raise ConnectorError('transport_error', 'Connector transport failed; review the remote outcome before retrying',
                             outcome_unknown=submitted and message.get('method') == 'tools/call') from None
    except (ValueError, TypeError, UnicodeError):
        raise ConnectorError('invalid_protocol_response', 'Server did not return valid protocol JSON',
                             outcome_unknown=submitted and message.get('method') == 'tools/call') from None
    finally:
        finished.set(); connection.close(); headers.clear()


def _request(row, method, params=None, *, session=None, **kwargs):
    message = {'jsonrpc': '2.0', 'id': uuid.uuid4().hex, 'method': method}
    if params is not None:
        message['params'] = params
    return _post(row, message, session=session, **kwargs)


def _connect(row, *, cancel=None, check=None, interaction=True):
    result, session = _request(row, 'initialize', {'protocolVersion': PROTOCOL, 'capabilities': {},
        'clientInfo': {'name': 'Pandora Station', 'version': '1.0'}}, cancel=cancel, check=check, interaction=interaction)
    if result.get('protocolVersion') != PROTOCOL or not isinstance(result.get('capabilities'), dict) or 'tools' not in result['capabilities']:
        raise ConnectorError('unsupported_protocol', 'Server must support MCP2025-06-18 tools; other capabilities are not enabled')
    _post(row, {'jsonrpc': '2.0', 'method': 'notifications/initialized'}, session=session,
          cancel=cancel, check=check, interaction=interaction)
    tools, cursor, seen = [], None, set()
    for _ in range(16):
        result, _ = _request(row, 'tools/list', {'cursor': cursor} if cursor else {}, session=session,
                            cancel=cancel, check=check, interaction=interaction)
        if not isinstance(result.get('tools'), list):
            raise ConnectorError('invalid_catalog', 'Server tools/list did not return a tool list')
        for tool in result['tools']:
            if not isinstance(tool, dict):
                raise ConnectorError('invalid_catalog', 'Server tool definition must be an object')
            value = {'name': tool.get('name'), 'description': tool.get('description', ''), 'input_schema': tool.get('inputSchema')}
            if tool.get('outputSchema') is not None:
                value['output_schema'] = tool['outputSchema']
            tools.append(_tool(value, imported=True))
        if len(tools) > 128 or len({tool['name'] for tool in tools}) != len(tools):
            raise ConnectorError('invalid_catalog', 'Server tools exceed the supported count or repeat names')
        cursor = result.get('nextCursor')
        if not cursor:
            return session, tools
        if not isinstance(cursor, str) or len(cursor) > 4000 or cursor in seen:
            raise ConnectorError('invalid_catalog', 'Server returned invalid tool pagination')
        seen.add(cursor)
    raise ConnectorError('invalid_catalog', 'Server tool pagination did not finish')


def discover_tools(definition, *, cancel=None):
    """Explicit operator action only; importing a file never contacts a server."""
    row = validate_definition(definition)
    _, tools = _connect(row, cancel=cancel, interaction=False)
    return tools


def execute_connector(params, *, cancel=None, check=None, registry=None):
    from .contract_validation import validate_contract
    operation = params.get('operation')
    if operation not in CONNECTOR_OPERATIONS:
        raise ValueError('Unknown connector operation')
    validate_contract(params, connector_schema(operation))
    registry = registry or ConnectorRegistry()
    if check:
        check()
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Connector request cancelled')
    if operation == 'connector_list':
        return dict(registry.catalog(params.get('connector_id')), ok=True, operation=operation)
    row = registry.get(params['connector_id'])
    if not row['enabled']:
        raise PermissionError('Connector is disabled; only the user can enable it in Connections')
    tool = next((tool for tool in row['tools'] if tool['name'] == params['tool'] and tool['approved']), None)
    if tool is None:
        raise PermissionError('Tool is not approved for this connector')
    from jsonschema import Draft202012Validator
    errors = list(Draft202012Validator(tool['input_schema']).iter_errors(params['arguments']))
    if errors:
        path = '/' + '/'.join(str(part) for part in errors[0].absolute_path)
        raise ConnectorError('invalid_arguments', 'Connector arguments fail ' + str(errors[0].validator) + ' at ' + path)
    fingerprint = _digest(row)
    def authorized():
        from .agent_web_policy import check_url
        if check:
            check()
        check_url(row['endpoint'], interaction=True)
        if _digest(registry.get(row['id'])) != fingerprint:
            raise PermissionError('Connector configuration changed; retry only after reviewing its current grants')
    authorized()
    from .agent_web_policy import policy_fingerprint
    key = (str(registry.root.absolute()), row['id'], fingerprint, policy_fingerprint())
    response_received = False
    try:
        with _LOCK:
            cached = _SESSIONS.get(key)
        if cached is None or cached['expires'] <= time.monotonic():
            session, remote_tools = _connect(row, cancel=cancel, check=authorized)
            by_name = {item['name']: item for item in remote_tools}
            if any(item['approved'] and (item['name'] not in by_name or item['schema_hash'] != by_name[item['name']]['schema_hash']) for item in row['tools']):
                raise ConnectorError('tool_catalog_changed', 'Server definitions differ from the approved snapshot; review them in Connections')
            cached = {'session': session, 'expires': time.monotonic() + 300}
            with _LOCK:
                # Session handles are memory-only and never exported.
                for old in list(_SESSIONS):
                    if _SESSIONS[old]['expires'] <= time.monotonic() or old[:2] == key[:2]:
                        _SESSIONS.pop(old)
                _SESSIONS[key] = cached
        authorized()
        result, _ = _request(row, 'tools/call', {'name': tool['name'], 'arguments': params['arguments']},
                            session=cached['session'], cancel=cancel, check=authorized)
        response_received = True
        if not isinstance(result.get('content', []), list) or type(result.get('isError', False)) is not bool:
            raise ConnectorError('invalid_tool_result', 'Server returned an invalid tool result', outcome_unknown=True)
        if 'output_schema' in tool:
            if 'structuredContent' not in result or not Draft202012Validator(tool['output_schema']).is_valid(result['structuredContent']):
                raise ConnectorError('invalid_tool_result', 'Server output does not match the approved output schema', outcome_unknown=True)
        # Linked resources are data, not automatically fetched; audio/images are
        # omitted from the model packet rather than expanded into base64 tokens.
        content = []
        for item in result.get('content', []):
            if not isinstance(item, dict):
                raise ConnectorError('invalid_tool_result', 'Server result content must be an object', outcome_unknown=True)
            if item.get('type') == 'text' and isinstance(item.get('text'), str):
                content.append({'type': 'text', 'text': item['text']})
            else:
                content.append({'type': str(item.get('type', 'unknown'))[:40], 'omitted': True})
        return {'ok': not result.get('isError', False), 'operation': operation, 'connector_id': row['id'],
                'tool': tool['name'], 'schema_hash': tool['schema_hash'], 'content': content,
                **({'structured_content': result['structuredContent']} if 'structuredContent' in result else {}),
                'source_is_untrusted': True, 'correctness_verified': False, 'retry_automatically': False,
                'execution_scope': 'operator_approved_remote_connector'}
    except Exception as exc:
        with _LOCK:
            _SESSIONS.pop(key, None)
        if isinstance(exc, ConnectorError):
            if response_received:
                exc.outcome_unknown = True; exc.details['outcome_unknown'] = True
            raise
        if response_received:
            raise ConnectorError('interrupted_tool_call', 'Tool call was interrupted; its remote outcome is unknown. Do not blindly retry.', outcome_unknown=True) from None
        raise

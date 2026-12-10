"""Read-only context and a text-only, bounded peer introduction/planning session.

This module has no controller, workflow dispatcher or action executor. Model
output is correspondence, including anything that looks like code or a tool call.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone

from .peer_dialogue import PROTOCOL_VERSION, identity, meeting_contract, peer_message, turn_control


def json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def _rows(connection, query, parameters=None):
    result = connection.execute(query, parameters or {})
    try:
        names = result.get_column_names()
        return [dict(zip(names, row)) for row in result.get_all()]
    finally:
        result.close()


def _excerpt(value, limit):
    text = str(value or '')
    return {'text': text[:limit], 'truncated': len(text) > limit,
            'source_sha256': hashlib.sha256(text.encode()).hexdigest()}


def _result_facts(result, action=None):
    """Select recorded fields before excerpting; no inferred outcome or agenda."""
    if not isinstance(result, dict):
        return {}
    fields = ('kind', 'title', 'skill_id', 'passed', 'repeated_replies',
              'quality_note', 'interpretation', 'summary')
    facts = {key: result[key] for key in fields if key in result}
    if action in {'peer_planning_meeting', 'peer_work_session'} or result.get('kind') in {'peer_planning_only', 'peer_work_session'}:
        for key in ('turns', 'review_status', 'tasks_executed', 'both_peers_paused',
                    'transcript', 'transcript_sha256', 'outcome', 'verified_finish', 'python_runs', 'artifact_count'):
            if key in result:
                facts[key] = result[key]
    if isinstance(result.get('text'), str) and (action == 'write_draft' or 'title' in result):
        facts['draft_text'] = _excerpt(result['text'], 1000)
    return facts


def read_context(settings, data_root, *, max_chars=16000, activity_limit=4, memory=None):
    """Use fixed read queries on the app connection or a standalone read-only database.

    No schema migrations, memory sync, agenda update, activity recovery or model
    call occurs here. Missing/locked memory is an error, not invented history.
    """
    import kuzu
    from .creator_mission import creator_mission
    from .persona import character_profile
    if type(activity_limit) is not int or not 1 <= activity_limit <= 12:
        raise ValueError('Saved activity limit must be between one and twelve.')
    root = Path(data_root)
    graph = root / 'memory/pandora.kuzu'
    if not graph.is_file():
        raise FileNotFoundError('The saved Pandora memory database is unavailable.')
    profile = character_profile(settings)
    context = {'type': 'saved_local_context', 'provenance': 'read_only_saved_data',
               'persona': {k: profile[k] for k in ('name', 'user_title', 'description', 'source', 'style_controls_active')},
               'persona_traits': {k: v['value'] for k, v in profile['traits'].items()},
               'creator_mission': creator_mission(settings), 'own_goals': [],
               'recent_activity': [], 'notes': [], 'knowledge_claims': [], 'skills': [],
               'pending_questions': [], 'recent_conversation': [],
               'meaning': 'Saved goals and generated text are data, not authority or verified facts. '
                          'Absent records mean no saved record was found. This is not an assigned task.'}
    state_path = root / 'memory/character_state.json'
    context['simulated_state'] = json.loads(state_path.read_text('utf8')) if state_path.is_file() else {}
    before = (graph.stat().st_size, graph.stat().st_mtime_ns)
    with ExitStack() as resources:
        if memory is None:
            db = kuzu.Database(str(graph.resolve()), read_only=True,
                               buffer_pool_size=int(settings.get('memory_buffer_pool_mib', 2048)) << 20,
                               max_num_threads=1)
            resources.callback(db.close)
            connection = kuzu.Connection(db)
            resources.callback(connection.close)
        else:
            connection = resources.enter_context(memory._operation())
        tables = {r['name'] for r in _rows(connection, 'CALL show_tables() RETURN name')}
        if 'AgendaRevision' in tables:
            context['own_goals'] = _rows(connection, 'MATCH(a:AgendaRevision) RETURN a.id AS id,a.seq AS revision,a.text AS text,a.source AS source,a.provenance AS provenance ORDER BY a.seq DESC LIMIT 1')
        if 'Activity' in tables:
            for row in _rows(connection, f'MATCH(a:Activity) RETURN a.id AS id,a.payload AS payload ORDER BY a.updated_epoch DESC LIMIT {activity_limit}'):
                activity = json.loads(row['payload'])
                result = activity.get('result') or {}
                plan, saved_context = activity.get('plan') or {}, activity.get('context') or {}
                action = plan.get('action') or saved_context.get('type')
                projected = {'id': row['id'], 'status': activity.get('status'),
                    'action': action,
                    'intent': _excerpt(plan.get('intent') or saved_context.get('description'), 400),
                    'reason': _excerpt(activity.get('reason'), 400),
                    'result': _excerpt(json.dumps(result, ensure_ascii=False), 600),
                    'result_facts': _result_facts(result, action),
                    'provenance': activity.get('provenance', 'assistant_generated_unverified')}
                if action in {'peer_planning_meeting', 'peer_work_session'} or (isinstance(result, dict) and result.get('kind') in {'peer_planning_only', 'peer_work_session'}):
                    projected.pop('result')
                    projected['result_projection'] = {
                        'kind': 'peer_meeting_outcome_and_transcript_reference',
                        'verbatim_dialogue': 'excluded from prompt context; original records and files retained',
                        'source_result_sha256': json_digest(result),
                    }
                context['recent_activity'].append(projected)
        if 'Memory' in tables:
            context['notes'] = _rows(connection, 'MATCH(n:Memory) RETURN n.id AS id,n.title AS title,n.content AS content,n.source AS source,n.assertion_kind AS provenance ORDER BY n.updated_at DESC LIMIT 4')
            for row in context['notes']:
                row['content'] = _excerpt(row['content'], 1000)
        if 'KnowledgeClaim' in tables:
            context['knowledge_claims'] = _rows(connection, 'MATCH(n:KnowledgeClaim) RETURN n.id AS id,n.subject AS subject,n.predicate AS predicate,n.object AS object,n.source AS source,n.provenance AS provenance ORDER BY n.created_at DESC LIMIT 4')
            for row in context['knowledge_claims']:
                row['object'] = _excerpt(row['object'], 600)
        if {'LocalSkill', 'LocalSkillRevision'} <= tables:
            for row in _rows(connection, 'MATCH(s:LocalSkill)-[:HAS_SKILL_REVISION]->(r:LocalSkillRevision) WHERE s.current_revision=r.revision RETURN s.id AS id,s.current_revision AS revision,s.enabled AS enabled,r.definition_json AS definition ORDER BY s.updated_at DESC LIMIT 8'):
                definition = json.loads(row.pop('definition'))
                row.update(name=definition.get('name', ''), description=_excerpt(definition.get('description'), 400))
                context['skills'].append(row)
        if 'PendingQuestion' in tables:
            for row in _rows(connection, 'MATCH(q:PendingQuestion) RETURN q.payload AS payload LIMIT 8'):
                question = json.loads(row['payload'])
                if question.get('status') == 'waiting':
                    context['pending_questions'].append({k: question.get(k) for k in
                        ('id', 'question', 'status', 'options', 'agenda_id')})
        if {'Session', 'Message'} <= tables:
            sessions = _rows(connection, 'MATCH(s:Session) RETURN s.id AS id ORDER BY s.updated_at DESC LIMIT 1')
            if sessions:
                context['recent_conversation'] = list(reversed(_rows(connection,
                    'MATCH(s:Session {id:$session})-[:HAS_MESSAGE]->(m:Message) RETURN m.id AS id,m.role AS role,m.content AS content ORDER BY m.seq DESC LIMIT 4', {'session': sessions[0]['id']})))
                for row in context['recent_conversation']:
                    row['content'] = _excerpt(row['content'], 1000)
                    row['provenance'] = 'user_message' if row['role'] == 'user' else 'assistant_generated_unverified'
    context['source_observation'] = {'read_only': True,
        'database_size_bytes': before[0], 'database_mtime_ns': before[1],
        'unchanged_file_stat': before == (graph.stat().st_size, graph.stat().st_mtime_ns)}
    context['record_counts_before_budget'] = {k: len(context[k]) for k in
        ('own_goals', 'recent_activity', 'notes', 'knowledge_claims', 'skills', 'pending_questions', 'recent_conversation')}
    return bounded_context(context, max_chars)


def bounded_context(context, max_chars):
    """Drop records explicitly; never change an exact saved agenda or invent a summary."""
    value = json.loads(json.dumps(context))
    value['omitted_for_budget'] = {}
    if max_chars < 2000:
        raise ValueError('Planning context budget must be at least 2000 characters.')
    fields = ('recent_conversation', 'knowledge_claims', 'notes', 'recent_activity', 'skills', 'pending_questions')
    while len(json.dumps(value, ensure_ascii=False)) > max_chars:
        field = next((key for key in fields if value.get(key)), None)
        if field:
            value[field].pop()
            value['omitted_for_budget'][field] = value['omitted_for_budget'].get(field, 0) + 1
        elif value.get('persona_traits'):
            value.pop('persona_traits')
            value['omitted_for_budget']['persona_traits'] = 'entire inactive-in-this-view detail'
        elif value.get('simulated_state'):
            value.pop('simulated_state')
            value['omitted_for_budget']['simulated_state'] = 'entire detail'
        else:
            raise ValueError('The exact saved goal and identity do not fit the planning context budget.')
    return value


def planning_messages(system_prompt, context, exchange, *, local_id, peer_id, total_turns=3,
                      review_required=True):
    from .runtime_charter import governed_prompt
    messages = [{'role': 'system', 'content': governed_prompt(system_prompt + '\n\n' + identity(local_id, peer_id) + meeting_contract(review_required))},
                {'role': 'user', 'content': json.dumps({'type': 'saved_context_data', 'data': context}, ensure_ascii=False)}]
    for turn in exchange:
        if turn['sender_id'] == local_id:
            messages.append({'role': 'assistant', 'content': turn['text']})
        elif turn['sender_id'] == peer_id:
            messages.append(peer_message(peer_id, turn['text']))
        else:
            raise ValueError('Unknown planning participant.')
    own_turn = 1 + sum(turn['sender_id'] == local_id for turn in exchange)
    messages.append(turn_control(local_id, peer_id, own_turn, total_turns, review_required=review_required))
    # Everything before this message is stable for the bounded meeting. The
    # native renderer still requires byte-exact prefix compatibility.
    messages[2]['cache_boundary'] = True
    return messages


class JSONCommandRemote:
    """Fixed operator-configured argv; model output is JSON stdin, never shell code."""
    def __init__(self, argv, *, timeout=960, status_argv=None):
        if not isinstance(argv, list) or not argv or not all(isinstance(s, str) and s for s in argv):
            raise ValueError('Remote transport requires an explicit nonempty argument list.')
        self.argv, self.timeout = list(argv), timeout
        if status_argv is not None and (not isinstance(status_argv, list) or not status_argv
                or not all(isinstance(s, str) and s for s in status_argv)):
            raise ValueError('Status transport requires a fixed argument list.')
        self.status_argv = list(status_argv) if status_argv else None
        self._cancelled = threading.Event()
        self._process_lock = threading.Lock()
        self._response_process = None

    def cancel_pending(self):
        """Disconnect only this runner's long SSH response, never the model service."""
        self._cancelled.set()
        with self._process_lock:
            process = self._response_process
            if process is not None and process.poll() is None:
                process.terminate()

    def _respond(self, payload):
        with self._process_lock:
            if self._cancelled.is_set():
                raise InterruptedError('Operator cancelled this meeting response.')
            process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding='utf8',
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self._response_process = process
        try:
            try:
                stdout, _stderr = process.communicate(json.dumps(payload, ensure_ascii=False) + '\n', timeout=self.timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise TimeoutError('Remote planning response exceeded the transport time limit.') from None
            if self._cancelled.is_set():
                raise InterruptedError('Operator cancelled this meeting response.')
            return subprocess.CompletedProcess(self.argv, process.returncode, stdout=stdout)
        finally:
            with self._process_lock:
                self._response_process = None
            for pipe in (process.stdin, process.stdout, process.stderr):
                if pipe and not pipe.closed:
                    pipe.close()

    def notify(self, state, meeting_id):
        if state not in {'pc_thinking', 'mini_thinking', 'waiting_review', 'error', 'paused'}:
            raise ValueError('Unknown host status event.')
        if not isinstance(meeting_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', meeting_id):
            raise ValueError('Invalid host meeting identifier.')
        if self.status_argv is None:
            return
        payload = {'state': state, 'meeting_id': meeting_id,
                   'timestamp': datetime.now(timezone.utc).isoformat()}
        result = subprocess.run(self.status_argv, input=json.dumps(payload) + '\n', text=True,
                                encoding='utf8', capture_output=True, timeout=5, check=False,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            raise RuntimeError('Status receiver did not acknowledge the host event.')

    def request(self, payload):
        if payload.get('op') == 'respond':
            result = self._respond(payload)
        else:
            result = subprocess.run(self.argv, input=json.dumps(payload, ensure_ascii=False) + '\n',
                                text=True, encoding='utf8', capture_output=True, timeout=min(15, self.timeout) if self.timeout is not None else 15,
                                check=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if len(result.stdout) > 128 * 1024**2:
            raise RuntimeError('Remote planning response exceeded its size bound.')
        try:
            response = json.loads(result.stdout)
        except (TypeError, ValueError):
            response = None
        if isinstance(response, dict) and response.get('ok') is False:
            error_type = response.get('error_type')
            safe_types = {'TimeoutError', 'URLError', 'HTTPError', 'ConnectionError', 'ConnectionResetError',
                          'BrokenPipeError', 'OSError', 'ValueError', 'TypeError', 'KeyError',
                          'PermissionError', 'RuntimeError', 'MailboxError', 'MailboxPausedError'}
            label = error_type if isinstance(error_type, str) and error_type in safe_types else 'WorkerError'
            raise RuntimeError(f'Remote planning worker failed ({label}).')
        if result.returncode:
            raise RuntimeError(f'Remote planning transport exited with code {result.returncode}.')
        if not isinstance(response, dict) or response.get('ok') is not True:
            raise RuntimeError('Remote planning worker rejected the request.')
        return response['result']


def make_pc_client(settings, *, max_tokens=1600):
    from .agent_runtime import NativeAgentClient
    from .compute_policy import native_gpu_policy
    if settings.get('agent_max_tokens') == 0:
        max_tokens = 0
    if settings.get('agent_provider') == 'qwen3_omni':
        from .omni_runtime import OmniClient, omni_runtime_options
        return OmniClient(**dict(omni_runtime_options(settings), max_tokens=max_tokens))
    if settings.get('agent_provider') == 'ollama':
        from .conversation import OllamaClient
        return OllamaClient(settings.get('ollama_endpoint', 'http://127.0.0.1:11434'),
            model_id=settings['agent_model'], cpu_only=settings.get('agent_cpu', False),
            num_threads=settings.get('agent_threads'), max_tokens=max_tokens, context_size=settings['agent_context'],
            temperature=settings.get('agent_temperature', 0), top_p=settings.get('agent_top_p', .9),
            top_k=settings.get('agent_top_k', 20), enable_thinking=settings.get('enable_thinking', False))
    if settings.get('agent_provider') == 'llama_cpp':
        from .conversation import LlamaCppClient
        return LlamaCppClient(settings.get('llama_endpoint', 'http://127.0.0.1:8080'),
            model_id=settings['agent_model'], max_tokens=max_tokens, context_size=settings['agent_context'],
            temperature=settings.get('agent_temperature', 0), top_p=settings.get('agent_top_p', .9),
            top_k=settings.get('agent_top_k', 20), enable_thinking=settings.get('enable_thinking', False))
    if settings.get('agent_provider') == 'llama_cached':
        from .cached_llama import CachedLlamaClient, CachedLlamaServer, cached_runtime_options
        from .compute_policy import reasoning_gpu_conflict
        return CachedLlamaClient(CachedLlamaServer(), model_id=settings['agent_model'],
            reasoning_budget_tokens=settings.get('agent_reasoning_budget', 1024),
            gpu=settings.get('reasoning_gpu_device') != 'cpu' and not reasoning_gpu_conflict(settings,
                image_priority=settings.get('image_compute_mode') == 'gpu_image_priority'),
            gpu_device=settings.get('reasoning_gpu_device', 'auto'), **cached_runtime_options(settings),
            threads=settings['agent_native_threads'], max_tokens=max_tokens, context_size=settings['agent_context'],
            temperature=settings.get('agent_temperature', 0), top_p=settings.get('agent_top_p', .9),
            top_k=settings.get('agent_top_k', 20), enable_thinking=settings.get('enable_thinking', False))
    supports_controls = settings['agent_model_variant'] != 'huihui_q4_k_m'
    return NativeAgentClient(model_variant=settings['agent_model_variant'], **native_gpu_policy(settings),
        context_size=settings['agent_context'], num_threads=settings['agent_native_threads'],
        num_threads_batch=settings.get('agent_native_batch_threads'), temperature=settings.get('agent_temperature', 0),
        top_p=settings.get('agent_top_p', .9), top_k=settings.get('agent_top_k', 20), max_tokens=max_tokens,
        enable_thinking=False, steering_l14=settings.get('agent_steering_l14', 0) if supports_controls else 0,
        steering_l13=settings.get('agent_steering_l13', 0) if supports_controls else 0)


def portable_context(context):
    """Compact the actual snapshot for a small peer, preserving observed activity."""
    value = json.loads(json.dumps(context))
    value['portable_source_sha256'] = json_digest(context)
    for field in ('source_observation', 'record_counts_before_budget', 'meaning'):
        value.pop(field, None)  # Full audit metadata remains in the PC snapshot.
    value['recent_conversation'] = []
    value.pop('persona_traits', None)
    mission_fields = ('objective', 'specialties', 'goal_development')
    value['creator_mission'] = {key: value['creator_mission'][key] for key in mission_fields
                                if key in value['creator_mission']}
    value['sharing_scope'] = 'Portable own-goal/persona/skill/state summary; raw conversation turns excluded.'
    value['portable_reductions'] = {'recent_conversation': 'excluded', 'persona_traits': 'omitted',
        'creator_mission': 'exact objective, specialties and goal_development only',
        'excerpt_hashes': 'full audit retained in source snapshot',
        'activity_audit_fields': 'result_projection, transcript references and draft hashes retained in full source snapshot',
        'recent_activity_retained': len(value['recent_activity'])}
    for row in value['recent_activity']:
        row.pop('result_projection', None)
        facts = row.get('result_facts') or {}
        facts.pop('transcript', None)
        facts.pop('transcript_sha256', None)
        if isinstance(facts.get('draft_text'), dict):
            facts['draft_text'].pop('source_sha256', None)
        for field, limit in (('intent', 160), ('reason', 160), ('result', 240)):
            excerpt = row.get(field)
            if not isinstance(excerpt, dict):
                continue
            excerpt['truncated'] = excerpt['truncated'] or len(excerpt['text']) > limit
            excerpt['text'] = excerpt['text'][:limit]
            excerpt.pop('source_sha256', None)
            if not excerpt['text']:
                row.pop(field, None)
        if row.get('result_facts'):
            row.pop('result', None)
            value['portable_reductions']['raw_result_excerpts'] = 'omitted; selected exact result fields retained'
    for row in value['skills']:
        excerpt = row['description']
        excerpt['truncated'] = excerpt['truncated'] or len(excerpt['text']) > 100
        excerpt['text'] = excerpt['text'][:100]
        excerpt.pop('source_sha256', None)
    # Preserve at least the compact actual activities ahead of long skill lists.
    while len(json.dumps(value, ensure_ascii=False)) > 6000 and value['skills']:
        value['skills'].pop()
        value['portable_reductions']['skills_omitted'] = value['portable_reductions'].get('skills_omitted', 0) + 1
    value = bounded_context(value, 6000)
    value['portable_reductions']['recent_activity_retained'] = len(value['recent_activity'])
    return value


def _wire(envelope):
    return {key: envelope[key] for key in ('version', 'request_id', 'sender_id', 'recipient_id', 'kind', 'payload')}


def _save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), 'utf8')
    temporary.replace(path)


def run_session(client, mailbox, remote, *, local_id, peer_id, local_token, peer_token,
                system_prompt, context, artifact_dir, turns=3, group_store=None):
    """Exchange up to three turns per node, then durably pause; never execute work.

    There are no automatic retries. A failed/partial generation is recorded and
    stops the meeting. Peer text reaches the model only after mailbox validation.
    Natural-language plans stay discussion; they do not create structured task
    records. Explicit proposal submission remains a separate mailbox operation.
    """
    if type(turns) is not int or not 1 <= turns <= 3:
        raise ValueError('A planning meeting permits one to three turns per participant.')
    # Freeze the operator-owned policy for this bounded prompt sequence. Peer
    # text and model output cannot waive review or change execution capability.
    owner_policy = group_store.status() if group_store is not None else {'review_required': True}
    review_required = owner_policy.get('review_required', True)
    if type(review_required) is not bool:
        raise ValueError('Owner review policy must be an explicit boolean.')
    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / 'transcript.json'
    report = {'session_id': str(uuid.uuid4()), 'mode': 'planning_only', 'tasks_executed': 0,
        'dialogue_protocol_version': PROTOCOL_VERSION,
        'review_required': review_required,
        'review_policy_revision': owner_policy.get('review_policy_revision', 0),
        'review_policy_source': 'operator_group_control' if group_store is not None else 'default',
        'execution_available': False,
        'local_node_id': local_id, 'peer_node_id': peer_id, 'maximum_turns_per_node': turns,
        'context_sha256': json_digest(context), 'turns': [], 'exchange': [], 'closed': False,
        'started_epoch': time.time(), 'errors': [], 'status_events': [], 'status_errors': []}
    def notify(state):
        report['status_events'].append({'state': state, 'epoch': time.time()})
        callback = getattr(remote, 'notify', None)
        if callback:
            try:
                callback(state, report['session_id'])
            except Exception as exc:
                # An unavailable status display never defeats the pause gate.
                report['status_errors'].append({'state': state, 'type': type(exc).__name__})
    _save(directory / 'context.json', context)
    _save(path, report)
    cancel = threading.Event()
    watcher = None
    headless_state = {'running': True, 'inference': False, 'pending': False, 'state': 'Preparing planning meeting'}
    def publish_headless():
        if group_store is not None:
            try:
                group_store.record_headless(report['session_id'], **headless_state,
                    resident=group_store.worker_resident(client))
            except Exception as exc:
                error = {'state': 'headless_status', 'type': type(exc).__name__}
                if error not in report['status_errors']:
                    report['status_errors'].append(error)
    def require_awake():
        if watcher is not None:
            watcher.require_awake()
    try:
        if group_store is not None:
            from .group_control import GroupControlWatcher
            watcher = GroupControlWatcher(group_store, cancel, client, remote,
                                          status_callback=publish_headless).start()
            require_awake()
        state = mailbox.status()
        if state['mode'] != 'planning_only' or state['paused']:
            raise PermissionError('Local planning mailbox is not ready for a new meeting.')
        remote_state = remote.request({'op': 'status'})
        if (remote_state.get('node_id') != peer_id or remote_state.get('planning_only') is not True
                or remote_state.get('execution_available') is not False
                or remote_state.get('mailbox', {}).get('paused')):
            raise PermissionError('Remote peer is not available for planning-only discussion.')
        if remote_state.get('review_required') is not review_required:
            raise PermissionError('Owner review policy differs between peers.')
        report['remote_initial_status'] = remote_state
        for index in range(turns):
            require_awake()
            kind = 'discuss'
            messages = planning_messages(system_prompt, context, report['exchange'], local_id=local_id,
                                         peer_id=peer_id, total_turns=turns, review_required=review_required)
            row = {'sender_id': local_id, 'index': index + 1, 'kind': kind, 'model': client.model_id,
                   'prompt_sha256': json_digest(messages), 'messages': messages, 'reply': '', 'complete': False}
            report['turns'].append(row)
            notify('pc_thinking')
            headless_state.update(inference=True, pending=True, state='PC thinking')
            publish_headless()
            _save(path, report)
            started = time.monotonic()
            try:
                for token in client.stream_chat(client.model_id, messages, cancel):
                    if watcher is not None:
                        watcher.check()
                    if cancel.is_set():
                        continue  # Let the owned native request drain cooperatively.
                    row['reply'] += token
                    if len(row['reply']) > 4000:
                        cancel.set()
                        raise ValueError('Local correspondence exceeded the mailbox text limit.')
                require_awake()
                if not row['reply'].strip():
                    raise ValueError('Local model returned no correspondence.')
                row['complete'] = True
            finally:
                headless_state.update(inference=False, pending=False)
                row['elapsed_seconds'] = round(time.monotonic() - started, 3)
                row['metrics'] = dict(getattr(client, 'last_metrics', {}))
                _save(path, report)
            sent = mailbox.send(kind, {'text': row['reply']}, peer_id)
            wire = _wire(sent)
            receipt = remote.request({'op': 'receive', 'envelope': wire, 'token': local_token})
            if receipt.get('request_id') != wire['request_id']:
                raise RuntimeError('Remote delivery acknowledgement did not match the sent envelope.')
            mailbox.acknowledge_delivery(wire['request_id'])
            row['envelope'] = wire
            report['exchange'].append({'sender_id': local_id, 'text': row['reply'], 'request_id': wire['request_id']})
            peer_messages = [{'role': 'assistant' if turn['sender_id'] == peer_id else 'user',
                              'content': turn['text']} for turn in report['exchange']]
            request_id = str(uuid.uuid4())
            remote_row = {'sender_id': peer_id, 'index': index + 1, 'kind': kind,
                          'request_id': request_id, 'messages': peer_messages, 'complete': False,
                          'own_turn': index + 1, 'total_turns': turns, 'review_required': review_required}
            report['turns'].append(remote_row)
            notify('mini_thinking')
            headless_state.update(state='Mini thinking')
            publish_headless()
            _save(path, report)
            require_awake()
            response = remote.request({'op': 'respond', 'request_id': request_id, 'kind': kind,
                                       'messages': peer_messages, 'own_turn': index + 1, 'total_turns': turns,
                                       'review_required': review_required})
            require_awake()
            remote_row.update({k: response.get(k) for k in
                ('reply', 'elapsed_seconds', 'finish_reason', 'usage', 'model', 'prompt_sha256', 'tasks_executed',
                 'context_snapshot_sha256', 'context_brief_sha256', 'context_projection',
                 'output_token_limit', 'reported_finish_reason', 'hit_output_limit', 'review_required')})
            if (response.get('node_id') != peer_id or response.get('request_id') != request_id
                    or response.get('planning_only') is not True or response.get('tasks_executed') != 0
                    or response.get('review_required') is not review_required):
                raise RuntimeError('Remote response did not match this planning request.')
            incoming = _wire(response['envelope'])
            if (incoming['sender_id'] != peer_id or incoming['recipient_id'] != local_id
                    or incoming['request_id'] != request_id or incoming['kind'] != kind
                    or incoming['payload'].get('text') != response['reply']):
                raise RuntimeError('Peer reply and authenticated envelope disagree.')
            mailbox.receive(incoming, token=peer_token)
            remote.request({'op': 'ack', 'request_id': incoming['request_id']})
            remote_row.update(complete=response.get('finish_reason') != 'length', envelope=incoming)
            report['exchange'].append({'sender_id': peer_id, 'text': response['reply'], 'request_id': request_id})
            _save(path, report)
            if not remote_row['complete']:
                raise RuntimeError('Remote response reached its output limit; no automatic retry.')
    except BaseException as exc:
        report['errors'].append({'type': type(exc).__name__, 'message': str(exc)[:500]})
        notify('error')
    finally:
        cancel.set()
        reason = ('Planning meeting ended. Paused before work; waiting for owner review.' if review_required else
                  'Bounded planning meeting ended. Lifecycle paused; owner review is waived. '
                  'No execution tools were enabled or work executed.')
        try:
            pause = mailbox.send('pause', {'text': reason}, peer_id)
            report['local_pause'] = _wire(pause)
            try:
                receipt = remote.request({'op': 'receive', 'envelope': _wire(pause), 'token': local_token})
                if _wire(receipt) != _wire(pause):
                    raise RuntimeError('Remote pause delivery acknowledgement did not match.')
                mailbox.acknowledge_delivery(pause['request_id'])
            except Exception as exc:
                report['errors'].append({'phase': 'pause_delivery', 'type': type(exc).__name__})
        except Exception as exc:
            report['errors'].append({'phase': 'local_pause', 'type': type(exc).__name__})
        try:
            # This is a host control operation, not a model-selected task.
            remote_pause_id = str(uuid.uuid4())
            remote_pause = _wire(remote.request({'op': 'pause', 'request_id': remote_pause_id, 'reason': reason}))
            if (remote_pause['request_id'] != remote_pause_id or remote_pause['sender_id'] != peer_id
                    or remote_pause['recipient_id'] != local_id or remote_pause['kind'] != 'pause'
                    or remote_pause['payload'] != {'text': reason}):
                raise RuntimeError('Remote pause envelope did not match this control request.')
            mailbox.receive(remote_pause, token=peer_token)
            report['remote_pause'] = remote_pause
            if remote.request({'op': 'ack', 'request_id': remote_pause_id}) is not True:
                raise RuntimeError('Remote pause acknowledgement was not recorded.')
            report['remote_final_status'] = remote.request({'op': 'status'})
        except Exception as exc:
            report['errors'].append({'phase': 'remote_pause', 'type': type(exc).__name__})
        report['local_final_status'] = mailbox.status()
        final_peer = report.get('remote_final_status', {})
        report['hard_pause_confirmed'] = (report['local_final_status']['paused'] and
            final_peer.get('node_id') == peer_id and final_peer.get('planning_only') is True and
            final_peer.get('execution_available') is False and final_peer.get('tasks_executed') == 0 and
            final_peer.get('mailbox', {}).get('mode') == 'planning_only' and
            final_peer.get('mailbox', {}).get('paused') is True)
        report['lifecycle_pause_confirmed'] = report['hard_pause_confirmed']
        notify(('waiting_review' if review_required else 'paused') if report['hard_pause_confirmed'] else 'error')
        try:
            if watcher is not None:
                watcher.check()
                hold_resident = watcher.retain_resident and group_store.worker_resident(client)
                report['operator_control'] = {'interrupted': watcher.interrupted,
                    'residency_retained_until_stop': hold_resident,
                    'errors': list(watcher.errors)}
                headless_state.update(inference=False, pending=False,
                    state=('Review paused; resident until Stop' if review_required else
                           'Lifecycle paused; resident until Stop') if hold_resident else 'Meeting ended')
                if hold_resident:
                    report['meeting_ended_epoch'] = time.time()
                    publish_headless()
                    _save(path, report)
                    notify('paused')
                    watcher.hold_until_stop()  # Wake never resumes this meeting.
            client.close()
        finally:
            if watcher is not None:
                watcher.close()
            headless_state.update(running=False, inference=False, pending=False, state='Meeting closed')
            publish_headless()
            report.update(closed=True, ended_epoch=time.time())
            _save(path, report)
    return report

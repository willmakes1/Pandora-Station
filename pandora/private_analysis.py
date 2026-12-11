"""Private file conversation: no normal chat, tool executor or memory writes."""
from contextlib import ExitStack
from urllib.parse import urlsplit


class PrivateRequest:
    """One GUI-reserved request, released even if canceled before dispatch."""
    def __init__(self, controller, settings):
        self.controller, self.settings = controller, settings
        self.used = False
        self.closed = False

    def answer(self, session, question, cancel):
        if self.closed or self.used:
            raise RuntimeError('This private request has already finished.')
        self.used = True
        return answer_private(self.controller, session, question, cancel, _request=self)

    def close(self):
        if getattr(self.controller, '_private_analysis_request', None) is self:
            self.controller._private_analysis_request = None
            self.controller._private_analysis_active = False
        self.closed = True


def prepare_private_request(controller):
    """Called on Qt before dispatch: snapshot settings and reserve model admission."""
    from .vision_defaults import vision_model_key, resolve_settings_vision
    if controller is None or getattr(controller, '_closed', False):
        raise RuntimeError('Open Pandora before private analysis.')
    if getattr(controller, '_private_analysis_active', False):
        raise RuntimeError('Another private analysis is still running.')
    idle = getattr(controller, 'idle', None)
    workers = (getattr(controller, 'job', None), getattr(controller, 'image_job', None),
               getattr(getattr(controller, 'code_assist_service', None), 'worker', None))
    if (any(worker is not None and worker.is_alive() for worker in workers)
            or (idle is not None and idle.working())
            or any(getattr(controller, flag, False) for flag in
                   ('recording', 'live_active', '_image_mode_switching', 'external_training_path', '_deactivation', '_recovery'))):
        raise RuntimeError('Wait for the current agent activity to finish, or pause it before private analysis.')
    settings = dict(controller.current(), agent_strata_prompt_cache=False)
    model = vision_model_key(settings)
    observer = resolve_settings_vision(settings).get('visual_observer_model', '')
    if model.startswith('ollama:') or observer.startswith('ollama:'):
        try:
            endpoint = urlsplit(settings.get('ollama_endpoint', 'http://127.0.0.1:11434'))
            valid = (endpoint.scheme in ('http', 'https') and endpoint.hostname in ('localhost', '127.0.0.1', '::1')
                     and endpoint.username is None and endpoint.password is None and endpoint.port != 0)
        except ValueError:
            valid = False
        if not valid:
            raise RuntimeError('Private file analysis requires a local Ollama endpoint, not a remote server.')
    request = PrivateRequest(controller, settings)
    controller._private_analysis_request = request
    controller._private_analysis_active = True
    return request


def answer_private(controller, session, question, cancel, *, _request=None):
    from .agent_runtime import planning_reasoning
    from .generation_diagnostics import private_generation_scope
    from .trial_models import build_client, trial_model_catalog, _structured_text
    from .vision_defaults import vision_model_key
    from .structured_json import parse_structured_json
    from jsonschema import Draft202012Validator
    request = _request or prepare_private_request(controller)
    client = None
    prepared = False
    try:
        settings = request.settings
        if cancel.is_set() or getattr(controller, '_closed', False):
            raise InterruptedError('Private analysis cancelled.')
        model = vision_model_key(settings)
        schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}},
                  'required': ['answer'], 'additionalProperties': False}
        messages = session.messages(question)
        with private_generation_scope(), planning_reasoning(False), ExitStack() as resources:
            prepared = True
            # The shared observer identity does not include prompt-cache policy.
            # Retire it before processing private pixels so a resident worker
            # cannot retain its ordinary cache settings for this request.
            observer = getattr(controller, '_chat_image_observer', None)
            if observer is not None:
                observer.close()
            messages, _ = controller._prepare_chat_images(settings, messages, cancel)
            if messages is None or cancel.is_set():
                raise InterruptedError('Private analysis cancelled.')
            # Turn text-only multimodal containers into ordinary text messages.
            for row in messages:
                if isinstance(row.get('content'), list) and all(part.get('type') == 'text' for part in row['content']):
                    row['content'] = '\n'.join(part['text'] for part in row['content'])
            catalog = trial_model_catalog(settings, include_ollama=model.startswith('ollama:'))
            capabilities = next((row for row in catalog if row['id'] == model), None)
            client = build_client(settings, model, resources=resources,
                reasoning_client=controller.reasoning_client, capabilities=capabilities)
            if any(isinstance(row.get('content'), list) for row in messages):
                stream = client.stream_structured_chat(model, messages, cancel, response_schema=schema)
            else:
                stream = _structured_text(client, model, messages, cancel, schema, thinking=False)
            try:
                raw = ''.join(stream)
            finally:
                if callable(getattr(stream, 'close', None)):
                    stream.close()
            if cancel.is_set():
                raise InterruptedError('Private analysis cancelled.')
            value = parse_structured_json(raw).value
            Draft202012Validator(schema).validate(value)
            session.record_turn(question, value['answer'])
            return value['answer']
    finally:
        try:
            try:
                if client is not None:
                    # Dispose worker caches; the file conversation remains only
                    # in the private session until Clear/Close.
                    raw_client = getattr(client, 'client', client)
                    raw_client.last_generation_text = ''
                    server = getattr(raw_client, 'server', None)
                    if server is not None:
                        server.close()
                    elif callable(getattr(raw_client, 'unload', None)):
                        raw_client.unload(getattr(raw_client, 'model_id', model).removeprefix('ollama:'))
                    elif callable(getattr(raw_client, 'close', None)):
                        raw_client.close()
            finally:
                if client is not None:
                    controller.resident_reasoning = None
                observer = getattr(controller, '_chat_image_observer', None)
                if prepared and observer is not None:
                    observer.close()
        finally:
            request.close()

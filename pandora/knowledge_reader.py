"""Select a user-configured export or an optional private, read-only adapter."""
from importlib import import_module
from . import knowledge_bridge
from .knowledge_bridge import KnowledgeReadError

try:
    _private = import_module('.private_knowledge_reader', __package__)
except ModuleNotFoundError as exc:
    if exc.name != __package__ + '.private_knowledge_reader':
        raise

    _private = None


class ExternalKnowledgeReader:
    def __init__(self, root=None):
        from .config import PROFILE_ID
        self._private = (_private.ExternalKnowledgeReader(root)
                         if _private is not None and PROFILE_ID == 'legacy' else None)
        self._public = knowledge_bridge.KnowledgeBridgeReader()

    def _reader(self):
        # Configuration is checked at the next read; switching sources does not
        # require restarting an agent. A disabled saved source never falls back.
        if knowledge_bridge.setup_status().get('settings_saved'):
            return self._public
        return self._private or self._public

    def status(self):
        return self._reader().status()

    def search(self, *args, cancel=None, **kwargs):
        reader = self._reader()
        if cancel is not None and cancel.is_set():
            raise KnowledgeReadError('Knowledge search was cancelled.')
        try:
            if reader is self._public:
                return reader.search(*args, cancel=cancel, **kwargs)
            return reader.search(*args, **kwargs)
        except RuntimeError as exc:
            if isinstance(exc, KnowledgeReadError):
                raise
            if _private is not None and isinstance(exc, _private.KnowledgeReadError):
                raise KnowledgeReadError(str(exc)) from None
            raise

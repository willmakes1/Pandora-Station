"""Owner-managed browser credentials: session memory or Windows Credential Manager.

No file storage, settings mirrors, tool writes, plaintext fallback or automatic
imports. Public metadata never contains a username, password, or URL query.
"""
import ctypes
from ctypes import wintypes
import json
import re
import sys
import threading
import uuid

from .agent_web_policy import normalize_url
from .email_settings import WindowsCredentialStore


_ID = re.compile(r'credential-[a-f0-9]{32}\Z')
from .config import PROFILE_ID
_SERVICE = 'PandoraStation/Browser' if PROFILE_ID == 'legacy' else 'PandoraStation/Profiles/' + PROFILE_ID + '/Browser'
_PREFIX = _SERVICE + '/'


def _origin(url):
    try:
        clean, host = normalize_url(url)
    except ValueError as exc:
        raise ValueError('Credentials require a public HTTPS origin on port 443') from exc
    return clean, 'https://' + host


class WindowsBrowserCredentialStore(WindowsCredentialStore):
    max_bytes = 2560

    def _target(self, identifier):
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise ValueError('Invalid browser credential identifier')
        return _PREFIX + identifier

    def list_ids(self):
        api, Credential = self._api()
        pointer = ctypes.POINTER(ctypes.POINTER(Credential))()
        count = wintypes.DWORD()
        api.CredEnumerateW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
                                      ctypes.POINTER(wintypes.DWORD),
                                      ctypes.POINTER(ctypes.POINTER(ctypes.POINTER(Credential)))]
        api.CredEnumerateW.restype = wintypes.BOOL
        if not api.CredEnumerateW(_PREFIX + '*', 0, ctypes.byref(count), ctypes.byref(pointer)):
            if ctypes.get_last_error() == 1168:
                return []
            raise RuntimeError('Windows could not list saved browser credentials')
        try:
            identifiers = []
            for index in range(count.value):
                target = pointer[index].contents.TargetName or ''
                identifier = target[len(_PREFIX):] if target.startswith(_PREFIX) else ''
                if _ID.fullmatch(identifier):
                    identifiers.append(identifier)
            return identifiers
        finally:
            api.CredFree(pointer)


class MacOSBrowserCredentialStore:
    """Use the explicit macOS Keychain backend, never an environment fallback."""
    max_bytes = None
    service = _SERVICE

    def __init__(self):
        self._backend = None
        if sys.platform == 'darwin':
            try:
                from keyring.backends.macOS import Keyring
                self._backend = Keyring()
            except ImportError:
                pass

    @property
    def available(self):
        return self._backend is not None

    def _require(self):
        if self._backend is None:
            raise RuntimeError('The macOS Keychain backend is unavailable; use session-only credentials')
        return self._backend

    def list_ids(self):
        raw = self._require().get_password(self.service, 'index')
        if raw is None:
            return []
        try:
            values = json.loads(raw)
            if not isinstance(values, list) or any(not isinstance(v, str) or not _ID.fullmatch(v) for v in values):
                raise ValueError()
            return list(dict.fromkeys(values))
        except (ValueError, TypeError) as exc:
            raise ValueError('Saved browser credential index is invalid') from exc

    def get(self, identifier):
        return self._require().get_password(self.service, identifier)

    def set(self, identifier, value):
        backend = self._require()
        identifiers = self.list_ids()
        backend.set_password(self.service, identifier, value)
        if identifier not in identifiers:
            try:
                backend.set_password(self.service, 'index', json.dumps([*identifiers, identifier]))
            except Exception:
                backend.delete_password(self.service, identifier)
                raise

    def delete(self, identifier):
        backend = self._require()
        identifiers = self.list_ids()
        if backend.get_password(self.service, identifier) is not None:
            backend.delete_password(self.service, identifier)
        if identifier in identifiers:
            backend.set_password(self.service, 'index', json.dumps([value for value in identifiers if value != identifier]))


class SessionCredentialVault:
    """Only the owner credential dialog may add, edit, or remove credentials."""
    def __init__(self, store=None):
        self._entries = {}
        self._store = store if store is not None else (
            MacOSBrowserCredentialStore() if sys.platform == 'darwin' else WindowsBrowserCredentialStore())
        self._lock = threading.RLock()

    @property
    def persistent_available(self):
        return bool(self._store.available)

    def _saved(self, identifier):
        if not self.persistent_available:
            return None
        try:
            raw = self._store.get(identifier)
            if raw is None:
                return None
            value = json.loads(raw)
            clean, origin = _origin(value['url'])
            if (origin != value.get('origin') or not isinstance(value.get('username'), str)
                    or not value['username'] or not isinstance(value.get('password'), str)
                    or not value['password'] or not isinstance(value.get('label'), str)):
                raise ValueError()
            return dict(url=clean, origin=origin, username=value['username'], password=value['password'],
                        label=value['label'], storage='os_credential_store')
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError('Saved browser credential is invalid; remove or replace it in Session Credentials') from exc

    def _entry(self, identifier):
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise ValueError('Invalid browser credential identifier')
        entry = self._entries.get(identifier) or self._saved(identifier)
        if entry is None:
            raise ValueError('Session credential is unavailable or was cleared')
        return entry

    @staticmethod
    def _public(identifier, entry):
        return dict(id=identifier, origin=entry['origin'], label=entry['label'], storage=entry['storage'])

    def add_credential(self, url, username, password, label='', remember=False, id=None):
        clean, origin = _origin(url)
        if (not isinstance(username, str) or not isinstance(password, str)
                or not username or not password or len(username) > 65536 or len(password) > 65536):
            raise ValueError('A username and password are required, each at most 65536 characters')
        if not isinstance(label, str) or len(label) > 300 or any(ord(c) < 32 for c in label):
            raise ValueError('Credential label must contain at most 300 characters without control characters')
        if type(remember) is not bool:
            raise ValueError('Remember must be an explicit checkbox value')
        if remember and not self.persistent_available:
            raise RuntimeError('Secure OS credential storage is unavailable; use a session-only credential')
        identifier = id or 'credential-' + uuid.uuid4().hex
        with self._lock:
            previous = self._entry(identifier) if id is not None else None
            entry = dict(url=clean, origin=origin, username=username, password=password,
                         label=label, storage='os_credential_store' if remember else 'session')
            if remember:
                # Windows' per-entry limit is checked before an old entry changes.
                encoded = json.dumps(entry, ensure_ascii=False)
                maximum = getattr(self._store, 'max_bytes', None)
                if maximum is not None and len(encoded.encode('utf-16-le')) > maximum:
                    raise ValueError('Credential exceeds the operating-system vault entry size; use session-only storage')
                self._store.set(identifier, encoded)
                self._entries.pop(identifier, None)
            else:
                if previous and previous['storage'] == 'os_credential_store':
                    self._store.delete(identifier)
                self._entries[identifier] = entry
            return self._public(identifier, entry)

    def update_credential(self, identifier, *, url=None, username=None, password=None, label=None, remember=None):
        with self._lock:
            previous = self._entry(identifier)
            target = previous['url'] if url is None else url
            _, origin = _origin(target)
            if origin != previous['origin'] and (not username or not password):
                raise ValueError('Changing the website requires an explicit new username and password')
            return self.add_credential(target, username or previous['username'], password or previous['password'],
                label=previous['label'] if label is None else label,
                remember=previous['storage'] == 'os_credential_store' if remember is None else remember,
                id=identifier)

    def list_credentials(self):
        with self._lock:
            result = [self._public(key, value) for key, value in self._entries.items()]
            if self.persistent_available:
                for identifier in self._store.list_ids():
                    if identifier not in self._entries:
                        entry = self._saved(identifier)
                        if entry is not None:
                            result.append(self._public(identifier, entry))
            return result

    def resolve_credential(self, identifier, url):
        _, origin = _origin(url)
        with self._lock:
            entry = self._entry(identifier)
            if entry['origin'] != origin:
                raise PermissionError('Session credential is bound to a different HTTPS origin')
            return {key: entry[key] for key in ('url', 'origin', 'username', 'password')}

    resolve = resolve_credential

    def delete(self, identifier):
        with self._lock:
            entry = self._entry(identifier)
            if entry['storage'] == 'os_credential_store':
                self._store.delete(identifier)
            removed = self._entries.pop(identifier, None)
            if removed:
                removed.clear()

    def clear(self, include_persistent=False):
        with self._lock:
            if include_persistent and self.persistent_available:
                for identifier in self._store.list_ids():
                    self._store.delete(identifier)
            for value in self._entries.values():
                value.clear()
            self._entries.clear()


_CREDENTIAL_VAULT = SessionCredentialVault()


def get_credential_vault():
    return _CREDENTIAL_VAULT


def add_credential(url, username, password, label='', remember=False, id=None):
    return _CREDENTIAL_VAULT.add_credential(url, username, password, label, remember, id)


def list_credentials():
    return _CREDENTIAL_VAULT.list_credentials()


def resolve_credential(identifier, url):
    return _CREDENTIAL_VAULT.resolve_credential(identifier, url)


def clear_credentials(include_persistent=False):
    _CREDENTIAL_VAULT.clear(include_persistent=include_persistent)

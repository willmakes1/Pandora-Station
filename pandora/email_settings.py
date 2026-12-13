"""User-managed mail settings; passwords stay in the OS credential vault.

This module is not an agent tool. Account configuration is deliberately separate
from persona/config mirrors, knowledge, workflows and portable Harness exports.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from email.headerregistry import Address
import json
import os
import re
import sys
import uuid

from . import config
from .owned_trash import _clean

DEFAULTS = dict(host='', port=465, security='ssl', username='', sender='', recipient='', enabled=False)
FIELDS = frozenset(DEFAULTS)
_ID = re.compile(r'[a-f0-9]{32}\Z')


def settings_path():
    return _clean(config.DATA / 'private_integrations' / 'email.json', directory=False)


def is_configured():
    return settings_path().is_file()


class WindowsCredentialStore:
    """Direct Credential Manager access; no plaintext or fallback keyring."""
    @property
    def available(self):
        return os.name == 'nt'

    def _api(self):
        if not self.available:
            raise RuntimeError('Email credentials require Windows Credential Manager on this installation.')
        class Credential(ctypes.Structure):
            _fields_ = [('Flags', wintypes.DWORD), ('Type', wintypes.DWORD),
                        ('TargetName', wintypes.LPWSTR), ('Comment', wintypes.LPWSTR),
                        ('LastWritten', wintypes.FILETIME), ('CredentialBlobSize', wintypes.DWORD),
                        ('CredentialBlob', ctypes.POINTER(ctypes.c_ubyte)), ('Persist', wintypes.DWORD),
                        ('AttributeCount', wintypes.DWORD), ('Attributes', ctypes.c_void_p),
                        ('TargetAlias', wintypes.LPWSTR), ('UserName', wintypes.LPWSTR)]
        api = ctypes.WinDLL('Advapi32.dll', use_last_error=True)
        api.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(Credential))]
        api.CredReadW.restype = wintypes.BOOL
        api.CredWriteW.argtypes = [ctypes.POINTER(Credential), wintypes.DWORD]
        api.CredWriteW.restype = wintypes.BOOL
        api.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        api.CredDeleteW.restype = wintypes.BOOL
        api.CredFree.argtypes = [ctypes.c_void_p]
        api.CredFree.restype = None
        return api, Credential

    def _target(self, identifier):
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise ValueError('Invalid email credential identifier.')
        return 'PandoraStation/Email/' + identifier

    def get(self, identifier):
        api, Credential = self._api()
        pointer = ctypes.POINTER(Credential)()
        if not api.CredReadW(self._target(identifier), 1, 0, ctypes.byref(pointer)):
            if ctypes.get_last_error() == 1168:
                return None
            raise RuntimeError('Windows could not read the saved email credential.')
        try:
            return ctypes.string_at(pointer.contents.CredentialBlob,
                                    pointer.contents.CredentialBlobSize).decode('utf-16-le')
        finally:
            api.CredFree(pointer)

    def set(self, identifier, password):
        api, Credential = self._api()
        raw = password.encode('utf-16-le')
        if not raw or len(raw) > 2560:
            raise ValueError('The email credential is empty or too long for the Windows vault.')
        blob = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        value = Credential(Type=1, TargetName=self._target(identifier), CredentialBlobSize=len(raw),
                           CredentialBlob=blob, Persist=2, UserName='Pandora email')
        try:
            if not api.CredWriteW(ctypes.byref(value), 0):
                raise RuntimeError('Windows could not save the email credential.')
        finally:
            ctypes.memset(blob, 0, len(raw))

    def delete(self, identifier):
        api, _ = self._api()
        if not api.CredDeleteW(self._target(identifier), 1, 0) and ctypes.get_last_error() != 1168:
            raise RuntimeError('Windows could not remove the email credential.')


class MacOSCredentialStore:
    """Use only the explicit Keychain backend; no environment/plaintext fallback."""
    def __init__(self):
        self._backend = None
        if sys.platform == 'darwin':
            try:
                from keyring.backends.macOS import Keyring
                self._backend = Keyring()
            except ImportError:
                pass
        self.service = ('PandoraStation/Email' if config.PROFILE_ID == 'legacy' else
                        'PandoraStation/Profiles/' + config.PROFILE_ID + '/Email')

    @property
    def available(self):
        return self._backend is not None

    def _require(self, identifier):
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise ValueError('Invalid email credential identifier.')
        if self._backend is None:
            raise RuntimeError('The macOS Keychain backend is unavailable; rerun desktop setup.')
        return self._backend

    def get(self, identifier):
        backend = self._require(identifier)
        try:
            return backend.get_password(self.service, identifier)
        except Exception as exc:
            raise RuntimeError('macOS Keychain could not read the email credential.') from exc

    def set(self, identifier, password):
        if not isinstance(password, str) or not password or len(password.encode('utf-8')) > 8192:
            raise ValueError('The email credential is empty or too long for the local vault.')
        backend = self._require(identifier)
        try:
            backend.set_password(self.service, identifier, password)
        except Exception as exc:
            raise RuntimeError('macOS Keychain could not save the email credential.') from exc

    def delete(self, identifier):
        backend = self._require(identifier)
        try:
            if backend.get_password(self.service, identifier) is not None:
                backend.delete_password(self.service, identifier)
        except Exception as exc:
            raise RuntimeError('macOS Keychain could not remove the email credential.') from exc


_vault = MacOSCredentialStore() if sys.platform == 'darwin' else WindowsCredentialStore()


def _address(value):
    if not isinstance(value, str) or not value or len(value) > 254 or any(c in value for c in '\r\n\t ,;<>'):
        raise ValueError('Use a single email address without a display name.')
    try:
        value.encode('ascii')
        parsed = Address(addr_spec=value)
        if not parsed.username or not parsed.domain or parsed.addr_spec != value:
            raise ValueError()
    except (ValueError, UnicodeError):
        raise ValueError('Use a valid single email address.') from None
    return value


def validate_settings(values):
    if not isinstance(values, dict) or set(values) - FIELDS - {'credential_id'}:
        raise ValueError('Unsupported email setting.')
    data = dict(DEFAULTS, **{k: v for k, v in values.items() if k in FIELDS})
    if (not isinstance(data['host'], str) or len(data['host']) > 253 or
            not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?', data['host'])):
        raise ValueError('Enter the SMTP server hostname, without a URL or path.')
    if type(data['port']) is not int or not 1 <= data['port'] <= 65535:
        raise ValueError('SMTP port must be between 1 and 65535.')
    if data['security'] not in ('ssl', 'starttls'):
        raise ValueError('SMTP requires TLS: choose SSL/TLS or STARTTLS.')
    if (not isinstance(data['username'], str) or not data['username'] or len(data['username']) > 320 or
            any(ord(c) < 32 for c in data['username'])):
        raise ValueError('Enter the SMTP account username.')
    if type(data['enabled']) is not bool:
        raise ValueError('Email account enabled must be a checkbox value.')
    data['sender'] = _address(data['sender'])
    data['recipient'] = _address(data['recipient'])
    return data


def load_settings():
    path = settings_path()
    if not path.is_file():
        return dict(DEFAULTS)
    try:
        if path.stat().st_size > 8192:
            raise ValueError()
        raw = json.loads(path.read_text('utf-8'))
        result = validate_settings(raw)
        identifier = raw.get('credential_id', '')
        if identifier and not _ID.fullmatch(identifier):
            raise ValueError()
        return dict(result, credential_id=identifier)
    except (OSError, ValueError, TypeError):
        raise ValueError('Saved email configuration is invalid; reconfigure or remove it in Email settings.') from None


def save_settings(values, password=None):
    data = validate_settings(values)
    try:
        previous = load_settings()
    except ValueError:
        # An explicit GUI save may repair a malformed file. Do not trust a
        # credential identifier extracted from an invalid document.
        previous = dict(DEFAULTS)
    identifier = previous.get('credential_id', '')
    if password is not None and not isinstance(password, str):
        raise ValueError('Email credential must be text.')
    changed_account = any(previous.get(k) != data[k] for k in ('host', 'username'))
    if identifier and changed_account and not password:
        raise ValueError('Enter a new app password when changing the SMTP server or account.')
    new_identifier = identifier
    if password:
        new_identifier = uuid.uuid4().hex
        _vault.set(new_identifier, password)
    elif data['enabled'] and (not identifier or not _vault.get(identifier)):
        raise ValueError('Save an app password before enabling this email account.')
    data['credential_id'] = new_identifier
    try:
        path = settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        config.atomic_json(path, data, durable=True)
    except Exception:
        if password:
            _vault.delete(new_identifier)
        raise
    if password and identifier and identifier != new_identifier:
        _vault.delete(identifier)
    return dict(data)


def remove_settings():
    try:
        previous = load_settings()
    except ValueError:
        previous = {}
    identifier = previous.get('credential_id')
    if identifier:
        _vault.delete(identifier)
    settings_path().unlink(missing_ok=True)


def setup_status():
    result = {'provider': 'smtp', 'can_send': False, 'owner_configured': False,
              'enabled': False, 'settings_saved': True, 'password_stored': False, 'credential_store_available': _vault.available,
              'recipient_count': 0, 'owner_only': True, 'automatic_retry': False}
    try:
        result['settings_saved'] = is_configured()
        data = load_settings()
        if not data['host']:
            return result
        result.update(owner_configured=True, enabled=data['enabled'], recipient_count=1)
        identifier = data.get('credential_id')
        result['password_stored'] = bool(identifier and _vault.available and _vault.get(identifier))
        result['can_send'] = data['enabled'] and result['password_stored']
    except (ValueError, OSError, RuntimeError):
        result['error'] = 'Email setup needs attention in Email settings.'
    return result


def test_connection():
    """Authenticate over verified TLS; never issue MAIL, RCPT or DATA."""
    from .email_transport import check_connection
    return check_connection()

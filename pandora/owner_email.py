"""Owner-only mail through a fixed KairoGraph bridge; no recipient or host paths.

Only owned graph assets and hash-checked files from the configured VM are staged.
Durable content receipts and bridge idempotency survive cancellation and restart.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import threading

from .config import ROOT
from .drafts import owned_root
from .owned_trash import _clean

MAX_BYTES = 10_000_000
MAX_FILES = 8
EXTENSIONS = frozenset({'.txt', '.md', '.csv', '.pdf', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.docx', '.xlsx', '.pptx'})
IMAGE_EXTENSIONS = frozenset({'.png', '.jpg', '.jpeg', '.gif', '.webp'})
_LOCK = threading.RLock()
_KEY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,159}\Z')


def _text(value, label, maximum):
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum or
            any(ord(c) < 32 and c not in '\n\r\t' for c in value)):
        raise ValueError(f'{label} must be nonempty text of at most {maximum} characters.')
    return value


def validate_email_request(params):
    if not isinstance(params, dict):
        raise ValueError('email_owner parameters must be an object.')
    operation = params.get('operation')
    if operation == 'status':
        if set(params) not in ({'operation'}, {'operation', 'receipt_id'}):
            raise ValueError('Email status accepts only an optional observed receipt_id.')
        if 'receipt_id' in params and (not isinstance(params['receipt_id'], str) or not _KEY.fullmatch(params['receipt_id'])):
            raise ValueError('Use an observed email receipt_id.')
        return dict(params)
    if operation != 'send' or not {'operation', 'subject', 'body'} <= set(params) <= {'operation', 'subject', 'body', 'attachments'}:
        raise ValueError('Email send requires operation, subject, body and optional attachments; recipients and host paths are not accepted.')
    _text(params['subject'], 'Email subject', 160)
    if '\r' in params['subject'] or '\n' in params['subject']:
        raise ValueError('Email subject must be one line.')
    _text(params['body'], 'Email body', 20_000)
    attachments = params.get('attachments', [])
    if not isinstance(attachments, list) or len(attachments) > MAX_FILES:
        raise ValueError('Email accepts at most eight attachments, including inline images.')
    result = dict(params, attachments=[])
    for item in attachments:
        if not isinstance(item, dict) or type(item.get('inline', False)) is not bool:
            raise ValueError('Invalid attachment descriptor.')
        source = item.get('source')
        required = {'source', 'area', 'path', 'sha256'} if source == 'vm' else {'source', 'id'}
        if not isinstance(source, str) or source not in {'image', 'draft', 'vm'} or not required <= set(item) <= required | {'inline'}:
            raise ValueError('Attachments use an owned image/draft ID or VM area/path/observed sha256.')
        if source == 'vm':
            from .mini_workspace_view import workspace_path
            if not isinstance(item['area'], str) or item['area'] not in {'work', 'data'}:
                raise ValueError('VM attachment area must be work or data.')
            workspace_path(item['path'])
            if not isinstance(item['sha256'], str) or not re.fullmatch('[a-f0-9]{64}', item['sha256']):
                raise ValueError('Inspect the VM file first and supply its actual SHA256.')
        else:
            _text(item['id'], 'Owned attachment ID', 100)
            if source == 'draft' and item.get('inline'):
                raise ValueError('Only images can be inline.')
        result['attachments'].append(dict(item))
    return result


def bridge(request):
    """One fixed local program; no shell, model-selected command or credentials."""
    folder = _clean(ROOT.parent / 'KairoGraph', directory=True)
    interpreter = _clean(folder / '.venv' / 'Scripts' / 'python.exe', directory=False)
    if not interpreter.is_file():
        raise RuntimeError('The local KairoGraph email bridge environment is unavailable.')
    try:
        result = subprocess.run([str(interpreter), '-m', 'kairograph.owner_email_bridge'],
            input=json.dumps(request, ensure_ascii=False), text=True, encoding='utf-8',
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=str(folder),
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('Email delivery status is unknown after the bridge timed out; check the receipt instead of sending again.') from exc
    try:
        value = json.loads(result.stdout)
    except (ValueError, TypeError) as exc:
        raise RuntimeError('Email bridge returned no valid receipt; delivery is unconfirmed.') from exc
    if not isinstance(value, dict):
        raise RuntimeError('Email bridge returned an invalid receipt.')
    # Do not forward arbitrary stderr, local paths, SMTP config or recipients.
    keys = {'ok', 'receipt_id', 'idempotency_key', 'status', 'subject', 'created_at', 'updated_at', 'sent_at',
            'error', 'attachments', 'inline_images', 'message_id', 'can_send', 'owner_configured',
            'recipient_count', 'max_attachment_bytes', 'max_files', 'allowed_extensions',
            'delivery', 'inbox_delivery_confirmed', 'automatic_retry', 'owner_only'}
    return {key: value[key] for key in keys if key in value}


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Email cancelled before delivery; existing receipts remain available.')


def _source_bytes(item, memory, cancel, vm_client):
    _cancelled(cancel)
    source = item['source']
    if source == 'draft':
        from .drafts import get_draft
        draft = get_draft(memory, item['id'])
        if draft is None:
            raise ValueError('Email attachments require an existing completed public draft.')
        return item['id'] + '.txt', draft['text'].encode('utf-8')
    if source == 'image':
        from .reference_library import _source
        path = _clean(memory.resolve_owned_image(item['id']), directory=False)
        with _source(path, path.parent, cancel) as (stream, key):
            if key[2] > MAX_BYTES:
                raise ValueError('Email attachment exceeds the 10 MB combined limit.')
            data = stream.read(MAX_BYTES + 1)
        return path.name, data
    from .vm_file_client import VMFileClient
    client = vm_client if vm_client is not None else VMFileClient()
    size, data = client.read(client.default_workspace, item['area'], item['path'], maximum=MAX_BYTES)
    if size != len(data) or size > MAX_BYTES:
        raise ValueError('VM attachment is too large or its read was incomplete.')
    if hashlib.sha256(data).hexdigest() != item['sha256']:
        raise ValueError('VM attachment changed since inspection; inspect its current hash before emailing.')
    return Path(item['path']).name, data


def _attachment(name, data, inline):
    from .asset_import import safe_asset_name
    suffix = Path(name).suffix.lower()
    if suffix not in EXTENSIONS or inline and suffix not in IMAGE_EXTENSIONS:
        raise ValueError('Unsupported email attachment type; use a supported image, text, PDF or Office document.')
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Empty or oversized email attachment.')
    # The bridge also validates content. In particular, do not disguise a ZIP
    # export as text/PDF; genuine Office containers get its structural checks.
    if data.startswith((b'MZ', b'\x7fELF', b'Rar!', b'7z\xbc\xaf\x27\x1c')) or (
            data.startswith((b'PK\x03\x04', b'PK\x05\x06', b'PK\x07\x08')) and suffix not in {'.docx', '.xlsx', '.pptx'}):
        raise ValueError('Executables and renamed archives cannot be emailed.')
    display = safe_asset_name(name)
    stem = Path(display).stem
    if not re.match(r'\w', stem):
        stem = 'asset_' + stem
    # The delivery bridge accepts 120-character display names. Preserve the
    # extension while shortening long VM filenames; source files stay intact.
    display = stem[:120 - len(suffix)] + suffix
    return {'name': display, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'inline': inline}


def execute_email(params, *, memory, activity_id, cancel=None, storage=None, vm_client=None, send_bridge=None):
    """Return a real receipt; activity dispatch persists it in the owned graph."""
    params = validate_email_request(params)
    invoke = send_bridge or bridge
    data_root = owned_root(memory)
    if data_root is None:
        raise ValueError('This memory store has no owned email staging directory.')
    root = _clean(data_root / 'owner_email_outbox', directory=True)
    receipts = _clean(root / 'receipts', directory=True)
    if params['operation'] == 'status':
        _cancelled(cancel)
        identifier = params.get('receipt_id')
        if not identifier:
            return dict(invoke({'action': 'setup'}), operation='status')
        # Local IDs remain usable even if a failed IPC never yielded a bridge ID.
        local = _clean(receipts / (identifier + '.json'), directory=False)
        record = json.loads(local.read_text('utf-8')) if local.is_file() else None
        request = ({'action': 'status', 'idempotency_key': record['idempotency_key']} if record else
                   {'action': 'status', 'receipt_id': identifier})
        response = invoke(request)
        if record is not None:
            response.setdefault('receipt_id', identifier)
        return dict(response, operation='status')
    files, contents, total = [], [], 0
    for item in params['attachments']:
        name, data = _source_bytes(item, memory, cancel, vm_client)
        meta = _attachment(name, data, item.get('inline', False))
        total += len(data)
        if total > MAX_BYTES:
            raise ValueError('Combined email attachments exceed 10 MB.')
        files.append(meta); contents.append(data)
    payload = {'subject': params['subject'], 'body': params['body'], 'files': files}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    with _LOCK:
        _cancelled(cancel)
        # Stable content identity also covers a model reissuing the same message
        # under a new activity after an interrupted result turn.
        receipt_path = _clean(receipts / (digest + '.json'), directory=False)
        reservation = storage.reserve(total + 128 * 1024) if storage else None
        written = 0
        try:
            receipts.mkdir(parents=True, exist_ok=True)
            folder = _clean(root / 'attachments', directory=True)
            folder.mkdir(parents=True, exist_ok=True)
            staged, inline_images = [], []
            for meta, data in zip(files, contents):
                target = _clean(folder / (meta['sha256'] + Path(meta['name']).suffix.lower()), directory=False)
                if target.exists():
                    if target.stat().st_size != len(data) or target.read_bytes() != data:
                        raise ValueError('Email staging content changed; refusing delivery.')
                else:
                    with target.open('xb') as output:
                        output.write(data)
                    written += len(data)
                record = {'path': str(target), 'name': meta['name']}
                if meta['inline']:
                    record.update(cid='pandora-' + meta['sha256'][:24], alt=meta['name'])
                    inline_images.append(record)
                else:
                    staged.append(record)
            if receipt_path.exists():
                saved = json.loads(receipt_path.read_text('utf-8'))
            else:
                key = 'pandora-' + hashlib.sha256(str(activity_id).encode('utf-8')).hexdigest()
                saved = {'idempotency_key': key, 'content_sha256': digest, 'activity_id': str(activity_id)}
                with receipt_path.open('x', encoding='utf-8') as stream:
                    json.dump(saved, stream, ensure_ascii=False)
                written += receipt_path.stat().st_size
            _cancelled(cancel)
            request = {'action': 'send', 'subject': params['subject'], 'body': params['body'],
                       'attachments': staged, 'inline_images': inline_images, 'idempotency_key': saved['idempotency_key']}
            try:
                response = invoke(request)
            except (OSError, RuntimeError) as exc:
                # Do not claim failure when SMTP may already have accepted it.
                response = {'ok': False, 'status': 'unknown', 'error': str(exc)[:500]}
            response.setdefault('receipt_id', digest)
            response.setdefault('idempotency_key', saved['idempotency_key'])
            response.update(operation='send', content_sha256=digest)
            from .config import atomic_json
            saved['receipt'] = response
            before_size = receipt_path.stat().st_size
            atomic_json(receipt_path, saved)
            written += max(0, receipt_path.stat().st_size - before_size)
            return response
        finally:
            if storage is not None:
                storage.commit(reservation, written)


def email_outcome(call, observed):
    if call.get('action') != 'email_owner' or not isinstance(observed, dict):
        return None
    if observed.get('operation') == 'status' and 'can_send' in observed:
        return {'status': 'email_ready' if observed.get('can_send') is True else 'email_unavailable',
                'owner_only': True, 'sends_message': False}
    status = observed.get('status')
    if status not in {'sent', 'queued', 'failed', 'unknown'}:
        return {'status': 'email_unknown', 'owner_only': True, 'inbox_delivery_confirmed': False}
    return {'status': 'email_' + status, 'owner_only': True,
            'receipt_id': observed.get('receipt_id'), 'inbox_delivery_confirmed': False,
            'delivery': 'smtp_accepted' if status == 'sent' else 'unconfirmed'}

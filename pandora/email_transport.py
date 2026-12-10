"""Fixed-recipient SMTP delivery with TLS, owned attachments and durable receipts."""
from __future__ import annotations

from datetime import datetime, timezone
from contextlib import contextmanager
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
import hashlib
import html
import io
import json
import mimetypes
from pathlib import Path
import re
import smtplib
import ssl
import zipfile

from filelock import FileLock, Timeout

from . import config, email_settings
from .owned_trash import _clean


def _error(exc):
    # SMTP errors can echo usernames, recipients, hosts or credentials.
    if isinstance(exc, smtplib.SMTPAuthenticationError):
        return 'SMTP authentication failed. Check the account and app password in Email settings.'
    if isinstance(exc, (ssl.SSLError, smtplib.SMTPNotSupportedError)):
        return 'A verified TLS connection could not be established. Check the SMTP TLS settings.'
    return 'The email connection could not complete. Check Email settings and the saved receipt before retrying.'


@contextmanager
def _receipt_lock(path):
    lock = FileLock(str(path))
    try:
        lock.acquire(timeout=2)
    except Timeout:
        raise RuntimeError('Email delivery is already in progress. Inspect its receipt before retrying.') from None
    try:
        yield
    finally:
        lock.release()


def _connection(settings):
    identifier = settings.get('credential_id')
    password = email_settings._vault.get(identifier) if identifier else None
    if not password:
        raise RuntimeError('A saved email credential is required.')
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    client = None
    try:
        if settings['security'] == 'ssl':
            client = smtplib.SMTP_SSL(settings['host'], settings['port'], timeout=30, context=context)
        else:
            client = smtplib.SMTP(settings['host'], settings['port'], timeout=30)
            client.ehlo()
            client.starttls(context=context)
            client.ehlo()
        client.login(settings['username'], password)
        return client
    except Exception:
        if client is not None:
            client.close()
        raise
    finally:
        password = None


def check_connection():
    client = None
    try:
        settings = email_settings.load_settings()
        if not settings.get('credential_id'):
            return {'ok': False, 'error': 'Save SMTP settings and an app password first.', 'sent': False}
        client = _connection(settings)
        return {'ok': True, 'authenticated': True, 'tls': True, 'sent': False,
                'message': 'Secure connection and authentication succeeded. No email was sent.'}
    except (OSError, RuntimeError, ValueError, smtplib.SMTPException) as exc:
        return {'ok': False, 'error': _error(exc), 'sent': False}
    finally:
        if client is not None:
            client.close()


def _content(data, suffix):
    if suffix in ('.png', '.jpg', '.jpeg', '.gif', '.webp'):
        from PIL import Image
        try:
            with Image.open(io.BytesIO(data)) as image:
                expected = {'.png': 'PNG', '.jpg': 'JPEG', '.jpeg': 'JPEG', '.gif': 'GIF', '.webp': 'WEBP'}[suffix]
                if image.format != expected:
                    raise ValueError()
                image.verify()
        except Exception:
            raise ValueError('Attachment is not a valid image of the specified type.') from None
    elif suffix == '.pdf':
        if not data.startswith(b'%PDF-'):
            raise ValueError('Attachment is not a PDF document.')
    elif suffix in ('.docx', '.xlsx', '.pptx'):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                members = archive.infolist()
                names = {m.filename for m in members}
                required = {'.docx': 'word/document.xml', '.xlsx': 'xl/workbook.xml', '.pptx': 'ppt/presentation.xml'}[suffix]
                if (required not in names or '[Content_Types].xml' not in names or len(members) > 5000 or
                        sum(m.file_size for m in members) > 256_000_000 or
                        any(m.flag_bits & 1 or m.filename.lower().endswith(('.bin', '.exe', '.dll', '.js', '.vbs')) for m in members)):
                    raise ValueError()
                content_types = archive.read('[Content_Types].xml')
                if b'macroenabled' in content_types.lower() or b'vbaproject' in content_types.lower():
                    raise ValueError()
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            raise ValueError('Attachment must be a valid macro-free Office document.') from None
    else:
        try:
            text = data.decode('utf-8-sig')
            if '\x00' in text:
                raise ValueError()
        except (ValueError, UnicodeError):
            raise ValueError('Text attachments must contain UTF-8 text.') from None


def _message(request, settings):
    from .owner_email import _attachment, _text, MAX_BYTES, MAX_FILES
    subject = _text(request.get('subject'), 'Email subject', 160)
    if '\r' in subject or '\n' in subject:
        raise ValueError('Email subject must be one line.')
    body = _text(request.get('body'), 'Email body', 20_000)
    attachments = request.get('attachments', [])
    inline = request.get('inline_images', [])
    if not isinstance(attachments, list) or not isinstance(inline, list) or len(attachments) + len(inline) > MAX_FILES:
        raise ValueError('Email accepts at most eight attachments.')
    message = EmailMessage()
    message['Subject'] = subject
    message['From'] = settings['sender']
    message['To'] = settings['recipient']
    message['Date'] = formatdate(localtime=False)
    message['Message-ID'] = make_msgid(domain='pandora.local')
    message.set_content(body)
    staged = []
    total = 0
    root = _clean(config.DATA / 'owner_email_outbox' / 'attachments', directory=True)
    for is_inline, items in ((False, attachments), (True, inline)):
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get('path'), str) or not isinstance(item.get('name'), str):
                raise ValueError('Invalid staged attachment.')
            path = _clean(Path(item['path']), directory=False)
            if path.parent != root or not re.fullmatch('[a-f0-9]{64}', path.stem):
                raise ValueError('Email attachments must come from the owned staging directory.')
            if path.stat().st_size > MAX_BYTES:
                raise ValueError('Email attachment is too large.')
            with path.open('rb') as stream:
                data = stream.read(MAX_BYTES + 1)
            meta = _attachment(item['name'], data, is_inline)
            if meta['sha256'] != path.stem or Path(meta['name']).suffix.lower() != path.suffix.lower():
                raise ValueError('Staged attachment changed before delivery.')
            total += len(data)
            if total > MAX_BYTES:
                raise ValueError('Combined email attachments exceed 10 MB.')
            _content(data, path.suffix.lower())
            media = mimetypes.guess_type(meta['name'])[0] or 'application/octet-stream'
            staged.append((is_inline, meta['name'], data, media.split('/', 1), 'pandora-' + meta['sha256'][:24]))
    html_part = None
    if inline:
        content = '<div style="white-space:pre-wrap">' + html.escape(body) + '</div>'
        for is_inline, name, _, _, cid in staged:
            if is_inline:
                content += '<p><img src="cid:' + cid + '" alt="' + html.escape(name, quote=True) + '"></p>'
        message.add_alternative(content, subtype='html')
        html_part = message.get_payload()[-1]
    for is_inline, name, data, (maintype, subtype), cid in staged:
        if is_inline:
            html_part.add_related(data, maintype=maintype, subtype=subtype, cid='<' + cid + '>', filename=name)
        else:
            message.add_attachment(data, maintype=maintype, subtype=subtype, filename=name)
    return message


def dispatch(request):
    if not isinstance(request, dict):
        raise ValueError('Invalid email request.')
    action = request.get('action')
    if action == 'setup':
        return email_settings.setup_status()
    if action not in ('send', 'status'):
        raise ValueError('Unsupported email operation.')
    allowed = ({'action', 'subject', 'body', 'attachments', 'inline_images', 'idempotency_key'} if action == 'send'
               else {'action', 'idempotency_key', 'receipt_id'})
    if set(request) - allowed:
        raise ValueError('Email recipients and connection settings cannot be selected by the agent.')
    key = request.get('idempotency_key')
    if key:
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,160}', key):
            raise ValueError('Invalid email receipt identity.')
        identifier = hashlib.sha256(key.encode()).hexdigest()
    else:
        identifier = request.get('receipt_id', '')
        if not isinstance(identifier, str) or not re.fullmatch('[a-f0-9]{64}', identifier):
            raise ValueError('Use an observed email receipt identity.')
    folder = _clean(config.DATA / 'private_integrations' / 'email_receipts', directory=True)
    path = _clean(folder / (identifier + '.json'), directory=False)
    if action == 'status':
        if path.is_file():
            return json.loads(path.read_text('utf-8'))
        return {'ok': False, 'status': 'unknown', 'receipt_id': identifier, 'automatic_retry': False}
    ready = email_settings.setup_status()
    if not ready['can_send']:
        return {'ok': False, 'status': 'failed', 'error': 'Email is not enabled and ready in Email settings.', 'automatic_retry': False}
    settings = email_settings.load_settings()
    message = _message(request, settings)
    identity = {'request': request, 'account': {k: settings[k] for k in ('host', 'username', 'sender', 'recipient')}}
    request_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                            allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    with _receipt_lock(_clean(folder / (identifier + '.lock'), directory=False)):
        if path.is_file():
            saved = json.loads(path.read_text('utf-8'))
            if saved.get('request_sha256') != request_hash:
                raise ValueError('Email receipt identity already belongs to different content or an account. No message was sent.')
            return saved
        receipt = {'ok': False, 'status': 'unknown', 'receipt_id': identifier,
                   'idempotency_key': key, 'request_sha256': request_hash, 'created_at': datetime.now(timezone.utc).isoformat(),
                   'owner_only': True, 'automatic_retry': False, 'inbox_delivery_confirmed': False}
        # Persist uncertainty before network I/O: a crash can never silently resend.
        config.atomic_json(path, receipt, durable=True)
        client = None
        sending = False
        try:
            client = _connection(settings)
            sending = True
            rejected = client.send_message(message, from_addr=settings['sender'], to_addrs=[settings['recipient']])
            if rejected:
                receipt.update(status='failed', error='The configured recipient was rejected by SMTP.')
            else:
                receipt.update(ok=True, status='sent', delivery='smtp_accepted',
                               sent_at=datetime.now(timezone.utc).isoformat())
        except (OSError, RuntimeError, ValueError, smtplib.SMTPException) as exc:
            rejected = isinstance(exc, (smtplib.SMTPRecipientsRefused, smtplib.SMTPSenderRefused, smtplib.SMTPDataError))
            receipt.update(status='unknown' if sending and not rejected else 'failed', error=_error(exc))
        finally:
            if client is not None:
                client.close()
        config.atomic_json(path, receipt, durable=True)
        return receipt

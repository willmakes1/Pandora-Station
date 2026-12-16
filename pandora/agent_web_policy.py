"""Operator-owned permissions for agent web traffic, loaded at execution time.

This policy does not govern model installation, downloads, or offline previews.
URL authorization is separate from public DNS validation and connection pinning.
"""
import hashlib
import ipaddress
import json
import re
import threading
from urllib.parse import quote, urlsplit, urlunsplit

from .config import load_settings as _FILE_SETTINGS_LOADER


class WebPolicyError(PermissionError):
    pass


_SPECIAL_SUFFIXES = frozenset({
    'localhost', 'local', 'localdomain', 'internal', 'intranet', 'lan', 'home',
    'test', 'invalid', 'example', 'onion', 'arpa',
})
_POLICY_LOCK = threading.RLock()
_POLICY_CACHE = None


def _hostname(value):
    if not value or any(ord(char) <= 32 or ord(char) == 127 for char in value):
        raise ValueError('A public domain name is required')
    # One DNS root dot is harmless; repeated empty labels are not.
    value = value[:-1] if value.endswith('.') else value
    try:
        host = value.encode('idna').decode('ascii').lower()
    except UnicodeError as exc:
        raise ValueError('Invalid international domain name') from exc
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError('Use a public domain name, not an IP address')
    labels = host.split('.')
    if (len(host) > 253 or len(labels) < 2 or labels[-1] in _SPECIAL_SUFFIXES
            or labels[-1].isdigit() or labels[-1].startswith('0x')
            or any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label)
                   for label in labels)):
        raise ValueError('Invalid, local, or special-purpose domain name')
    # Reject malformed ASCII punycode rather than accepting an invalid IDNA label.
    try:
        if host.encode('ascii').decode('idna').encode('idna').decode('ascii').lower() != host:
            raise ValueError('Invalid international domain name')
    except UnicodeError as exc:
        raise ValueError('Invalid international domain name') from exc
    return host


def normalize_url(value):
    """Validate HTTPS syntax without granting permission or resolving DNS."""
    if (not isinstance(value, str) or not value or len(value) > 131072
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
            or '\\' in value or value != value.strip()):
        raise ValueError('Supply an HTTPS URL without control characters')
    try:
        parsed = urlsplit(value)
        if (parsed.scheme.lower() != 'https' or parsed.username is not None
                or parsed.password is not None or parsed.port not in (None, 443)
                or not parsed.hostname or parsed.netloc.endswith(':')):
            raise ValueError('Only HTTPS on port 443 without credentials is supported')
        host = _hostname(parsed.hostname)
    except (ValueError, UnicodeError) as exc:
        raise ValueError('Invalid public HTTPS address: ' + str(exc)) from exc
    path = quote(parsed.path or '/', safe="/%:@!$&'()*+,;=-._~")
    query = quote(parsed.query, safe="%=&/:?@!$'()*+,;+-._~")
    return urlunsplit(('https', host, path, query, '')), host


def normalize_sites(values):
    """Return canonical exact domains and explicit subdomain-only wildcards.

    HTTPS origins are accepted as input; paths, credentials and other ports are
    rejected. An exact domain never implicitly includes its subdomains.
    """
    if not isinstance(values, (list, tuple)):
        raise ValueError('Allowed sites must be a list of domain names or HTTPS origins')
    result = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Every allowed site must be a domain name or HTTPS origin')
        value = value.strip()
        if any(ord(char) < 32 or ord(char) == 127 for char in value) or '\\' in value:
            raise ValueError('Allowed sites cannot contain control characters or backslashes')
        parsed = urlsplit(value if '://' in value else 'https://' + value)
        try:
            if (parsed.scheme.lower() != 'https' or parsed.username is not None
                    or parsed.password is not None or parsed.port not in (None, 443)
                    or not parsed.hostname or parsed.path not in ('', '/')
                    or parsed.query or parsed.fragment or parsed.netloc.endswith(':')):
                raise ValueError('Allowed sites must be HTTPS origins on port 443 without paths or credentials')
            raw_host = parsed.hostname
            wildcard = raw_host.startswith('*.')
            host = _hostname(raw_host[2:] if wildcard else raw_host)
        except (UnicodeError, ValueError) as exc:
            raise ValueError('Invalid allowed site: ' + str(exc)) from exc
        site = ('*.' if wildcard else '') + host
        if site not in result:
            result.append(site)
    return result


def _policy_values(settings):
    return {
        'agent_web_access_enabled': settings.get('agent_web_access_enabled') is True,
        'agent_web_interaction_enabled': settings.get('agent_web_interaction_enabled') is True,
        'agent_web_allow_all_domains': settings.get('agent_web_allow_all_domains') is True,
        'agent_web_allowed_sites': normalize_sites(settings.get('agent_web_allowed_sites', [])),
    }


def _settings_signature(path):
    try:
        value = path.stat()
    except FileNotFoundError:
        return None
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def invalidate_policy_cache():
    """Optional explicit invalidation; every read also checks the file identity."""
    global _POLICY_CACHE
    with _POLICY_LOCK:
        _POLICY_CACHE = None


def read_policy():
    """Share parsed settings while checking for operator edits on every call.

    No expiry window delays revocation. Atomic replacements, in-place edits and
    deletion invalidate the cache. An injected settings reader remains uncached
    because its authority may change independently of the settings file.
    """
    from . import config
    if config.load_settings is not _FILE_SETTINGS_LOADER:
        return _policy_values(config.load_settings())
    global _POLICY_CACHE
    path = config.DATA / 'settings.json'
    with _POLICY_LOCK:
        for _ in range(3):
            signature = _settings_signature(path)
            key = (str(path.absolute()), signature)
            if _POLICY_CACHE is not None and _POLICY_CACHE[0] == key:
                cached = _POLICY_CACHE[1]
                return dict(cached, agent_web_allowed_sites=list(cached['agent_web_allowed_sites']))
            # Missing settings use the deny-by-default policy without triggering
            # first-run hardware discovery from the general settings loader.
            settings = config.DEFAULTS if signature is None else config.load_settings()
            values = _policy_values(settings)
            if _settings_signature(path) != signature:
                continue  # Do not associate an old read with a newly replaced file.
            _POLICY_CACHE = (key, dict(values, agent_web_allowed_sites=tuple(values['agent_web_allowed_sites'])))
            return values
        raise ValueError('Operator web settings changed repeatedly during validation')


def _current_policy():
    try:
        return _policy_values(read_policy())
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise WebPolicyError('Agent web policy is unavailable or invalid; access denied') from exc


def require_access(interaction=False):
    policy = _current_policy()
    if not policy['agent_web_access_enabled']:
        raise WebPolicyError('Agent web access is disabled in operator settings')
    if interaction and not policy['agent_web_interaction_enabled']:
        raise WebPolicyError('Agent web interaction is disabled in operator settings')
    if not policy['agent_web_allow_all_domains'] and not policy['agent_web_allowed_sites']:
        raise WebPolicyError('Agent web allowed sites is empty; access denied')
    return policy


def check_url(url, interaction=False):
    policy = require_access(interaction=interaction)
    try:
        normalized, host = normalize_url(url)
    except ValueError as exc:
        raise WebPolicyError(str(exc)) from exc
    if policy['agent_web_allow_all_domains']:
        return normalized
    for site in policy['agent_web_allowed_sites']:
        if (site.startswith('*.') and host.endswith('.' + site[2:])) or host == site:
            return normalized
    raise WebPolicyError('Site is not in the operator allowed sites: ' + host)


def policy_fingerprint():
    """Stable revision for closing connections when operator authority changes."""
    policy = _current_policy()
    policy['agent_web_allowed_sites'].sort()
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode('utf8')).hexdigest()

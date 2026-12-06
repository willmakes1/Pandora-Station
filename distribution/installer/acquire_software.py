"""Acquire approved software directly from pinned upstreams, never model files.

The packet remains immutable. This helper needs an explicit --approved flag and
stores verified files only in the recipient's dedicated download cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import time
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

HOSTS = frozenset({'pypi.org', 'files.pythonhosted.org', 'releases.ubuntu.com',
                  'github.com', 'codeload.github.com', 'release-assets.githubusercontent.com',
                  'objects.githubusercontent.com'})


def checked_url(url):
    parsed = urlparse(url)
    if (parsed.scheme != 'https' or parsed.hostname not in HOSTS
            or parsed.username or parsed.password or parsed.port not in (None, 443)):
        raise ValueError('Software source must use an approved upstream HTTPS host.')
    return url


class CheckedRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        checked_url(newurl)
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def open_url(url):
    # Ignore ambient proxy/index configuration. Every redirect is checked too.
    opener = build_opener(ProxyHandler({}), CheckedRedirect())
    return opener.open(Request(checked_url(url), headers={'User-Agent': 'Pandora-Software-Installer/1'}), timeout=30)


def no_links(path):
    path = Path(path).absolute()
    for item in (path, *path.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Software cache paths cannot traverse links or junctions.')


def cache_file(cache, relative):
    value = PurePosixPath(relative)
    if (value.is_absolute() or '..' in value.parts or '\\' in relative or ':' in relative
            or value.as_posix() != relative or not value.parts):
        raise ValueError('Invalid software cache path.')
    no_links(cache)
    result = cache.joinpath(*value.parts)
    no_links(result)
    if not result.resolve().is_relative_to(cache.resolve()):
        raise ValueError('Software cache member escaped its root.')
    return result


def record(name, size, digest, url, kind):
    if (not isinstance(name, str) or PurePosixPath(name).name != name or '\\' in name or ':' in name
            or not name or type(size) is not int or size <= 0
            or not re.fullmatch('[0-9a-f]{64}', str(digest))):
        raise ValueError('Invalid pinned software record.')
    return {'name': name, 'bytes': size, 'sha256': digest, 'url': checked_url(url), 'kind': kind}


def records(packet, group):
    if group == 'wheels':
        value = json.loads((packet / 'python_manifest.json').read_text(encoding='utf8'))
        result = []
        for row in value['files']:
            path = row['path']
            if not path.startswith('payloads/wheels/'):
                continue
            name = path.removeprefix('payloads/wheels/')
            if not name.endswith('.whl'):
                raise ValueError('Only pinned Python wheels may enter the wheel cache.')
            result.append(record(name, row['bytes'], row['sha256'], row['source'], group))
    elif group == 'workspace':
        value = json.loads((packet / 'installer/workspace/software-manifest.json').read_text(encoding='utf8'))
        result = [record(row['file'], row['bytes'], row['sha256'], row['url'], group)
                  for row in value['payloads']]
    elif group == 'runtimes':
        profile = json.loads((packet / 'distribution_profile.json').read_text(encoding='utf8'))
        result = []
        for item in profile.get('runtime_downloads', []):
            component = item['component']
            if not re.fullmatch('[A-Za-z0-9_-]+', component):
                raise ValueError('Invalid runtime component name.')
            name = PurePosixPath(urlparse(item['url']).path).name
            if not name.endswith('.tar.gz'):
                raise ValueError('Unsupported pinned runtime archive.')
            row = record(name, item['bytes'], item['sha256'], item['url'], group)
            row.update(component=component, archive_prefix=item.get('archive_prefix', ''))
            result.append(row)
    else:
        raise ValueError('Unknown software acquisition group.')
    if not result or len({row['name'].casefold() for row in result}) != len(result):
        raise ValueError('Empty or duplicate software inventory.')
    return result


def wheel_url(row, opener=open_url):
    parsed = urlparse(row['url'])
    parts = parsed.path.strip('/').split('/')
    if (parsed.hostname != 'pypi.org' or len(parts) != 3 or parts[0] != 'project'
            or any(not re.fullmatch('[A-Za-z0-9_.+-]+', part) for part in parts[1:])):
        raise ValueError('Wheel metadata must identify an exact official PyPI release.')
    url = f'https://pypi.org/pypi/{parts[1]}/{parts[2]}/json'
    with opener(url) as response:
        raw = response.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError('Oversized PyPI metadata response.')
    matches = [item for item in json.loads(raw)['urls'] if item.get('filename') == row['name']]
    if len(matches) != 1:
        raise ValueError('Pinned wheel is unavailable from this official PyPI release: ' + row['name'])
    item = matches[0]
    if item.get('size') != row['bytes'] or item.get('digests', {}).get('sha256') != row['sha256']:
        raise ValueError('Upstream metadata differs from the reviewed wheel: ' + row['name'])
    if urlparse(item['url']).hostname != 'files.pythonhosted.org':
        raise ValueError('PyPI wheel points outside its official file host.')
    return checked_url(item['url'])


def verify(path, row):
    no_links(path)
    if not path.is_file() or path.stat().st_size != row['bytes']:
        raise ValueError('Software cache size mismatch: ' + row['name'])
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != row['sha256']:
        raise ValueError('Software cache checksum mismatch: ' + row['name'])


def unpack_runtime(packet, cache, row, *, check_only=False):
    """Unpack only pinned missing software files, never tar-supplied paths."""
    manifest = json.loads((packet / 'runtime_manifest.json').read_text(encoding='utf8'))
    matches = [component for component in manifest['components'] if component['id'] == row['component']]
    if len(matches) != 1:
        raise ValueError('Runtime download does not match the bundled software manifest.')
    component = matches[0]
    pending = {}
    for name, details in component['files'].items():
        relative = 'runtimes/' + row['component'] + '/' + name
        target = cache_file(cache, relative)
        expected = {'name': name, 'bytes': details['size'], 'sha256': details['sha256']}
        bundled = cache_file(packet / 'payloads', relative)
        if bundled.exists():
            verify(bundled, expected)
        elif target.exists():
            verify(target, expected)
        else:
            pending[name] = (target, expected)
    if not pending:
        return True
    if check_only:
        return False
    prefix = row['archive_prefix']
    if prefix and (not isinstance(prefix, str) or not prefix.endswith('/')
                   or '..' in PurePosixPath(prefix).parts or prefix.startswith('/') or '\\' in prefix):
        raise ValueError('Invalid runtime archive prefix.')
    archive = cache_file(cache, 'archives/' + row['name'])
    seen = set()
    with tarfile.open(archive, 'r|gz') as source:
        for member in source:
            name = member.name.removeprefix('./')
            if name.startswith('/') or '..' in PurePosixPath(name).parts or '\\' in name or ':' in name:
                raise ValueError('Unsafe runtime archive member.')
            if prefix:
                if not name.startswith(prefix):
                    continue
                name = name[len(prefix):]
            if name not in pending:
                continue
            target, expected = pending[name]
            if name in seen or not member.isfile() or member.size != expected['bytes']:
                raise ValueError('Unexpected runtime archive entry: ' + name)
            seen.add(name)
            partial = cache_file(cache, target.relative_to(cache).as_posix() + '.partial')
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as input_file, partial.open('wb') as output:
                while block := input_file.read(1024 * 1024):
                    output.write(block)
            verify(partial, expected)
            no_links(target)
            os.replace(partial, target)
    if seen != set(pending):
        raise ValueError('Runtime archive is missing reviewed files: ' + ', '.join(sorted(set(pending) - seen)))
    return True


def acquire(packet, cache, group, *, approved=False, opener=open_url):
    if not approved:
        raise ValueError('Explicit software-download approval is required.')
    packet, cache = Path(packet).resolve(), Path(cache).absolute()
    if cache.resolve().is_relative_to(packet):
        raise ValueError('Download cache must be outside the immutable packet.')
    rows = records(packet, group)
    for row in rows:
        if group == 'runtimes' and unpack_runtime(packet, cache, row, check_only=True):
            print('Reusing verified runtime: ' + row['component'], flush=True)
            continue
        relative = ('archives' if group == 'runtimes' else group) + '/' + row['name']
        target = cache_file(cache, relative)
        if target.exists():
            verify(target, row)
            print('Reusing verified software: ' + row['name'], flush=True)
            if group == 'runtimes':
                unpack_runtime(packet, cache, row)
            continue
        url = wheel_url(row, opener) if group == 'wheels' else row['url']
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = cache_file(cache, relative + '.partial')
        print(f"Downloading software: {row['name']} ({row['bytes']:,} bytes)", flush=True)
        with opener(url) as response, partial.open('wb') as output:
            count = 0
            last_report = time.monotonic()
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > row['bytes']:
                    raise ValueError('Software response exceeds the approved size: ' + row['name'])
                output.write(block)
                now = time.monotonic()
                if now - last_report >= 5:
                    print(f"  {row['name']}: {count:,} / {row['bytes']:,} bytes ({100 * count / row['bytes']:.1f}%)", flush=True)
                    last_report = now
        print('Verifying downloaded software: ' + row['name'], flush=True)
        verify(partial, row)
        no_links(target)
        os.replace(partial, target)
        print('Verified software: ' + row['name'], flush=True)
        if group == 'runtimes':
            unpack_runtime(packet, cache, row)
    return len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet-root', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--group', choices=('wheels', 'workspace', 'runtimes'), required=True)
    parser.add_argument('--approved', action='store_true')
    args = parser.parse_args()
    acquire(args.packet_root, args.cache_root, args.group, approved=args.approved)

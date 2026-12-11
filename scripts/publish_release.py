"""Publish the three reviewed v0.3.0 packages; never alter older release assets."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request

VERSION = 'v0.3.0'
NAMES = [f'Pandora-Station-{kind}-{VERSION}.zip' for kind in ('Windows', 'Source', 'macOS')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if os.environ.get('GITHUB_REF') != 'refs/heads/main':
        raise SystemExit('Publication requires the reviewed main branch.')
    repo, commit = os.environ['GITHUB_REPOSITORY'], os.environ['GITHUB_SHA']
    token = os.environ['GH_TOKEN']

    def api(path, method='GET', body=None):
        request = urllib.request.Request('https://api.github.com/repos/' + repo + path,
            data=None if body is None else json.dumps(body).encode(), method=method,
            headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
                     'Content-Type': 'application/json', 'User-Agent': 'Pandora-Station-release'})
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.load(response)

    files = []
    digests = {}
    for name in NAMES:
        archive, sidecar = args.output / name, args.output / (name + '.sha256')
        with archive.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if sidecar.read_text().strip() != digest + '  ' + name:
            raise ValueError('Checksum mismatch: ' + name)
        for path in (archive, sidecar):
            with path.open('rb') as source:
                digests[path.name] = hashlib.file_digest(source, 'sha256').hexdigest()
            files.append(path)
    releases = api('/releases?per_page=100')
    release = next((row for row in releases if row['tag_name'] == VERSION), None)
    if release and not release['draft']:
        print(VERSION + ' is already published; existing assets are unchanged.')
        return
    if release and release['target_commitish'] != commit:
        raise ValueError('Existing draft targets another commit; review before continuing.')
    def verify_existing_tag():
        try:
            target = api('/git/ref/tags/' + VERSION)['object']
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return
            raise
        for _ in range(8):
            if target['type'] == 'commit':
                if target['sha'] != commit:
                    raise ValueError('Release tag points to another commit; refusing to replace it.')
                return
            if target['type'] != 'tag':
                break
            target = api('/git/tags/' + target['sha'])['object']
        raise ValueError('Could not resolve the release tag to the reviewed commit.')
    verify_existing_tag()
    notes = (root / 'docs/guide/Release-v0.3.0.md').read_text(encoding='utf8')
    if release is None:
        release = api('/releases', 'POST', {'tag_name': VERSION, 'target_commitish': commit,
            'name': 'Pandora Station ' + VERSION, 'body': notes, 'draft': True, 'prerelease': False})
    subprocess.run(['gh', 'release', 'upload', VERSION, *map(str, files), '--clobber', '--repo', repo], check=True)
    uploaded = api('/releases/' + str(release['id']) + '/assets?per_page=100')
    if {row['name'] for row in uploaded} != set(digests):
        raise ValueError('Draft release asset list differs from the reviewed six files.')
    for row in uploaded:
        if row['state'] != 'uploaded' or row.get('digest') != 'sha256:' + digests[row['name']]:
            raise ValueError('Remote digest mismatch: ' + row['name'])
    verify_existing_tag()
    published = api('/releases/' + str(release['id']), 'PATCH',
        {'body': notes, 'draft': False, 'prerelease': False, 'make_latest': 'true'})
    print(published['html_url'])
    print('Verified all six uploaded digests; older tags and downloads are unchanged.')


if __name__ == '__main__':
    main()

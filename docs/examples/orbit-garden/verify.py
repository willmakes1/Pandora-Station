"""Check saved demo files and local links. Browser checks verify JavaScript behavior."""
import argparse
import ast
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlsplit


SOURCE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = Path('/data/orbit-garden') if SOURCE.as_posix().startswith('/work/') else SOURCE / 'dist'


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get('id'):
            if values['id'] in self.ids:
                raise ValueError('Duplicate HTML id: ' + values['id'])
            self.ids.add(values['id'])
        for key in ('src', 'href'):
            if values.get(key):
                self.links.append(values[key])


def verify(output):
    output = Path(output).resolve()
    report = json.loads((output / 'build-report.json').read_text(encoding='utf-8'))
    required = {'index.html', 'style.css', 'garden.js', 'config.js'}
    if set(report['files']) != required:
        raise ValueError('Build report does not list exactly the expected assets.')
    for name, expected in report['files'].items():
        data = (output / name).read_bytes()
        if len(data) != expected['bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
            raise ValueError('Saved asset changed after build: ' + name)
    if (SOURCE / 'config.js').read_bytes() != (output / 'config.js').read_bytes():
        raise ValueError('Source preview configuration differs from the saved build; rebuild before previewing.')
    parsed = References()
    parsed.feed((output / 'index.html').read_text(encoding='utf-8'))
    for link in parsed.links:
        parts = urlsplit(link)
        if parts.scheme or parts.netloc:
            raise ValueError('Unexpected external HTML dependency: ' + link)
        if parts.path:
            path = (output / parts.path).resolve()
            if not path.is_relative_to(output) or not path.is_file():
                raise ValueError('Missing or out-of-folder HTML asset: ' + link)
        elif parts.fragment and parts.fragment not in parsed.ids:
            raise ValueError('Missing anchor: ' + link)
    needed = {'scene', 'palette', 'pause', 'reset', 'count', 'speed', 'spin', 'trails'}
    if not needed <= parsed.ids:
        raise ValueError('Missing controls: ' + ', '.join(sorted(needed - parsed.ids)))
    for script in ('build.py', 'verify.py'):
        ast.parse((SOURCE / script).read_text(encoding='utf-8'), filename=script)
    result = {'ok': True, 'files_checked': sorted(required), 'local_links': len(parsed.links),
              'python_syntax': True, 'source_preview_config_matches': True,
              'javascript_behavior': 'Requires browser_test; not claimed by this check.'}
    (output / 'verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    print(json.dumps(verify(parser.parse_args().output)))

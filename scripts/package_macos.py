"""Build a source-based Mac package from committed, reviewed files."""
from pathlib import Path
import argparse
import json

from package_release import committed_files, package_source, version_of


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('dist'))
    args = parser.parse_args()
    files = committed_files()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(package_source(files, output, version_of(files), mac=True), indent=2))


if __name__ == '__main__':
    main()

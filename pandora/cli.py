from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cache import ModelCache, SPECS


def main():
    parser = argparse.ArgumentParser(description="Pandora model setup; inference never downloads models.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models")
    download = sub.add_parser("download")
    download.add_argument("model", choices=SPECS)
    download.add_argument('--approve-bytes', type=int,
                          help='Explicit model byte approval; required for missing Omni weights.')
    register = sub.add_parser("register")
    register.add_argument("model", choices=SPECS)
    register.add_argument("path", type=Path)
    args = parser.parse_args()
    cache = ModelCache()
    if args.command == "models":
        print(json.dumps(cache.rows(), indent=2))
    elif args.command == "download":
        print(cache.download(args.model, approved_bytes=args.approve_bytes))
    elif args.command == "register":
        print(cache.register(args.model, args.path))


if __name__ == "__main__":
    main()

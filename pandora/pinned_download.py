"""Resumable acquisition of one approved, pinned public model file."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

from .config import atomic_json, read_json


def fetch(spec, folder, progress, remote=None):
    """remote: the file's path inside the repository when it is in a subfolder (default: its name)."""
    from filelock import FileLock
    from pathlib import PurePosixPath
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / PurePosixPath(spec.required[0]).name
    journal = folder / (spec.sha256 + ".ranges.json")
    block = 32 * 1024**2
    count = (spec.file_bytes + block - 1) // block
    url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{quote(remote or target.name)}"
    with FileLock(str(folder / "acquisition.lock")):
        complete = set(read_json(journal, [])) if target.exists() and target.stat().st_size == spec.file_bytes else set()
        if not complete:
            with target.open("wb") as stream:
                stream.truncate(spec.file_bytes)
        def segment(index):
            start = block * index
            end = min(start + block, spec.file_bytes) - 1
            for attempt in range(4):
                try:
                    request = Request(f"{url}?download=true&part={index}", headers={"Range": f"bytes={start}-{end}"})
                    with urlopen(request, timeout=45) as response, target.open("r+b") as stream:
                        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{spec.file_bytes}":
                            raise OSError("Publisher did not return the requested byte range")
                        stream.seek(start)
                        remaining = end - start + 1
                        while remaining:
                            data = response.read(min(1024**2, remaining))
                            if not data:
                                raise OSError("Incomplete publisher response")
                            stream.write(data)
                            remaining -= len(data)
                    return index
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(segment, i) for i in range(count) if i not in complete]
            for future in as_completed(futures):
                complete.add(future.result())
                atomic_json(journal, sorted(complete))
                if len(complete) % 20 == 0 or len(complete) == count:
                    progress(f"{spec.name}: {len(complete)}/{count} ranges cached")
        return target

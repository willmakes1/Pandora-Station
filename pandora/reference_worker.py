"""Read one inherited, seekable PDF handle after the parent attaches parser limits."""
import json
import mmap
import os
import stat
import sys

MAX_INPUT = 1024
MAX_TEXT = 64000


def main():
    if os.name != 'nt':
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    raw = sys.stdin.buffer.readline(MAX_INPUT + 1)
    if len(raw) > MAX_INPUT:
        raise ValueError('PDF request too large.')
    request = json.loads(raw)
    if set(request) != {'handle', 'page'} or type(request['handle']) is not int:
        raise ValueError('Invalid PDF request.')
    fd = request['handle']
    if os.name == 'nt':
        import msvcrt
        fd = msvcrt.open_osfhandle(fd, os.O_RDONLY | os.O_BINARY)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 4 * 1024**3:
        raise ValueError('Invalid local PDF source.')
    page = request['page']
    if page is not None and (type(page) is not int or not 1 <= page <= 2**31 - 1):
        raise ValueError('Invalid PDF page.')
    import fitz  # Deliberately after the parent has applied the process limits.
    # Linux can reopen this exact descriptor as a seekable file without a
    # large virtual mapping. On Windows MuPDF accepts a read-only mapped view.
    from contextlib import ExitStack
    with ExitStack() as stack:
        if os.name == 'nt':
            mapped = stack.enter_context(mmap.mmap(fd, 0, access=mmap.ACCESS_READ))
            view = stack.enter_context(memoryview(mapped))
            document = stack.enter_context(fitz.open(stream=view, filetype='pdf'))
        else:
            resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2,) * 2)
            document = stack.enter_context(fitz.open(f'/dev/fd/{fd}', filetype='pdf'))
        if document.needs_pass:
            raise ValueError('Encrypted PDF requires an unlocked reference copy.')
        count = document.page_count
        result = {'page_count': count}
        if page is not None:
            if page > count:
                raise ValueError('PDF page no longer exists.')
            text = document.load_page(page - 1).get_text('text')
            result.update(text=text[:MAX_TEXT], extracted_chars=len(text),
                          extraction_truncated=len(text) > MAX_TEXT,
                          no_extractable_text=not text.strip())
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=True).encode('ascii'))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Do not print parser traces, document content, host paths or credentials.
        sys.stdout.write(json.dumps({'error': type(exc).__name__, 'message': str(exc)[:160]}))
        sys.exit(1)

"""Local display cache. It never contributes evidence to a model or verification."""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from PyQt6.QtCore import QByteArray, QBuffer, QIODevice, QSize, Qt
from PyQt6.QtGui import QImage, QImageReader

from .owned_trash import _clean


MAX_ENTRIES = 500
MAX_BYTES = 256 * 1024**2
MAX_SIZE = QSize(1920, 1200)
FIELDS = ('session_id', 'activity_id', 'source', 'operation', 'label', 'path', 'sha256',
          'project_path', 'source_path', 'run_id', 'revision', 'runtime', 'test_id')


def _fit(image, size):
    if image.width() <= size.width() and image.height() <= size.height():
        return image
    return image.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def decode(data):
    """Only raster input, with a pixel bound before decompression."""
    if isinstance(data, QImage):
        image = data
    else:
        if not data or len(data) > 64 * 1024**2:
            raise ValueError('Preview image unavailable or too large.')
        buf = QBuffer()
        buf.setData(data)
        buf.open(QIODevice.OpenModeFlag.ReadOnly)
        reader = QImageReader(buf)
        if bytes(reader.format()).lower() not in (b'png', b'jpeg', b'webp', b'bmp', b'gif'):
            raise ValueError('Unsupported preview image.')
        size = reader.size()
        if not size.isValid() or size.width() * size.height() > 32_000_000:
            raise ValueError('Preview dimensions are unavailable or too large.')
        reader.setAutoTransform(True)
        image = reader.read()
    if image.isNull():
        raise ValueError('Preview could not be decoded.')
    # Discard embedded text, paths and other metadata. Keep alpha on transparent artwork.
    image = _fit(image, MAX_SIZE)
    fmt = QImage.Format.Format_RGBA8888 if image.hasAlphaChannel() else QImage.Format.Format_RGBX8888
    pixels = image.convertToFormat(fmt)
    return QImage(pixels.constBits().asstring(pixels.sizeInBytes()), pixels.width(),
                  pixels.height(), pixels.bytesPerLine(), fmt).copy()


def _png(image):
    data = QByteArray()
    dest = QBuffer(data)
    dest.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(dest, 'PNG'):
        raise ValueError('Unable to encode preview.')
    return bytes(data)


class History:
    """Single worker, short connections. Duplicate frames share their pixels across runs."""
    def __init__(self, root, budget=None):
        self.path = Path(root) / 'visual_history' / 'previews.sqlite'
        self.budget = budget

    @contextmanager
    def _db(self, write=False):
        path = _clean(self.path, directory=False)
        if not path.exists() and not write:
            yield None
            return
        if path.exists() and path.stat().st_nlink != 1:
            raise ValueError('Unexpected history file.')
        for suffix in ('-journal', '-wal', '-shm'):
            _clean(str(path) + suffix, directory=False)
        before = path.stat().st_size if path.exists() else 0
        allocation = self.budget.reserve(16 * 1024**2) if write and self.budget else None
        try:
            if write:
                path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path, timeout=1)) as db, db:
                db.execute('PRAGMA trusted_schema=OFF')
                if write:
                    db.execute('PRAGMA auto_vacuum=FULL')
                    db.execute('CREATE TABLE IF NOT EXISTS images (hash TEXT PRIMARY KEY, image BLOB, thumb BLOB, n INTEGER)')
                    db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, '
                               'stamp REAL, image TEXT, meta TEXT, review TEXT)')
                elif {row[0] for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('images','events')")} != {'images', 'events'}:
                    # The capture worker can create the file before publishing
                    # both tables. Display readers see an empty history until
                    # setup finishes; they never initialize or repair storage.
                    yield None
                    return
                yield db
        finally:
            if allocation is not None:
                self.budget.commit(allocation, max(0, (path.stat().st_size if path.exists() else 0) - before))

    def record(self, event, data):
        image = decode(data)
        raw, thumb = _png(image), _png(_fit(image, QSize(154, 94)))
        key = hashlib.sha256(raw).hexdigest()
        meta = {k: v[:1024] for k in FIELDS if isinstance((v := event.get(k)), str) and v}
        if meta.get('test_id') and event.get('trace'):
            meta['trace'] = event['trace']
        stamp = event.get('time') or time.time()
        review = (meta.get('activity_id') or 'reviewed') if event.get('kind') == 'review' else ''
        with self._db(True) as db:
            last = db.execute('SELECT id,image,meta FROM events ORDER BY id DESC LIMIT 1').fetchone()
            if last and last[1] == key and json.loads(last[2]) == meta:
                return last[0]
            db.execute('INSERT OR IGNORE INTO images VALUES(?,?,?,?)', (key, raw, thumb, len(raw)+len(thumb)))
            ident = db.execute('INSERT INTO events(stamp,image,meta,review) VALUES(?,?,?,?)',
                               (stamp, key, json.dumps(meta, ensure_ascii=False), review)).lastrowid
            # Keep the newest contiguous sequence, counting shared pixels only once.
            sizes = dict(db.execute('SELECT hash,n FROM images'))
            used = 0
            for count, (old, digest) in enumerate(db.execute('SELECT id,image FROM events ORDER BY id DESC')):
                used += sizes.pop(digest, 0)
                if count >= MAX_ENTRIES or used > MAX_BYTES:
                    db.execute('DELETE FROM events WHERE id<=?', (old,))
                    break
            db.execute('DELETE FROM images WHERE hash NOT IN (SELECT image FROM events)')
        return ident

    def mark_review(self, event):
        """Link a model review only to the same verified file in the same sandbox."""
        if not event.get('sha256') or not event.get('path') or not self.path.exists():
            return None
        with self._db(True) as db:
            for ident, raw in db.execute('SELECT id,meta FROM events ORDER BY id DESC'):
                item = json.loads(raw)
                if all((item.get(k) or '') == (event.get(k) or '') for k in ('session_id', 'path', 'sha256', 'source')):
                    db.execute('UPDATE events SET review=? WHERE id=?', (event.get('activity_id') or 'reviewed', ident))
                    return ident

    def items(self):
        with self._db() as db:
            if db is None:
                return []
            return [dict(json.loads(meta), id=ident, time=stamp, reviewed=bool(review),
                         review_id=review, thumb=thumb)
                    for ident, stamp, meta, review, thumb in db.execute(
                        'SELECT e.id,e.stamp,e.meta,e.review,i.thumb FROM events e JOIN images i ON i.hash=e.image '
                        'ORDER BY e.id DESC LIMIT ?', (MAX_ENTRIES,))][::-1]

    def image(self, ident):
        with self._db() as db:
            result = db and db.execute('SELECT image FROM images WHERE hash=(SELECT image FROM events WHERE id=?)',
                                       (ident,)).fetchone()
            return QImage.fromData(result[0], 'PNG') if result else QImage()

    def forget_generated(self, identifier=None, *, designs=False):
        """Match the original gallery identity even when a generated image has a design ID."""
        with self._db() as db:
            if db is None:
                return
            remove = []
            for ident, raw in db.execute('SELECT id,meta FROM events'):
                item = json.loads(raw)
                generated = item.get('operation') == 'generate_image'
                if ((generated and (identifier is None or item.get('activity_id') == identifier))
                        or (designs and item.get('source') == 'design')):
                    remove.append((ident,))
            if remove:
                db.executemany('DELETE FROM events WHERE id=?', remove)
                db.execute('DELETE FROM images WHERE hash NOT IN (SELECT image FROM events)')

    def finish_run(self, session, run_id, state):
        if not self.path.exists() or state not in ('failed', 'lost', 'timeout', 'stopped', 'exited'):
            return
        with self._db() as db:
            if db is None:
                return
            for ident, raw in db.execute('SELECT id,meta FROM events ORDER BY id DESC'):
                item = json.loads(raw)
                if item.get('session_id') == session and item.get('run_id') == run_id:
                    item['end_state'] = state
                    db.execute('UPDATE events SET meta=? WHERE id=?', (json.dumps(item), ident))
                    break

    def clear(self):
        with self._db() as db:
            if db:
                db.execute('DELETE FROM events')
                db.execute('DELETE FROM images')

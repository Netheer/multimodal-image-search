import json
from pathlib import Path
import sqlite3
import time

BASE = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = BASE / 'prepared/catalog/catalog.sqlite'
DEFAULT_WORK = BASE / 'prepared/catalog/quality'
VERSION = 1


def open_catalog(path):
    db = sqlite3.connect(path.resolve(strict=True).as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    return db


def identity(path):
    path = path.resolve(strict=True)
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, modified_ns=stat.st_mtime_ns)


def open_work(directory):
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / 'quality.sqlite', timeout=10)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    return db


def get_meta(db, key, default=None):
    row = db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
    return json.loads(row[0]) if row else default


def set_meta(db, key, value):
    db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, json.dumps(value, sort_keys=True)))


def require_complete(db, stage):
    if not get_meta(db, stage + '_complete', False):
        raise ValueError(f'Run {stage} to completion first')


def require_catalog(db, catalog):
    if get_meta(db, 'catalog') != identity(catalog):
        raise ValueError('Catalog differs from the snapshot used for validation. Use a fresh work directory.')


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def progress(label, count, total, start, processed):
    elapsed = max(time.monotonic() - start, .001)
    rate = processed / elapsed
    remaining = (total - count) / rate if rate else 0
    print(f'{label}: {count:,}/{total:,} | {100*count/max(total,1):.1f}% | '
          f'{rate:.1f}/s | ETA {remaining/60:.1f} min', flush=True)

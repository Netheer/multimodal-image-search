import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import math
from pathlib import Path
import random
import time
import warnings

import numpy as np
from PIL import Image, ImageFile, ImageOps

from dataset.catalog_quality import (DEFAULT_CATALOG, DEFAULT_WORK, VERSION, get_meta, identity,
                             open_catalog, open_work, progress, set_meta, write_json)

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 120_000_000
warnings.filterwarnings('error', category=Image.DecompressionBombWarning)
_DCT = np.cos(np.pi * np.arange(8)[:, None] * (np.arange(32)[None, :] + .5) / 32)
_DCT[0] /= math.sqrt(2)


def perceptual_hash(image):

    if image.getexif().get(274, 1) != 1:
        image = ImageOps.exif_transpose(image)
    small = image.resize((32, 32), Image.Resampling.LANCZOS).convert('L')
    values = np.asarray(small, dtype=np.float64)
    coef = (_DCT @ values @ _DCT.T).ravel()
    bits = coef > np.median(coef[1:])
    bits[0] = False
    return f'{int.from_bytes(np.packbits(bits).tobytes(), "big"):016x}'


def check_image(row):
    image_id, root_key, root, relative, expected_size, declared, width, height = row
    file_path = Path(root) / relative
    digest = phash = decoded_width = decoded_height = size = mtime = None
    status, note = 'ok', None
    try:
        before = file_path.stat()
        size, mtime = before.st_size, before.st_mtime_ns
        data = file_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as original:
            original.verify()
        with Image.open(io.BytesIO(data)) as original:
            original.load()
            decoded_width, decoded_height = original.size
            phash = perceptual_hash(original)
        after = file_path.stat()
        if (after.st_size, after.st_mtime_ns) != (size, mtime) or len(data) != size:
            status, note = 'mismatch', 'file changed during validation'
        elif size != expected_size:
            status, note = 'mismatch', 'size differs from catalog snapshot'
        elif declared and declared.lower() != digest:
            status, note = 'mismatch', 'SHA-256 differs from source manifest'
        elif width and height and (width, height) != (decoded_width, decoded_height):
            note = f'dimensions differ from metadata: {width}x{height}'
    except Exception as error:
        status, note = 'error', f'{type(error).__name__}: {error}'
    return (image_id, root_key, relative, status, digest, phash, decoded_width, decoded_height,
            size, mtime, note)


def select(catalog, limit, seed):
    rows = list(catalog.execute('''SELECT i.image_id,i.root_key,r.path,i.relative_path,
            i.bytes,i.declared_sha256,i.width,i.height, i.source, i.split
        FROM images i JOIN roots r USING(root_key) ORDER BY i.image_id'''))
    if limit and limit < len(rows):
        groups = defaultdict(list)
        for r in rows:
            groups[(r['source'], r['split'])].append(r)
        if limit < len(groups):
            raise ValueError('Pilot must cover every source/split')

        minimum = min(30, limit // len(groups))
        quotas = {k: min(minimum, len(v)) for k, v in groups.items()}
        remaining = limit - sum(quotas.values())
        capacity = sum(len(v) - quotas[k] for k, v in groups.items())
        targets = {k: remaining * (len(v) - quotas[k]) / max(capacity, 1) for k, v in groups.items()}
        for k in quotas:
            quotas[k] += int(targets[k])
        for k in sorted(groups, key=lambda k: -(targets[k] % 1))[:limit - sum(quotas.values())]:
            quotas[k] += 1
        rng = random.Random(seed)
        rows = [r for k, group in groups.items() for r in rng.sample(group, quotas[k])]
    return sorted((tuple(r)[:8] for r in rows), key=lambda r: (r[1], r[3], r[0]))


def report(db, directory, seconds):
    result = dict(total=get_meta(db, 'expected'),
                  statuses=dict(db.execute('SELECT status,count(*) FROM checks GROUP BY status')),
                  by_root=[dict(root=k, status=s, count=n, bytes=b) for k, s, n, b in db.execute(
                      'SELECT root_key,status,count(*),sum(bytes) FROM checks GROUP BY root_key,status')],
                  notes=db.execute('SELECT count(*) FROM checks WHERE note IS NOT NULL').fetchone()[0],
                  complete=get_meta(db, 'validate_complete', False), elapsed_seconds=round(seconds, 2))
    write_json(directory / 'validation_report.json', result)
    return result


def reuse_checks(db, previous, selected, done):
    """Reuse valid cached records only for matching IDs, paths and stat signatures."""
    previous = previous.resolve(strict=True)
    old = open_catalog(previous)
    count = 0
    batch = []
    try:
        if (get_meta(old, 'validation_config') or {}).get('version') != VERSION:
            raise ValueError('Previous validation uses a different algorithm version')
        cache = {r['image_id']: tuple(r) for r in old.execute("SELECT * FROM checks WHERE status='ok'")}
        for row in selected:
            image_id, key, root, relative, size, declared, width, height = row
            existing = cache.get(image_id)
            if image_id in done or existing is None:
                continue
            if (existing[1], existing[2], existing[8]) != (key, relative, size):
                continue
            if declared and existing[4] != declared.lower():
                continue

            if width and height and (width, height) != (existing[6], existing[7]):
                continue
            try:
                stat = (Path(root)/relative).stat()
            except OSError:
                continue
            if (stat.st_size, stat.st_mtime_ns) != (existing[8], existing[9]):
                continue
            batch.append(existing)
            if len(batch) >= 1024:
                db.executemany('INSERT INTO checks VALUES (?,?,?,?,?,?,?,?,?,?,?)', batch)
                db.commit()
                done.update(r[0] for r in batch)
                count += len(batch)
                batch.clear()
                if count % 10240 == 0:
                    print(f'  reused {count:,} cached validations', flush=True)
        db.executemany('INSERT INTO checks VALUES (?,?,?,?,?,?,?,?,?,?,?)', batch)
        db.commit()
        done.update(r[0] for r in batch)
        count += len(batch)
    finally:
        old.close()
    print(f'Reused {count:,} valid records from previous snapshot', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    p.add_argument('--work-dir', type=Path, default=DEFAULT_WORK)
    p.add_argument('--limit', type=int, default=0, help='0 = all; otherwise stratified pilot')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=6, help='Maximum SSD workers; HDD uses at most two')
    p.add_argument('--reuse-from', type=Path, help='Optional quality.sqlite from a previous snapshot')
    args = p.parse_args()
    if args.limit < 0 or not 1 <= args.workers <= 16:
        p.error('invalid limit or workers')
    start = time.monotonic()
    cat = open_catalog(args.catalog)
    db = open_work(args.work_dir)
    try:
        config = dict(version=VERSION, limit=args.limit, seed=args.seed)
        if get_meta(db, 'catalog') is None:
            set_meta(db, 'catalog', identity(args.catalog))
            set_meta(db, 'validation_config', config)
        elif get_meta(db, 'catalog') != identity(args.catalog) or get_meta(db, 'validation_config') != config:
            raise ValueError('Snapshot or selection changed; use a different work directory')
        db.execute('''CREATE TABLE IF NOT EXISTS checks (image_id TEXT PRIMARY KEY,
            root_key TEXT NOT NULL, relative_path TEXT NOT NULL, status TEXT NOT NULL,
            sha256 TEXT, phash TEXT, width INTEGER, height INTEGER, bytes INTEGER, mtime_ns INTEGER, note TEXT)''')
        db.commit()
        if get_meta(db, 'validate_complete'):
            print('Validation already completed. Use another work directory to revalidate.', flush=True)
            return 0
        selected = select(cat, args.limit, args.seed)
        expected = len(selected)
        set_meta(db, 'expected', expected)
        done = {r[0] for r in db.execute('SELECT image_id FROM checks')}
        if args.reuse_from:
            if args.reuse_from.resolve() == (args.work_dir/'quality.sqlite').resolve():
                raise ValueError('Previous database must be separate from the current work directory')
            reuse_checks(db, args.reuse_from, selected, done)
        pending = [row for row in selected if row[0] not in done]
        db.commit()
        print(f'Validation: {len(done):,} cached; {len(pending):,} pending; total {expected:,}', flush=True)
        count = len(done)
        processed = 0
        groups = defaultdict(list)
        for row in pending:
            groups[row[1]].append(row)
        for key, group in groups.items():
            hdd = Path(group[0][2]).drive.upper() == 'G:'
            workers = min(args.workers, 2) if hdd else args.workers

            if key in ('met', 'cleveland'):
                workers = min(workers, 2)
            print(f'  {key}: {len(group):,} files; {workers} workers', flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for offset in range(0, len(group), 32):
                    result = list(pool.map(check_image, group[offset:offset+32]))
                    db.executemany('INSERT INTO checks VALUES (?,?,?,?,?,?,?,?,?,?,?)', result)
                    db.commit()
                    count += len(result)
                    processed += len(result)
                    if processed % 256 < len(result) or offset + len(result) == len(group):
                        progress('Validation', count, expected, start, processed)
        if count != expected:
            raise ValueError('Validation row count mismatch')
        set_meta(db, 'validate_complete', True)
        db.commit()
        print(report(db, args.work_dir, time.monotonic()-start), flush=True)
        return 0
    except KeyboardInterrupt:
        db.rollback()
        report(db, args.work_dir, time.monotonic()-start)
        print('\nStopped. Repeat the same command to resume.', flush=True)
        return 130
    finally:
        db.close()
        cat.close()


if __name__ == '__main__':
    raise SystemExit(main())

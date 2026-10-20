import argparse
from pathlib import Path
import time

import numpy as np

from dataset.catalog_quality import (DEFAULT_CATALOG, DEFAULT_WORK, get_meta, open_work, progress,
                             require_catalog, require_complete, set_meta, write_json)


def hamming(values):
    if hasattr(np, 'bitwise_count'):
        return np.bitwise_count(values)

    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    return lut[values.view(np.uint8).reshape(values.shape + (8,))].sum(axis=-1)


def candidates(hashes, radius):
    """Yield distinct hash pairs in one band bucket; bounded temporary arrays."""
    step = 256
    for left in range(0, len(hashes), step):
        a = hashes[left:left+step]
        for right in range(left, len(hashes), step):
            b = hashes[right:right+step]
            distances = hamming(a[:, None] ^ b[None, :])
            mask = distances <= radius
            if left == right:
                mask &= np.triu(np.ones(mask.shape, dtype=bool), k=1)
            for i, j in zip(*np.nonzero(mask)):
                lo, hi = sorted((int(a[i]), int(b[j])))
                yield f'{lo:016x}', f'{hi:016x}', int(distances[i, j])


def initialize(db, radius):
    existing = get_meta(db, 'dedup_radius')
    if existing is not None:
        if existing != radius:
            raise ValueError('Resume with the original radius or use a new work directory')
        return
    db.executescript('''CREATE TABLE IF NOT EXISTS exact_map (
            image_id TEXT PRIMARY KEY, canonical_id TEXT NOT NULL, sha256 TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS exact_canonical ON exact_map(canonical_id);
        CREATE TABLE IF NOT EXISTS visual_groups (phash TEXT PRIMARY KEY, canonical_count INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS visual_pairs (hash_a TEXT NOT NULL, hash_b TEXT NOT NULL,
            distance INTEGER NOT NULL, PRIMARY KEY(hash_a,hash_b));''')
    db.execute('''INSERT INTO exact_map
        WITH groups AS (SELECT sha256,min(image_id) AS canonical_id FROM checks
            WHERE status='ok' GROUP BY sha256)
        SELECT c.image_id,g.canonical_id,c.sha256 FROM checks c JOIN groups g USING(sha256)
        WHERE c.status='ok' ''')
    db.execute('''INSERT INTO visual_groups SELECT c.phash,count(*) FROM checks c
        JOIN exact_map m ON c.image_id=m.canonical_id AND m.image_id=m.canonical_id
        GROUP BY c.phash''')
    set_meta(db, 'dedup_radius', radius)
    set_meta(db, 'dedup_bucket', 0)
    db.commit()


def report(db, directory, seconds):
    valid, canonical = db.execute('SELECT count(*),count(DISTINCT canonical_id) FROM exact_map').fetchone()
    same = db.execute('SELECT count(*),coalesce(sum(canonical_count),0) FROM visual_groups WHERE canonical_count>1').fetchone()
    result = dict(valid_images=valid, canonical_images=canonical, exact_duplicate_records=valid-canonical,
                  exact_duplicate_groups=db.execute('SELECT count(*) FROM (SELECT canonical_id FROM exact_map GROUP BY canonical_id HAVING count(*)>1)').fetchone()[0],
                  identical_phash_groups=same[0], images_in_identical_phash_groups=same[1],
                  distinct_phash_candidate_pairs=db.execute('SELECT count(*) FROM visual_pairs').fetchone()[0],
                  radius=get_meta(db, 'dedup_radius'), complete=get_meta(db, 'dedup_complete', False),
                  elapsed_seconds=round(seconds,2))
    write_json(directory / 'duplicates_report.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    p.add_argument('--work-dir', type=Path, default=DEFAULT_WORK)
    p.add_argument('--radius', type=int, default=3, choices=range(4))
    args = p.parse_args()
    start = time.monotonic()
    db = open_work(args.work_dir)
    try:
        require_complete(db, 'validate')
        require_catalog(db, args.catalog)
        initialize(db, args.radius)
        if get_meta(db, 'dedup_complete'):
            print('Duplicate search already completed.', flush=True)
            return 0
        hashes = np.fromiter((int(r[0], 16) for r in db.execute('SELECT phash FROM visual_groups')), dtype=np.uint64)
        cursor = get_meta(db, 'dedup_bucket', 0)
        initial = cursor
        total = 4 * 65536
        print(f'Unique perceptual hashes: {len(hashes):,}; searching 4 bands; radius {args.radius}', flush=True)


        for band in range(cursor // 65536, 4):
            values = ((hashes >> np.uint64(band*16)) & np.uint64(65535)).astype(np.int32)
            order = np.argsort(values, kind='stable')
            sorted_values = values[order]
            bounds = np.searchsorted(sorted_values, np.arange(65537))
            for bucket in range(max(0, cursor-band*65536), 65536):
                lo, hi = int(bounds[bucket]), int(bounds[bucket+1])
                if hi-lo>1 and args.radius:
                    db.executemany('INSERT OR IGNORE INTO visual_pairs VALUES (?,?,?)',
                                   candidates(hashes[order[lo:hi]], args.radius))
                cursor = band*65536+bucket+1
                if cursor % 512 == 0:
                    set_meta(db, 'dedup_bucket', cursor)
                    db.commit()
                    if cursor % 8192 == 0 or cursor == total:
                        progress('pHash buckets', cursor, total, start, cursor-initial)
        set_meta(db, 'dedup_complete', True)
        db.commit()
        print(report(db, args.work_dir, time.monotonic()-start), flush=True)
        return 0
    except KeyboardInterrupt:
        db.rollback()
        print('\nStopped. Repeat the same command to resume.', flush=True)
        return 130
    finally:
        db.close()


if __name__ == '__main__':
    raise SystemExit(main())

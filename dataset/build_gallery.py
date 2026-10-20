import argparse
import hashlib
import json
from pathlib import Path
import time

from dataset.catalog_quality import (DEFAULT_CATALOG, DEFAULT_WORK, open_catalog, open_work, progress,
                             require_catalog, require_complete, write_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    p.add_argument('--work-dir', type=Path, default=DEFAULT_WORK)
    args = p.parse_args()
    start = time.monotonic()
    catalog, db = open_catalog(args.catalog), open_work(args.work_dir)
    try:
        require_complete(db, 'dedup')
        require_catalog(db, args.catalog)
        total = db.execute('SELECT count(*) FROM exact_map WHERE image_id=canonical_id').fetchone()[0]
        if not total:
            raise ValueError('No valid images to export')
        validated = iter(db.execute('''SELECT c.image_id,c.sha256,c.phash,c.width,c.height,c.bytes
            FROM checks c JOIN exact_map m ON c.image_id=m.image_id
            WHERE m.image_id=m.canonical_id ORDER BY c.image_id'''))
        item = next(validated, None)
        output = args.work_dir / 'gallery.jsonl'
        temporary = output.with_suffix('.jsonl.tmp')
        digest = hashlib.sha256()
        count = 0
        with temporary.open('wb') as stream:
            for r in catalog.execute('''SELECT i.image_id,i.source,i.source_id,i.split,i.root_key,
                    i.relative_path,i.image_type,r.path FROM images i JOIN roots r USING(root_key)
                    ORDER BY i.image_id'''):
                if item is None:
                    break
                if r['image_id'] != item['image_id']:
                    continue
                row = dict(row_index=count, image_id=r['image_id'], source=r['source'], source_id=r['source_id'],
                           split=r['split'], root_key=r['root_key'], relative_path=r['relative_path'],
                           path=str(Path(r['path'])/r['relative_path']), image_type=r['image_type'],
                           sha256=item['sha256'], phash=item['phash'], width=item['width'], height=item['height'],
                           bytes=item['bytes'])
                line = (json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n').encode('utf-8')
                stream.write(line)
                digest.update(line)
                count += 1
                item = next(validated, None)
                if count % 10000 == 0 or count == total:
                    progress('Gallery', count, total, start, count)
        if count != total or item is not None:
            raise ValueError('Gallery does not match canonical ID list')
        temporary.replace(output)
        result = dict(images=count, sha256=digest.hexdigest(), bytes=output.stat().st_size,
                      elapsed_seconds=round(time.monotonic()-start,2), visual_candidates_removed=False)
        write_json(args.work_dir/'gallery_report.json', result)
        print(result, flush=True)
        return 0
    except KeyboardInterrupt:
        print('\nStopped. Repeat the export; the previous completed gallery is preserved.', flush=True)
        return 130
    finally:
        catalog.close()
        db.close()


if __name__ == '__main__':
    raise SystemExit(main())

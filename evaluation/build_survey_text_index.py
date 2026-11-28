import argparse
import json
import os
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

from evaluation.survey_builder import CATALOG, OUTPUT

DEFAULT_INDEX = OUTPUT / 'text_search.sqlite'


def museum_text(title, source_id, source, metadata):
    parts = [title] if title else []
    if source == 'wikiart':
        parts.append(source_id.replace('_', ' ').replace('-', ' ').replace('/', ' '))
    try:
        tags = json.loads(metadata).get('tags') or []
        if isinstance(tags, list):
            for tag in tags:
                if isinstance(tag, str):
                    parts.append(tag)
                elif isinstance(tag, dict):
                    for field in ('term', 'label', 'name'):
                        if isinstance(tag.get(field), str):
                            parts.append(tag[field])
                            break
        elif isinstance(tags, str):
            parts.append(tags)
    except (ValueError, AttributeError):
        pass
    return ' '.join(x for x in parts if x).strip()


def build(catalog, output):
    catalog, output = catalog.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f'Index already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.building-' + uuid4().hex)
    start = time.monotonic()
    source = sqlite3.connect(catalog.as_uri() + '?mode=ro', uri=True)
    target = sqlite3.connect(temporary)
    count = 0
    try:
        target.execute("""CREATE VIRTUAL TABLE docs USING fts5(image_id UNINDEXED,
            source UNINDEXED,image_type UNINDEXED,provenance UNINDEXED,content,
            tokenize='porter unicode61')""")
        target.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        def append(rows):
            nonlocal count
            target.executemany('INSERT INTO docs VALUES (?,?,?,?,?)', rows)
            count += len(rows)
            if count % 25000 < len(rows):
                print(f'Indexed {count:,} texts | {time.monotonic()-start:.1f}s', flush=True)
        cursor = source.execute("""SELECT i.image_id,i.source,i.image_type,c.provenance,c.caption
            FROM captions c JOIN images i ON i.image_id=c.image_id WHERE length(c.caption)>0""")
        while batch := cursor.fetchmany(5000):
            append(batch)
        cursor = source.execute("""SELECT image_id,source,image_type,title,source_id,source_metadata
            FROM images WHERE source IN ('met','cleveland','nga','paris_musees','wikiart')""")
        while batch := cursor.fetchmany(5000):
            docs = []
            for image_id, name, kind, title, source_id, metadata in batch:
                content = museum_text(title, source_id, name, metadata)
                if content:
                    docs.append((image_id,name,kind,'title_and_tags',content))
            append(docs)
        stat = catalog.stat()
        target.executemany('INSERT INTO meta VALUES (?,?)', [('catalog', str(catalog)),
            ('catalog_bytes',str(stat.st_size)),('catalog_mtime_ns',str(stat.st_mtime_ns)),
            ('documents',str(count))])
        target.commit()
        print('Optimizing FTS index...', flush=True)
        target.execute("INSERT INTO docs(docs) VALUES('optimize')")
        target.commit()
    finally:
        source.close()
        target.close()

    temporary.replace(output)
    print(f'Ready: {output} | {count:,} documents | {output.stat().st_size/2**20:.1f} MiB | {time.monotonic()-start:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--output', type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    build(args.catalog, args.output)

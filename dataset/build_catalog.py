import argparse
import csv
import json
import os
from pathlib import Path
import sqlite3


BASE = Path(__file__).resolve().parents[1]
SCHEMA = """
CREATE TABLE roots (root_key TEXT PRIMARY KEY, path TEXT NOT NULL);
CREATE TABLE images (
    image_id TEXT PRIMARY KEY, source TEXT NOT NULL, source_id TEXT NOT NULL,
    split TEXT, root_key TEXT NOT NULL REFERENCES roots(root_key),
    relative_path TEXT NOT NULL, image_type TEXT NOT NULL, type_basis TEXT NOT NULL,
    title TEXT, author TEXT, license TEXT, license_url TEXT, source_url TEXT,
    width INTEGER, height INTEGER, bytes INTEGER NOT NULL,
    declared_sha256 TEXT, sha256 TEXT, validation_status TEXT NOT NULL DEFAULT 'pending',
    source_metadata TEXT NOT NULL
);
CREATE TABLE classes (taxonomy TEXT NOT NULL, label_id TEXT NOT NULL, name TEXT NOT NULL,
    PRIMARY KEY (taxonomy, label_id));
CREATE TABLE labels (image_id TEXT NOT NULL REFERENCES images(image_id),
    taxonomy TEXT NOT NULL, label_id TEXT NOT NULL, confidence REAL, provenance TEXT NOT NULL,
    FOREIGN KEY (taxonomy, label_id) REFERENCES classes(taxonomy, label_id));
CREATE TABLE captions (image_id TEXT NOT NULL REFERENCES images(image_id),
    provenance TEXT NOT NULL, caption TEXT NOT NULL);
CREATE TABLE emotion_annotations (image_id TEXT NOT NULL REFERENCES images(image_id),
    emotion TEXT NOT NULL, utterance TEXT NOT NULL, repetition INTEGER NOT NULL);
CREATE TABLE issues (source TEXT NOT NULL, source_id TEXT, issue TEXT NOT NULL);
"""


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def files_at(path):
    with os.scandir(path) as scan:
        return {entry.name: entry.stat().st_size for entry in scan
                if entry.is_file() and entry.name.lower().endswith(('.jpg', '.jpeg', '.png'))}


def root(db, key, path):
    path = path.resolve(strict=True)
    db.execute('INSERT INTO roots VALUES (?, ?)', (key, str(path)))
    return path


def image(db, image_id, source, source_id, split, key, relative, kind, basis, size,
          metadata, *, title=None, author=None, license=None, license_url=None,
          source_url=None, width=None, height=None, declared_sha256=None):
    db.execute('''INSERT INTO images (image_id, source, source_id, split, root_key,
        relative_path, image_type, type_basis, title, author, license, license_url,
        source_url, width, height, bytes, declared_sha256, source_metadata)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
        (image_id, source, str(source_id), split, key, relative, kind, basis, title,
         author, license, license_url, source_url, width, height, size,
         declared_sha256, encoded(metadata)))


def issue(db, source, source_id, message):
    db.execute('INSERT INTO issues VALUES (?, ?, ?)', (source, str(source_id), message))


def label(db, image_id, taxonomy, label_id, name, provenance, confidence=1.0):
    db.execute('INSERT OR IGNORE INTO classes VALUES (?, ?, ?)', (taxonomy, label_id, name))
    db.execute('INSERT INTO labels VALUES (?, ?, ?, ?, ?)',
               (image_id, taxonomy, label_id, confidence, provenance))


def museums(db, data, originals, include_paris):
    for source, folder in [('met', originals / 'met'), ('cleveland', originals / 'cleveland'),
                           ('nga', data / 'nga')] + ([('paris_musees', data / 'paris_musees')]
                                                    if include_paris else []):
        print('Museum:', source, flush=True)
        folder = root(db, source, folder)
        if source == 'paris_musees':
            with sqlite3.connect((folder / 'state.sqlite').as_uri() + '?mode=ro', uri=True) as state:
                pending = state.execute("SELECT count(*) FROM objects WHERE status='pending'").fetchone()[0]
            if pending:
                raise ValueError(f'Paris Musées still has {pending} pending files')
        available = files_at(folder / 'images')
        with (folder / 'manifest.jsonl').open(encoding='utf-8-sig') as stream:
            for line in stream:
                if not line.strip():
                    continue
                r = json.loads(line)
                relative = Path(r['file_path'])
                if relative.parent.as_posix() != 'images' or relative.name not in available:
                    issue(db, source, r['source_id'], 'missing image: ' + str(relative))
                    continue
                classification = r.get('classification') or ''
                c = classification.lower()
                kind = ('painting' if c.startswith('painting') else 'photo' if c.startswith('photograph')
                        else 'graphic' if c.startswith(('drawing', 'print')) else 'unknown')
                image(db, r['image_id'], source, r['source_id'], None, source,
                      relative.as_posix(), kind, 'museum classification', available[relative.name], r,
                      title=r.get('title'), author=r.get('artist'), license=r.get('license'),
                      license_url=r.get('license_url'), source_url=r.get('source_url'),
                      width=r.get('width'), height=r.get('height'), declared_sha256=r.get('sha256'))
                if classification:
                    label(db, r['image_id'], 'museum_classification', classification, classification, source)
                for tag in r.get('tags') or []:
                    name = tag.get('term') if isinstance(tag, dict) else str(tag)
                    if name:
                        label(db, r['image_id'], 'museum_tag', name, name, source)
        db.commit()


def wikiart(db, data):
    print('WikiArt and ArtEmis', flush=True)
    folder = root(db, 'wikiart', data / 'WikiArt')
    mapping = {}
    for style in sorted(p for p in folder.iterdir() if p.is_dir()):
        for filename, size in sorted(files_at(style).items()):
            stem = Path(filename).stem
            original_id = f'{style.name}/{stem}'
            image_id = f'wikiart:{original_id}'
            mapping[(style.name, stem)] = image_id
            image(db, image_id, 'wikiart', original_id, None, 'wikiart',
                  f'{style.name}/{filename}', 'painting', 'WikiArt collection', size,
                  {'art_style': style.name, 'painting': stem})
            label(db, image_id, 'wikiart_style', style.name, style.name.replace('_', ' '), 'folder')
    for r in rows(data / 'ArtEmis/artemis_dataset_release_v0.csv'):
        key = (r['art_style'], r['painting'])
        image_id = mapping.get(key)
        if image_id is None:
            issue(db, 'artemis', '/'.join(key), 'annotation without local artwork')
            continue
        db.execute('INSERT INTO emotion_annotations VALUES (?, ?, ?, ?)',
                   (image_id, r['emotion'], r['utterance'], int(r['repetition'] or 1)))
    for r in rows(data / 'ArtEmis/ola_dataset_release_v0.csv'):
        key = (r['art_style'], r['painting'])
        image_id = mapping.get(key)
        if image_id is None:
            issue(db, 'artemis_ola', '/'.join(key), 'annotation without local artwork')
            continue
        db.execute('INSERT INTO captions VALUES (?, ?, ?)', (image_id, 'artemis_ola', r['utterance']))
    db.commit()


def coco(db, data):
    folder = root(db, 'coco2017', data / 'coco2017')
    for split, expected in [('train2017', 118287), ('val2017', 5000)]:
        print('COCO:', split, flush=True)
        available = files_at(folder / split)
        with (folder / 'annotations' / f'captions_{split}.json').open(encoding='utf-8') as stream:
            r = json.load(stream)
        if len(available) != expected or len(r['images']) != expected:
            raise ValueError(f'Unexpected COCO {split} file count')
        licenses = {x['id']: x for x in r['licenses']}
        mapping = {}
        for row in r['images']:
            image_id = f'coco2017:{split}:{row["id"]}'
            mapping[row['id']] = image_id
            lic = licenses[row['license']]
            image(db, image_id, 'coco2017', row['id'], split, 'coco2017',
                  f'{split}/{row["file_name"]}', 'photo', 'COCO collection', available[row['file_name']], row,
                  license=lic['name'], license_url=lic['url'], source_url=row.get('flickr_url'),
                  width=row['width'], height=row['height'])
        db.executemany('INSERT INTO captions VALUES (?, ?, ?)',
                       ((mapping[a['image_id']], 'coco_caption', a['caption']) for a in r['annotations']))
        del r
        with (folder / 'annotations' / f'instances_{split}.json').open(encoding='utf-8') as stream:
            r = json.load(stream)
        cats = {c['id']: c['name'] for c in r['categories']}
        db.executemany('INSERT OR IGNORE INTO classes VALUES (?, ?, ?)',
                       (('coco_object', str(cid), name) for cid, name in cats.items()))
        pairs = {(a['image_id'], a['category_id']) for a in r['annotations']}
        db.executemany('INSERT INTO labels VALUES (?, ?, ?, ?, ?)',
                       ((mapping[i], 'coco_object', str(c), 1.0, 'coco_instances') for i, c in sorted(pairs)))
        del r, pairs
        db.commit()


def openimages(db, data, oi, include_train):
    annotations = oi / 'annotations'
    classes = {r['LabelName']: r['DisplayName'] for r in rows(annotations / 'oidv7-class-descriptions.csv')}
    db.executemany('INSERT INTO classes VALUES (?, ?, ?)',
                   (('openimages_v7', key, name) for key, name in classes.items()))
    splits = [('validation', 'val', 41620, 'validation-images-with-rotation.csv'),
              ('test', 'test', 125436, 'test-images-with-rotation.csv')]
    if include_train:
        splits.append(('train', 'train', 1743042, 'train-images-boxable-with-rotation.csv'))
    for split, short, expected, metadata in splits:
        print('Open Images:', split, flush=True)
        location = oi / split
        if not location.is_dir():
            location = data / 'openimages_v7/images' / split
        key = f'openimages_{split}'
        folder = root(db, key, location)
        available = files_at(folder)
        if len(available) != expected:
            raise ValueError(f'Open Images {split}: expected {expected}, found {len(available)}')
        mapping = {}
        for r in rows(annotations / metadata):
            source_id = r['ImageID']
            filename = source_id + '.jpg'
            if filename not in available:
                continue
            image_id = f'openimages_v7:{split}:{source_id}'
            mapping[source_id] = image_id
            image(db, image_id, 'openimages_v7', source_id, split, key, filename,
                  'photo', 'Open Images domain (provisional)', available[filename], r,
                  title=r.get('Title'), author=r.get('Author'), license_url=r.get('License'),
                  source_url=r.get('OriginalLandingURL'))
            if len(mapping) % 100000 == 0:
                print(f'  images: {len(mapping):,}/{expected:,}', flush=True)
        if len(mapping) != expected:
            raise ValueError(f'Open Images {split}: {expected - len(mapping)} images have no metadata')
        batch = []
        for line_number, r in enumerate(rows(annotations / f'oidv7-{short}-annotations-human-imagelabels.csv'), 1):
            if line_number % 500000 == 0:
                print(f'  annotation rows scanned: {line_number:,}', flush=True)
            image_id = mapping.get(r['ImageID'])
            if image_id is None:
                continue
            if r['LabelName'] not in classes:
                issue(db, 'openimages_v7', r['ImageID'], 'unknown class '+r['LabelName'])
                continue
            batch.append((image_id, 'openimages_v7', r['LabelName'], float(r['Confidence']), r['Source']))
            if len(batch) >= 20000:
                db.executemany('INSERT INTO labels VALUES (?, ?, ?, ?, ?)', batch)
                batch.clear()
        db.executemany('INSERT INTO labels VALUES (?, ?, ?, ?, ?)', batch)
        db.commit()


def summarize(db):
    return {
        'images': db.execute('SELECT count(*) FROM images').fetchone()[0],
        'by_source_split': [dict(source=s, split=t, count=n, bytes=b) for s, t, n, b in db.execute(
            'SELECT source, split, count(*), sum(bytes) FROM images GROUP BY source, split')],
        'by_type': dict(db.execute('SELECT image_type,count(*) FROM images GROUP BY image_type')),
        'labels': dict(db.execute('SELECT taxonomy,count(*) FROM labels GROUP BY taxonomy')),
        'captions': dict(db.execute('SELECT provenance,count(*) FROM captions GROUP BY provenance')),
        'artemis_annotations': db.execute('SELECT count(*) FROM emotion_annotations').fetchone()[0],
        'artemis_artworks': db.execute('SELECT count(DISTINCT image_id) FROM emotion_annotations').fetchone()[0],
        'issues': [dict(source=s, issue=i, count=n) for s, i, n in db.execute(
            'SELECT source,issue,count(*) FROM issues GROUP BY source,issue')],
        'declared_hashes': db.execute('SELECT count(*) FROM images WHERE declared_sha256 IS NOT NULL').fetchone()[0],
        'validated_images': db.execute("SELECT count(*) FROM images WHERE validation_status='ok'").fetchone()[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=BASE / 'data')
    parser.add_argument('--museum-originals', type=Path, default=Path('G:/paintings/data'))
    parser.add_argument('--openimages-root', type=Path, default=Path('G:/OpenImages'))
    parser.add_argument('--output', type=Path, default=BASE / 'prepared/catalog')
    parser.add_argument('--include-train', action='store_true')
    parser.add_argument('--include-paris', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target, temporary = out / 'catalog.sqlite', out / 'catalog.building.sqlite'
    if target.exists() or temporary.exists():
        parser.error('Output exists; choose a fresh --output directory for a new snapshot')
    db = sqlite3.connect(temporary)
    try:
        db.execute('PRAGMA foreign_keys=ON')
        db.executescript(SCHEMA)
        museums(db, args.data_root, args.museum_originals, args.include_paris)
        wikiart(db, args.data_root)
        coco(db, args.data_root)
        openimages(db, args.data_root, args.openimages_root, args.include_train)
        print('Creating indexes and checking catalog', flush=True)
        db.executescript('''CREATE INDEX images_source ON images(source, split);
            CREATE INDEX images_type ON images(image_type);
            CREATE INDEX labels_image ON labels(image_id);
            CREATE INDEX labels_category ON labels(taxonomy, label_id, confidence);
            CREATE INDEX captions_image ON captions(image_id);
            CREATE INDEX emotions_image ON emotion_annotations(image_id);''')
        db.commit()
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok' or db.execute('PRAGMA foreign_key_check').fetchone():
            raise ValueError('Catalog integrity check failed')
        report = summarize(db)
        report['included_openimages_train'] = args.include_train
        report['included_paris_musees'] = args.include_paris
        report['schema_version'] = 1
    finally:
        db.close()
    temporary.replace(target)
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

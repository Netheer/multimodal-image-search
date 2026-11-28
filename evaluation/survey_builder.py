import argparse
from functools import lru_cache
import hashlib
import io
import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import uuid4

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'prepared/catalog_full/catalog.sqlite'
QUALITY = ROOT / 'prepared/catalog_full/quality/quality.sqlite'
OUTPUT = ROOT / 'prepared/survey_builder'
TYPES = ('visual', 'text', 'color', 'emotion', 'multimodal', 'cross_domain')
SOURCES = ('cleveland', 'coco2017', 'met', 'nga', 'openimages_v7', 'paris_musees', 'wikiart')
KINDS = ('painting', 'photo', 'graphic', 'unknown')
LIMIT = 36
TEXT_INDEX = OUTPUT / 'text_search.sqlite'
STOPWORDS = set('a an the in on at of for from with and or by to is are was were be being some this that these those it its as into near about over under there image picture photo photograph painting showing depicting'.split())
FIELDS = """i.image_id,i.source,i.source_id,i.split,i.image_type,i.title,i.author,
    i.license,i.license_url,i.source_url,i.relative_path,i.root_key"""


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


class Builder:
    def __init__(self, catalog=CATALOG, quality=QUALITY, output=OUTPUT):
        self.catalog = Path(catalog).resolve()
        self.quality = Path(quality).resolve()
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        with self.db() as c:
            c.execute('SELECT image_id FROM images LIMIT 1').fetchone()
        with self.db(self.quality) as c:
            c.execute('SELECT image_id FROM checks LIMIT 1').fetchone()

    def db(self, path=None):
        c = sqlite3.connect((path or self.catalog).as_uri() + '?mode=ro', uri=True, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA query_only=ON')
        return c

    def search(self, q, mode, source='', kind='', offset=0, public_domain=False, relaxed=False):
        q = q.strip()
        if not 1 <= len(q) <= 150 or offset < 0 or offset > 5000:
            raise ValueError('Enter a term (1–150 characters); offset ≤ 5000')
        if source and source not in SOURCES or kind and kind not in KINDS:
            raise ValueError('Unknown source or image type')
        if mode == 'sentence':
            return self.search_sentence(q, source, kind, offset, public_domain, relaxed)
        if mode == 'title':
            sql = f"""SELECT {FIELDS},coalesce(i.title,i.relative_path) AS matched
                FROM images i WHERE (instr(lower(coalesce(i.title,'')),lower(?))>0
                OR (i.source='wikiart' AND instr(lower(i.source_id),lower(?))>0))"""
            params = [q, q]
        elif mode == 'label':

            sql = f"""SELECT {FIELDS},c.name AS matched
                FROM classes c CROSS JOIN labels l CROSS JOIN images i
                WHERE instr(lower(c.name),lower(?))>0
                AND l.taxonomy=c.taxonomy AND l.label_id=c.label_id
                AND l.image_id=i.image_id AND (l.confidence IS NULL OR l.confidence>0)"""
            params = [q]
        elif mode == 'caption':
            sql = f"""SELECT {FIELDS},cp.caption AS matched FROM captions cp CROSS JOIN images i
                WHERE instr(lower(cp.caption),lower(?))>0 AND i.image_id=cp.image_id"""
            params = [q]
        else:
            raise ValueError('Unknown search mode')
        if source:
            sql += ' AND i.source=?'
            params.append(source)
        if kind:
            sql += ' AND i.image_type=?'
            params.append(kind)
        if public_domain:
            sql += " AND (i.license IN ('CC0','Public Domain') OR i.license_url LIKE '%/publicdomain/%')"

        sql += ' LIMIT ? OFFSET ?'
        params += [LIMIT + 1, offset]
        with self.db() as c:
            rows = c.execute(sql, params).fetchall()
        seen = set()
        results = []
        for r in rows[:LIMIT]:
            if r['image_id'] not in seen:
                results.append(self.public(r))
                seen.add(r['image_id'])
        return dict(results=results, next_offset=offset + LIMIT if len(rows) > LIMIT else None, offset=offset)

    def search_sentence(self, q, source, kind, offset, public_domain, relaxed):

        index = self.output / 'text_search.sqlite'
        if not index.exists() and self.output == OUTPUT.resolve():
            index = TEXT_INDEX
        if not index.exists():
            raise ValueError('Text index missing. Run build_survey_text_index.py first.')
        terms = list(dict.fromkeys(t for t in re.findall(r'[a-z0-9]+', q.lower()) if t not in STOPWORDS))[:16]
        if not terms:
            raise ValueError('Enter meaningful English words, e.g. boat mountain lake')
        operator = ' OR ' if relaxed else ' AND '
        match = operator.join('"' + t + '"' for t in terms)
        uri = index.resolve().as_uri() + '?mode=ro'

        sql = "SELECT image_id,content FROM docs WHERE docs MATCH ?"
        params = [match]
        if source:
            sql += " AND source=?"
            params.append(source)
        if kind:
            sql += " AND image_type=?"
            params.append(kind)
        sql += " ORDER BY rank LIMIT ? OFFSET ?"
        params += [LIMIT + 1, offset]
        with sqlite3.connect(uri, uri=True) as fts:
            meta = dict(fts.execute('SELECT key,value FROM meta'))
            if meta['catalog'] != str(self.catalog) or int(meta['catalog_bytes']) != self.catalog.stat().st_size:
                raise ValueError('Text index belongs to a different catalogue')
            rows = fts.execute(sql, params).fetchall()
        seen, result = set(), []
        with self.db() as c:
            for image_id, content in rows[:LIMIT]:
                if image_id in seen:
                    continue
                r = c.execute(f"SELECT {FIELDS} FROM images i WHERE i.image_id=?", (image_id,)).fetchone()
                if r is None:
                    continue
                if public_domain and not (r['license'] in ('CC0','Public Domain') or
                                           '/publicdomain/' in (r['license_url'] or '')):
                    continue
                item = self.public(r)
                item['matched'] = content
                result.append(item)
                seen.add(image_id)
        return dict(results=result, next_offset=offset + LIMIT if len(rows) > LIMIT else None,
                    offset=offset, terms=terms, match='any' if relaxed else 'all')

    @staticmethod
    def public(row):
        result = dict(row)
        result.pop('root_key', None)
        result['thumbnail'] = '/api/image?' + urlencode(dict(id=result['image_id']))
        return result

    def image(self, image_id):
        with self.db() as c:
            r = c.execute(f"""SELECT {FIELDS},r.path AS root_path FROM images i
                JOIN roots r USING(root_key) WHERE i.image_id=?""", (image_id,)).fetchone()
        if r is None:
            raise FileNotFoundError('Unknown image ID')
        return r

    @lru_cache(maxsize=256)
    def thumbnail(self, image_id):
        r = self.image(image_id)
        with Image.open(Path(r['root_path']) / r['relative_path']) as source:
            source.draft('RGB', (480, 480))
            image = ImageOps.exif_transpose(source).convert('RGB')
            image.thumbnail((480, 480))
            out = io.BytesIO()
            image.save(out, 'JPEG', quality=82)
            return out.getvalue()

    def item(self, image_id):
        r = self.image(image_id)
        with self.db(self.quality) as c:
            quality = c.execute("""SELECT c.status,c.sha256,m.canonical_id FROM checks c
                LEFT JOIN exact_map m ON m.image_id=c.image_id WHERE c.image_id=?""", (image_id,)).fetchone()
        if quality is None or quality['status'] != 'ok':
            raise ValueError(f'Image not validated: {image_id}')
        result = self.public(r)
        result.pop('root_path', None)
        result.update(sha256=quality['sha256'], canonical_id=quality['canonical_id'] or image_id)
        return result

    def draft(self):
        path = self.output / 'draft.json'
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'questions': []}

    def save(self, data):
        kind = data.get('type')
        if kind not in TYPES:
            raise ValueError('Invalid question type')
        prompt = str(data.get('prompt', '')).strip()
        query_text = str(data.get('query_text', '')).strip()
        if not 1 <= len(prompt) <= 1000 or len(query_text) > 1024:
            raise ValueError('Question prompt required; text ≤ 1024 characters')
        ref = data.get('reference')
        options = data.get('options')
        if not isinstance(options, list) or not 2 <= len(options) <= 4 or any(not isinstance(x, str) for x in options):
            raise ValueError('Select 2–4 candidate images')
        if len(set(options)) != len(options) or ref in options:
            raise ValueError('Reference and options must be distinct')
        if kind != 'text' and not ref:
            raise ValueError('Reference image required')
        if kind in ('text', 'multimodal') and not query_text:
            raise ValueError('English text query required')
        if kind == 'text' and ref:
            raise ValueError('Text-only question must not have a reference image')
        records = [self.item(x) for x in options]
        reference = self.item(ref) if ref else None
        all_items = records + ([reference] if reference else [])
        if len({x['sha256'] for x in all_items}) != len(all_items):
            raise ValueError('Question contains identical files (SHA-256)')
        if kind == 'emotion' and any(x['source'] == 'wikiart' or x['canonical_id'].startswith('wikiart:') for x in all_items):
            raise ValueError('Emotion questions must use non-WikiArt images to avoid training leakage')
        if kind == 'cross_domain':
            art = ('painting', 'graphic')
            ref_type = reference['image_type']
            allowed = art if ref_type == 'photo' else ('photo',) if ref_type in art else ()
            if not allowed or any(x['image_type'] not in allowed for x in records):
                raise ValueError('Cross-domain: photo → paintings/graphics, or painting/graphic → photos')
        with self.lock:
            draft = self.draft()
            duplicate = next((x for x in draft['questions'] if x['type'] == kind and
                              x['prompt'] == prompt and x['query_text'] == query_text and
                              (x['reference']['image_id'] if x['reference'] else None) == ref and
                              [o['image_id'] for o in x['options']] == options), None)
            if duplicate:
                raise ValueError('This question already exists')
            question = dict(id=uuid4().hex[:12], type=kind, prompt=prompt, query_text=query_text,
                            reference=reference, options=records)
            draft['questions'].append(question)
            atomic_json(self.output / 'draft.json', draft)
        return question

    def remove(self, question_id):
        with self.lock:
            draft = self.draft()
            old = len(draft['questions'])
            draft['questions'] = [q for q in draft['questions'] if q['id'] != question_id]
            if old == len(draft['questions']):
                raise ValueError('Question not found')
            atomic_json(self.output / 'draft.json', draft)
        return draft

    def freeze(self):
        with self.lock:
            draft = self.draft()
            if not draft['questions']:
                raise ValueError('No questions to freeze')
            issued = datetime.now(timezone.utc).isoformat()
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            body = dict(format_version=1, frozen_utc=issued, method='metadata_selection_no_model_answers',
                        questions=draft['questions'])
            data = (json.dumps(body, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
            digest = hashlib.sha256(data).hexdigest()
            path = self.output / f'frozen_{stamp}_{digest[:12]}.json'
            with path.open('xb') as f:
                f.write(data)
            return dict(filename=path.name, sha256=digest, questions=len(body['questions']))


def serve(builder, port):
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, code, data, mime):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, code, value):
            self.send_data(code, json.dumps(value, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

        def do_GET(self):
            url = urlsplit(self.path)
            p = parse_qs(url.query)
            get = lambda key, default='': p.get(key, [default])[0]
            try:
                if url.path == '/':
                    self.send_data(200, (Path(__file__).resolve().parent / 'survey_builder_ui.html').read_bytes(), 'text/html; charset=utf-8')
                elif url.path == '/api/search':
                    self.send_json(200, builder.search(get('q'), get('mode','title'), get('source'), get('kind'),
                                  int(get('offset','0')), get('public_domain') == 'true', get('relaxed')=='true'))
                elif url.path == '/api/image':
                    self.send_data(200, builder.thumbnail(get('id')), 'image/jpeg')
                elif url.path == '/api/draft':
                    self.send_json(200, builder.draft())
                else:
                    self.send_json(404, {'error': 'Not found'})
            except (ValueError, KeyError) as e:
                self.send_json(400, {'error': str(e)})
            except (OSError, sqlite3.Error) as e:
                self.send_json(500, {'error': str(e)})

        def do_POST(self):
            origin = self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
                self.send_json(403, {'error': 'Origin not allowed'})
                return
            try:
                n = int(self.headers.get('Content-Length', '0'))
                if not 0 < n <= 20000 or self.headers.get_content_type() != 'application/json':
                    raise ValueError('Expected JSON ≤ 20 KB')
                p = json.loads(self.rfile.read(n))
                if not isinstance(p, dict):
                    raise ValueError('Expected object')
                if self.path == '/api/save':
                    self.send_json(200, builder.save(p))
                elif self.path == '/api/remove':
                    self.send_json(200, builder.remove(p['id']))
                elif self.path == '/api/freeze':
                    self.send_json(200, builder.freeze())
                else:
                    self.send_json(404, {'error': 'Not found'})
            except (ValueError, KeyError, TypeError) as e:
                self.send_json(400, {'error': str(e)})
            except (OSError, sqlite3.Error) as e:
                self.send_json(500, {'error': str(e)})

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'Survey builder: http://127.0.0.1:{port}/ | drafts: {builder.output}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8767)
    p.add_argument('--catalog', type=Path, default=CATALOG)
    p.add_argument('--quality', type=Path, default=QUALITY)
    p.add_argument('--output', type=Path, default=OUTPUT)
    args = p.parse_args()
    serve(Builder(args.catalog, args.quality, args.output), args.port)


if __name__ == '__main__':
    main()

import argparse
import base64
import gc
import hashlib
import io
import json
import multiprocessing
import re
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image, ImageOps, ImageColor

from color.color_encoder import color_config, color_embedding, rerank_color
from emotion.labels import ARTEMIS_LABELS
from indexing.index_semantic import scan_committed
from models.semantic_encoder import MODELS, SemanticEncoder

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ('visual', 'color', 'emotion')
MAX_BODY = 36 * 1024 * 1024


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Gallery:
    def __init__(self, identity):
        self.path = Path(identity['path'])
        n = identity['gallery_rows']
        self.offsets = np.empty(n, dtype=np.int64)
        self.codes = {k: np.empty(n, dtype=np.int16) for k in ('source', 'image_type')}
        self.names = {k: {} for k in self.codes}
        digest = hashlib.sha256()
        offset = count = 0
        with self.path.open('rb') as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                if i >= n or row['row_index'] != i:
                    raise ValueError('Gallery row_index mismatch')
                self.offsets[i] = offset
                digest.update(line)
                offset += len(line)
                count += 1
                for k, codes in self.codes.items():
                    value = row.get(k) or 'unknown'
                    codes[i] = self.names[k].setdefault(value, len(self.names[k]))
        if count != n or digest.hexdigest() != identity['sha256']:
            raise ValueError('Gallery has changed since indexing')

    def row(self, i):
        with self.path.open('rb') as f:
            f.seek(int(self.offsets[i]))
            return json.loads(f.readline())


class ModelPool:
    def __init__(self, manifest):
        self.manifest = manifest
        self.key = self.encoder = None

    def get(self, key):
        if key != self.key:
            import torch
            self.encoder = self.key = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.backends.cuda.enable_cudnn_sdp(self.manifest.get('global_cudnn_sdpa', False))
            self.encoder = SemanticEncoder(
                key, max_num_patches=self.manifest['max_num_patches'],
                qwen_max_pixels=self.manifest['qwen_max_pixels'],
                qwen_patch_proj=self.manifest['qwen_patch'], qwen_sdpa=self.manifest['qwen_sdpa'])
            self.key = key
        return self.encoder


def decode_image(encoded):
    if not isinstance(encoded, str):
        raise ValueError('image must contain base64')
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > 25 * 1024 * 1024:
            raise ValueError('Image exceeds 25 MiB')
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as im:
                if im.width * im.height > 40_000_000:
                    raise ValueError('Image exceeds 40 megapixels')
                return ImageOps.exif_transpose(im)
    except Exception as exc:
        raise ValueError('Unable to decode image: ' + str(exc)) from exc


def top_indices(scores, count):
    if len(scores) <= count:
        return np.arange(len(scores))
    return np.argpartition(scores, -count)[-count:]


class SearchIndex:
    def __init__(self, path, workers=4, allow_partial=False):
        self.path = Path(path).resolve()
        self.manifest = read_json(self.path / 'manifest.json')
        for key, spec in self.manifest['models'].items():
            if (spec['repo'], spec['revision'], spec['dimension']) != MODELS[key]:
                raise ValueError(f'Incompatible model in index: {key}')
        processed, valid, failed = scan_committed(self.path, self.manifest)
        self.complete = processed == self.manifest['gallery']['selected_rows']
        if not valid or (not self.complete and not allow_partial):
            raise ValueError('Index empty or incomplete; use --allow-partial for a committed snapshot')
        self.gallery = Gallery(self.manifest['gallery'])
        self.shards = []
        cursor = 0
        for folder in sorted((self.path / 'shards').glob('shard_*')):
            rows = np.load(folder / 'row_indices.npy', allow_pickle=False)
            if len(rows):
                self.shards.append((folder, cursor, cursor + len(rows), rows))
                cursor += len(rows)

        if cursor != valid:
            raise ValueError('Index changed during startup; restart')
        self.rows = np.concatenate([s[3] for s in self.shards])
        if (self.rows < 0).any() or (self.rows >= len(self.gallery.offsets)).any() or np.any(np.diff(self.rows) <= 0):
            raise ValueError('Invalid gallery linkage')
        self.color = 'color_descriptor' in self.manifest
        if self.color:
            expected = self.manifest['color_descriptor']
            if color_config() != expected or hashlib.sha256((self.path / 'color_codebook.npz').read_bytes()).hexdigest() != expected['codebook_sha256']:
                raise ValueError('Incompatible CIELAB codebook')
        self.heads = {}
        self.head_errors = {}
        for key in self.manifest['models']:
            try:
                self.heads[key] = self.load_head(key)
            except Exception as exc:
                self.head_errors[key] = str(exc)
        self.models = ModelPool(self.manifest)
        self.workers = workers
        self.executor = None
        self.lock = threading.Lock()

    def load_head(self, key):
        folder = self.path / 'emotion' / key
        if not (folder / 'manifest.json').exists():
            raise ValueError('ArtEmis head not trained/indexed')
        m = read_json(folder / 'manifest.json')
        if (not m.get('complete') or m['index_sha256'] != hashlib.sha256((self.path / 'manifest.json').read_bytes()).hexdigest()
                or m['model_revision'] != MODELS[key][1] or tuple(m['labels']) != ARTEMIS_LABELS
                or m['representation'] != 'sqrt_probability'
                or m['head_sha256'] != hashlib.sha256((folder / 'head.npz').read_bytes()).hexdigest()):
            raise ValueError('Emotion artifact incompatible')
        with np.load(folder / 'head.npz', allow_pickle=False) as data:
            w, b = data['weight'].astype(np.float32), data['bias'].astype(np.float32)
        if w.shape != (9, MODELS[key][2]) or b.shape != (9,) or not np.isfinite(w).all() or not np.isfinite(b).all():
            raise ValueError('Invalid emotion head')
        for shard, start, end, _ in self.shards:
            values = np.load(folder / 'shards' / (shard.name + '.npy'), mmap_mode='r', allow_pickle=False)
            if values.shape != (end - start, 9) or values.dtype != np.float32:
                raise ValueError('Invalid emotion shard')
        return w, b

    def status(self):
        return dict(index=self.path.name, complete=self.complete, indexed=len(self.rows),
                    gallery_rows=len(self.gallery.offsets), color=self.color,
                    models={k: dict(repo=MODELS[k][0], dimension=MODELS[k][2], emotion=k in self.heads)
                            for k in self.manifest['models']},
                    filters={k: sorted(v) for k, v in self.gallery.names.items()},
                    emotions=list(ARTEMIS_LABELS))

    def array(self, folder, component, key):
        if component == 'emotion':
            path = self.path / 'emotion' / key / 'shards' / (folder.name + '.npy')
        else:
            path = folder / (('color' if component == 'color' else key) + '.npy')
        return np.load(path, mmap_mode='r', allow_pickle=False)

    def query(self, payload):
        with self.lock:
            return self._query(payload)

    def _query(self, p):
        start_time = time.perf_counter()
        key = p.get('model', 'siglip2')
        if key not in self.manifest['models']:
            raise ValueError('Unknown model')
        text = p.get('text', '')
        if not isinstance(text, str) or len(text) > 1024:
            raise ValueError('Text must be at most 1024 characters')
        text = text.strip()
        supplied = p.get('weights', {'visual': 100})
        if not isinstance(supplied, dict):
            raise ValueError('weights must be an object')
        weights = {c: float(supplied.get(c, 0)) for c in COMPONENTS}
        if any(not np.isfinite(v) or v < 0 or v > 100 for v in weights.values()) or not sum(weights.values()):
            raise ValueError('Set at least one valid weight (0–100)')
        weights = {c: v / sum(weights.values()) for c, v in weights.items() if v}
        count = int(p.get('count', 24))
        if not 1 <= count <= 100:
            raise ValueError('count must be between 1 and 100')
        image = decode_image(p['image']) if p.get('image') else None
        rgb = image.convert('RGB') if image is not None else None
        q = {}
        if 'visual' in weights and not (text or rgb is not None):
            raise ValueError('Visual search needs text or image')
        if 'color' in weights:
            if not self.color:
                raise ValueError('Color index unavailable')
            palette = p.get('palette')
            if palette:
                if not isinstance(palette, list) or not 1 <= len(palette) <= 8 or any(not isinstance(c, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', c) for c in palette):
                    raise ValueError('Palette needs 1–8 hexadecimal colors')
                strip = Image.new('RGB', (32 * len(palette), 32))
                for i, color in enumerate(palette):
                    strip.paste(ImageColor.getrgb(color), (i * 32, 0, (i + 1) * 32, 32))
                q['color'] = color_embedding(strip)
            elif image is not None:
                q['color'] = color_embedding(image)
            else:
                raise ValueError('Color search needs image or palette')
        if 'emotion' in weights:
            if key not in self.heads:
                raise ValueError('ArtEmis head unavailable for this model')
            mood = p.get('emotion')
            if mood:
                if mood not in ARTEMIS_LABELS:
                    raise ValueError('Unknown emotion')
                q['emotion'] = np.eye(9, dtype=np.float32)[ARTEMIS_LABELS.index(mood)]
            elif rgb is None:
                raise ValueError('Emotion search requires image or explicit emotion')
        eligible = np.ones(len(self.rows), dtype=bool)
        for field in ('source', 'image_type'):
            value = p.get(field)
            if value:
                if value not in self.gallery.names[field]:
                    raise ValueError(f'Unknown {field}')
                eligible &= self.gallery.codes[field][self.rows] == self.gallery.names[field][value]
        if not eligible.any():
            return dict(results=[], count=0, candidates=0, eligible=0, weights=weights,
                        seconds=time.perf_counter() - start_time)
        if 'visual' in weights or ('emotion' in weights and 'emotion' not in q):
            encoder = self.models.get(key)
            visual_image = None
            if rgb is not None and (not text or ('emotion' in weights and 'emotion' not in q)):
                visual_image = encoder.encode_images([rgb])[0]
            if 'visual' in weights:
                if text and rgb is not None:
                    q['visual'] = encoder.encode_combined([rgb], [text])[0]
                elif text:
                    q['visual'] = encoder.encode_texts([text])[0]
                else:
                    q['visual'] = visual_image
            if 'emotion' in weights and 'emotion' not in q:
                w, b = self.heads[key]
                logits = w @ visual_image + b
                probs = np.exp(logits - logits.max())
                q['emotion'] = np.sqrt(probs / probs.sum())


        shortlist = max(300, count)
        best = {c: (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)) for c in weights}
        for folder, lo, hi, _ in self.shards:
            local = np.flatnonzero(eligible[lo:hi])
            if not len(local):
                continue
            for c, query in q.items():
                values = self.array(folder, c, key)
                scores = np.asarray(values[local], dtype=np.float32) @ query
                take = top_indices(scores, shortlist)
                ids = np.concatenate((best[c][0], lo + local[take]))
                scores = np.concatenate((best[c][1], scores[take]))
                take = top_indices(scores, shortlist)
                best[c] = ids[take], scores[take]
        positions = np.unique(np.concatenate([v[0] for v in best.values()]))
        vectors = {c: np.empty((len(positions), len(query)), dtype=np.float32) for c, query in q.items()}
        for folder, lo, hi, _ in self.shards:
            a, b = np.searchsorted(positions, [lo, hi])
            if a != b:
                for c in vectors:
                    vectors[c][a:b] = self.array(folder, c, key)[positions[a:b] - lo]
        scores = {}
        cosine = distance = None
        if 'visual' in q:
            cosine = np.clip(vectors['visual'] @ q['visual'], -1, 1)
            scores['visual'] = (cosine + 1) / 2
        if 'emotion' in q:
            scores['emotion'] = np.clip(vectors['emotion'] @ q['emotion'], 0, 1)
        if 'color' in q:
            if self.workers > 1 and self.executor is None:
                self.executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context('spawn'))
            order, d, similarities = rerank_color(q['color'], vectors['color'], np.arange(len(positions)),
                                                   workers=self.workers, executor=self.executor)
            scores['color'], distance = np.empty_like(d), np.empty_like(d)
            scores['color'][order], distance[order] = similarities, d
        final = sum(weights[c] * scores[c] for c in weights)
        result = []
        for i in np.lexsort((positions, -final))[:count]:
            row_id = int(self.rows[positions[i]])
            row = self.gallery.row(row_id)
            result.append(dict(row_index=row_id, image_id=row['image_id'], source=row['source'],
                               image_type=row.get('image_type'), score=float(final[i]),
                               scores={c: float(v[i]) for c, v in scores.items()},
                               cosine=None if cosine is None else float(cosine[i]),
                               wasserstein=None if distance is None else float(distance[i]),
                               image_url=f'/api/image?row={row_id}'))
        return dict(results=result, count=len(result), candidates=len(positions),
                    eligible=int(eligible.sum()), weights=weights, seconds=time.perf_counter() - start_time)

    @lru_cache(maxsize=256)
    def thumbnail(self, row):
        pos = np.searchsorted(self.rows, row)
        if pos == len(self.rows) or self.rows[pos] != row:
            raise FileNotFoundError('Row not indexed')
        path = self.gallery.row(row)['path']
        with Image.open(path) as source:
            source.draft('RGB', (512, 512))
            image = ImageOps.exif_transpose(source).convert('RGB')
            image.thumbnail((512, 512))
        output = io.BytesIO()
        image.save(output, 'JPEG', quality=83)
        return output.getvalue()

    def close(self):
        if self.executor:
            self.executor.shutdown()


def serve(index, port):
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, code, data, mime):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def json(self, code, value):
            self.send_data(code, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8')

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path == '/':
                    self.send_data(200, (Path(__file__).resolve().parent / 'semantic_search_ui.html').read_bytes(), 'text/html; charset=utf-8')
                elif url.path == '/api/status':
                    self.json(200, index.status())
                elif url.path == '/api/image':
                    self.send_data(200, index.thumbnail(int(parse_qs(url.query)['row'][0])), 'image/jpeg')
                else:
                    self.json(404, {'error': 'Not found'})
            except (OSError, ValueError, KeyError):
                self.json(404, {'error': 'Image unavailable'})

        def do_POST(self):
            if self.path != '/api/search':
                self.json(404, {'error': 'Not found'})
                return

            origin = self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
                self.json(403, {'error': 'Origin not allowed'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_BODY:
                    self.json(413, {'error': 'Invalid request size'})
                    return
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError('Expected JSON')
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError('Expected object')
                self.json(200, index.query(data))
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                self.json(400, {'error': str(exc)})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.json(500, {'error': f'Search failed: {exc}'})

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Search ready: http://127.0.0.1:{port}/ | {len(index.rows):,} indexed images', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        index.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=ROOT / 'prepared/semantic_search_pilot')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--color-workers', type=int, default=4)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.color_workers <= 16:
        parser.error('color-workers must be 1–16')
    print(f'Opening index {args.index} ...', flush=True)
    serve(SearchIndex(args.index, args.color_workers, args.allow_partial), args.port)


if __name__ == '__main__':
    main()

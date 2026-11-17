import argparse
import csv
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
from PIL import Image

from emotion.labels import ARTEMIS_LABELS
from indexing.index_semantic import atomic_json, scan_committed, writer_lock
from models.semantic_encoder import MODELS

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / 'data/ArtEmis/artemis_dataset_release_v0.csv'
PREPROCESS = ('inference_dtype', 'max_num_patches', 'qwen_max_pixels',
              'qwen_patch', 'qwen_sdpa', 'global_cudnn_sdpa')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_array(path, array=None, **fields):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        if array is not None:
            np.save(f, array, allow_pickle=False)
        else:
            np.savez(f, **fields)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def votes(path):
    counts = {}
    labels = {label: i for i, label in enumerate(ARTEMIS_LABELS)}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'art_style', 'painting', 'emotion'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected ArtEmis v1 CSV')
        for row in reader:
            key = row['art_style'] + '/' + row['painting']
            label = row['emotion'].strip().lower().replace('_', ' ')
            if label not in labels:
                raise ValueError(f'Unknown emotion {label}')
            if key not in counts:
                counts[key] = np.zeros(len(labels), dtype=np.int32)
            counts[key][labels[label]] += 1
    print(f'ArtEmis: {len(counts):,} artworks, {sum(int(x.sum()) for x in counts.values()):,} annotations', flush=True)
    return counts


def prepare(args):
    counts = votes(args.annotations)
    with sqlite3.connect(args.catalog.resolve().as_uri() + '?mode=ro', uri=True) as db:
        rows = db.execute("""SELECT i.image_id,i.source_id,i.relative_path,r.path,i.bytes
            FROM images i JOIN roots r ON i.root_key=r.root_key WHERE i.source='wikiart'
            ORDER BY i.image_id""").fetchall()
    matched = [r for r in rows if r[1] in counts]
    if not matched:
        raise ValueError('No matching WikiArt IDs in catalog')
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(matched))
    count = min(args.limit or len(matched), len(matched))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'gallery.jsonl'
    if path.exists():
        raise FileExistsError(f'Immutable training gallery already exists: {path}')
    print(f'Matched {len(matched):,}; selecting {count:,} artworks with seed {args.seed}', flush=True)
    tmp = path.with_suffix('.tmp')
    valid = skipped = 0
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for pos in order:
            image_id, source_id, relative_path, root, size = matched[int(pos)]
            image_path = Path(root) / relative_path
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
            except (OSError, ValueError, Image.DecompressionBombError):
                skipped += 1
                continue
            row = dict(row_index=valid, image_id=image_id, source_id=source_id,
                       source='wikiart', root_key='wikiart', relative_path=relative_path,
                       path=str(image_path.resolve()), image_type='painting', split=None,
                       width=width, height=height, bytes=size)
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
            valid += 1
            if valid % 1000 == 0 or valid == count:
                print(f'Prepare {valid:,}/{count:,} | unreadable {skipped}', flush=True)
            if valid == count:
                break
    if valid < 30:
        raise ValueError('Too few readable training artworks')
    tmp.replace(path)
    atomic_json(args.output / 'selection.json', dict(count=valid, matched=len(matched),
                seed=args.seed, skipped=skipped, annotations_sha256=sha(args.annotations), gallery_sha256=sha(path)))
    print(f'Training gallery: {path} | {valid:,} images', flush=True)


def open_index(path):
    manifest = read_json(path / 'manifest.json')
    processed, valid, failed = scan_committed(path, manifest)
    if processed != manifest['gallery']['selected_rows'] or not valid:
        raise ValueError('Complete semantic index required')
    for key, value in manifest['models'].items():
        if (value['repo'], value['revision'], value['dimension']) != MODELS[key]:
            raise ValueError(f'Unknown model revision: {key}')
    return manifest


def collect(index, manifest, counts):
    path = Path(manifest['gallery']['path'])
    match, ids = {}, set()
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for i, line in enumerate(f):
            digest.update(line)
            row = json.loads(line)
            if row['row_index'] != i:
                raise ValueError('Invalid gallery ordering')
            if row['source'] == 'wikiart' and row['source_id'] in counts:
                match[i] = row['source_id']
    if digest.hexdigest() != manifest['gallery']['sha256']:
        raise ValueError('Gallery changed since indexing')
    selected, target, artwork_ids = [], [], []
    for folder in sorted((index / 'shards').glob('shard_*')):
        rows = np.load(folder / 'row_indices.npy', allow_pickle=False)
        local = []
        for pos, row in enumerate(rows):
            key = match.get(int(row))
            if key is not None and key not in ids:
                labels = counts[key]
                local.append(pos)
                target.append(labels / labels.sum())
                artwork_ids.append(key)
                ids.add(key)
        if local:
            selected.append((folder, np.asarray(local, dtype=np.int64)))
    n = len(artwork_ids)
    if n < 30:
        raise ValueError(f'Not enough matched valid artworks: {n}')
    return selected, np.asarray(target, dtype=np.float32), artwork_ids


def split_indices(n, seed):
    order = np.random.default_rng(seed).permutation(n)
    heldout = max(1, n // 10)
    return order[2 * heldout:], order[:heldout], order[heldout:2 * heldout]


def metrics(probs, targets):
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    ce = -np.mean(np.sum(targets * np.log(np.maximum(probs, 1e-12)), axis=1))
    entropy = -np.mean(np.sum(targets * np.log(np.maximum(targets, 1e-12)), axis=1))
    chosen = probs.argmax(axis=1)
    return dict(cross_entropy=float(ce), kl=float(max(0, ce - entropy)),
                brier=float(np.mean(np.sum((probs - targets) ** 2, axis=1))),
                majority_accuracy=float(np.mean(targets[np.arange(len(probs)), chosen] == targets.max(axis=1))),
                vote_agreement=float(np.mean(targets[np.arange(len(probs)), chosen])))


def fit(features, targets, split, args):
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available, use --device cpu')
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    x = torch.from_numpy(features).to(device)
    y = torch.from_numpy(targets).to(device)
    train, val, test = [torch.as_tensor(a, device=device) for a in split]
    head = torch.nn.Linear(x.shape[1], y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    best_loss, best, best_epoch = float('inf'), None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(train), generator=generator).to(device)
        total_loss = 0.0
        head.train()
        for batch in train[order].split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        head.eval()
        with torch.no_grad():
            val_loss = torch.nn.functional.cross_entropy(head(x[val]), y[val]).item()
        train_loss = total_loss / len(train)
        if not np.isfinite(val_loss) or not np.isfinite(train_loss):
            raise ValueError('Non-finite training loss')
        history.append(dict(epoch=epoch, train_ce=train_loss, validation_ce=val_loss))
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch = val_loss, epoch
            best = {k: v.detach().clone() for k, v in head.state_dict().items()}
        print(f'Epoch {epoch:2}/{args.epochs} | train CE {train_loss:.4f} | validation CE {val_loss:.4f} | best {best_loss:.4f}', flush=True)
        if epoch - best_epoch >= args.patience:
            print('Early stopping', flush=True)
            break
    head.load_state_dict(best)
    with torch.no_grad():
        pred = head(x[test]).softmax(dim=-1).cpu().numpy()
        vp = head(x[val]).softmax(dim=-1).cpu().numpy()
    baseline = np.broadcast_to(targets[split[0]].mean(axis=0), targets[split[2]].shape)
    return {k: v.cpu().numpy() for k, v in best.items()}, dict(
        best_epoch=best_epoch, validation=metrics(vp, targets[split[1]]),
        test=metrics(pred, targets[split[2]]), baseline_test=metrics(baseline, targets[split[2]]), history=history)


def train(args):
    manifest = open_index(args.index)
    counts = votes(args.annotations)
    selected, targets, ids = collect(args.index, manifest, counts)
    split = split_indices(len(ids), args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    identity = dict(index_sha256=sha(args.index / 'manifest.json'), annotations_sha256=sha(args.annotations),
                    labels=list(ARTEMIS_LABELS), seed=args.seed, preprocess={k: manifest[k] for k in PREPROCESS},
                    split_sizes=dict(train=len(split[0]), validation=len(split[1]), test=len(split[2])),
                    optimizer=dict(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
                                   epochs=args.epochs, patience=args.patience), vote_rule='one_csv_row_one_vote')
    print(f'Matched {len(ids):,} indexed artworks | split {identity["split_sizes"]}', flush=True)
    with writer_lock(args.output):
        split_path = args.output / 'split.json'
        partition = {name: [ids[i] for i in indices] for name, indices in zip(('train', 'validation', 'test'), split)}
        if split_path.exists() and read_json(split_path) != partition:
            raise ValueError('Output contains a different data split: use another directory')
        atomic_json(split_path, partition)
        report_path = args.output / 'training.json'
        if report_path.exists() and read_json(report_path) != identity:
            raise ValueError('Output contains another training configuration')
        atomic_json(report_path, identity)
        for key in args.models or manifest['models']:
            if key not in manifest['models']:
                raise ValueError(f'Model {key} not in training index')
            out = args.output / key
            out.mkdir(exist_ok=True)
            if (out / 'manifest.json').exists():
                old = read_json(out / 'manifest.json')
                if old.get('complete') and old['head_sha256'] == sha(out / 'head.npz'):
                    print(f'{key}: trained head already complete', flush=True)
                    continue
            dim = MODELS[key][2]
            features = np.empty((len(ids), dim), dtype=np.float32)
            cursor = 0
            for folder, local in selected:
                features[cursor:cursor + len(local)] = np.load(folder / (key + '.npy'), mmap_mode='r', allow_pickle=False)[local]
                cursor += len(local)
            if cursor != len(ids) or not np.isfinite(features).all() or np.max(np.abs(np.linalg.norm(features, axis=1) - 1)) > 0.01:
                raise ValueError('Invalid training embeddings')
            print(f'\nTraining {key}: Linear({dim}, 9)', flush=True)
            start = time.monotonic()
            weights, report = fit(features, targets, split, args)
            atomic_array(out / 'head.npz', **weights)
            atomic_json(out / 'metrics.json', report)
            atomic_json(out / 'manifest.json', dict(**identity, complete=True, model=key,
                        model_revision=MODELS[key][1], head_sha256=sha(out / 'head.npz'), seconds=time.monotonic() - start))
            print(f'{key} test CE {report["test"]["cross_entropy"]:.4f} vs baseline {report["baseline_test"]["cross_entropy"]:.4f}; saved {out}', flush=True)


def probabilities(x, weight, bias):
    logits = np.asarray(x, dtype=np.float32) @ weight.T + bias
    if not np.isfinite(logits).all():
        raise ValueError('Non-finite emotion logits')
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    return np.sqrt(p).astype(np.float32, copy=False)


def apply(args):
    manifest = open_index(args.index)
    folders = sorted((args.index / 'shards').glob('shard_*'))
    index_hash = sha(args.index / 'manifest.json')
    with writer_lock(args.index):
        for key in args.models or manifest['models']:
            source = args.heads / key
            trained = read_json(source / 'manifest.json')
            head_hash = sha(source / 'head.npz')
            if (not trained.get('complete') or trained['model'] != key or trained['head_sha256'] != head_hash
                    or trained['model_revision'] != manifest['models'][key]['revision']
                    or trained['labels'] != list(ARTEMIS_LABELS)
                    or trained['preprocess'] != {k: manifest[k] for k in PREPROCESS}):
                raise ValueError(f'Incompatible trained head for {key}')
            with np.load(source / 'head.npz', allow_pickle=False) as data:
                weight, bias = data['weight'], data['bias']
            if weight.shape != (9, MODELS[key][2]) or bias.shape != (9,):
                raise ValueError('Wrong head shape')
            out = args.index / 'emotion' / key
            (out / 'shards').mkdir(parents=True, exist_ok=True)
            status = dict(index_sha256=index_hash, model_revision=MODELS[key][1],
                          labels=list(ARTEMIS_LABELS), representation='sqrt_probability', head_sha256=head_hash,
                          training_index_sha256=trained['index_sha256'])
            meta = out / 'manifest.json'
            resume = False
            if meta.exists():
                old = read_json(meta)
                same = all(old.get(k) == v for k, v in status.items())
                if not same and not args.replace:
                    raise ValueError(f'{key}: different head already installed; explicitly use --replace')
                resume = same and not args.replace
            atomic_json(meta, dict(**status, complete=False))

            tmp = out / 'head.npz.tmp'
            tmp.write_bytes((source / 'head.npz').read_bytes())
            tmp.replace(out / 'head.npz')
            done = 0
            start = time.monotonic()
            for i, folder in enumerate(folders, 1):
                vectors = np.load(folder / (key + '.npy'), mmap_mode='r', allow_pickle=False)
                dest = out / 'shards' / (folder.name + '.npy')
                valid = False
                if resume and dest.exists():
                    try:
                        values = np.load(dest, mmap_mode='r', allow_pickle=False)
                        valid = (values.shape == (len(vectors), 9) and values.dtype == np.float32
                                 and np.isfinite(values).all() and (values >= 0).all()
                                 and np.allclose((values ** 2).sum(axis=1), 1, atol=1e-5))
                        del values
                    except (OSError, ValueError):
                        pass
                if not valid:
                    atomic_array(dest, probabilities(vectors, weight, bias))
                done += len(vectors)
                if i % 20 == 0 or i == len(folders):
                    print(f'{key}: {i:,}/{len(folders):,} shards | {done:,} images | {done/max(0.001,time.monotonic()-start):,.0f}/s', flush=True)
            atomic_json(meta, dict(**status, complete=True))
            print(f'{key}: emotion index ready', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='command', required=True)
    prep = sp.add_parser('prepare')
    prep.add_argument('--catalog', type=Path, default=ROOT / 'prepared/catalog_full/catalog.sqlite')
    prep.add_argument('--annotations', type=Path, default=ANNOTATIONS)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--limit', type=int, default=12000, help='0 uses all matched artworks')
    prep.add_argument('--seed', type=int, default=42)
    fit_p = sp.add_parser('train')
    fit_p.add_argument('--index', type=Path, required=True)
    fit_p.add_argument('--annotations', type=Path, default=ANNOTATIONS)
    fit_p.add_argument('--output', type=Path, required=True)
    fit_p.add_argument('--models', nargs='+', choices=MODELS)
    fit_p.add_argument('--seed', type=int, default=42)
    fit_p.add_argument('--epochs', type=int, default=40)
    fit_p.add_argument('--patience', type=int, default=8)
    fit_p.add_argument('--batch-size', type=int, default=256)
    fit_p.add_argument('--lr', type=float, default=0.005)
    fit_p.add_argument('--weight-decay', type=float, default=0.01)
    fit_p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    fit_p.add_argument('--threads', type=int, default=4)
    ap = sp.add_parser('apply')
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--heads', type=Path, required=True)
    ap.add_argument('--models', nargs='+', choices=MODELS)
    ap.add_argument('--replace', action='store_true', help='Explicitly replace installed heads and recompute all shards')
    args = p.parse_args()
    if args.command == 'prepare' and args.limit < 0:
        p.error('limit must be >= 0')
    if args.command == 'train' and min(args.epochs, args.patience, args.batch_size, args.threads, args.lr) <= 0:
        p.error('training parameters must be positive')
    {'prepare': prepare, 'train': train, 'apply': apply}[args.command](args)


if __name__ == '__main__':
    main()

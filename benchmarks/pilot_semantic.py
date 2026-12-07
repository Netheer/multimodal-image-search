import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from models.semantic_encoder import MODELS, SemanticEncoder


def load_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--gallery', type=Path, default=Path('prepared/catalog/pilot_quality/gallery.jsonl'))
    parser.add_argument('--drive', default='A:')
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-num-patches', type=int, default=576)
    parser.add_argument('--qwen-max-pixels', type=int, default=512 * 32 * 32)
    parser.add_argument('--qwen-patch-proj', choices=['linear', 'original'], default='linear')
    parser.add_argument('--qwen-sdpa', choices=['auto', 'no-cudnn'], default='no-cudnn')
    parser.add_argument('--output', type=Path, default=Path('prepared/semantic_pilot'))
    parser.add_argument('--barrier-dir', type=Path, help='Wait for a start marker after model warmup')
    args = parser.parse_args()
    if args.limit < 1 or args.batch_size < 1:
        parser.error('limit and batch-size must be positive')
    rows = []
    with args.gallery.open(encoding='utf-8') as file:
        for line in file:
            row = json.loads(line)
            if Path(row['path']).drive.upper() == args.drive.upper():
                rows.append(row)
                if len(rows) == args.limit:
                    break
    if not rows:
        raise RuntimeError('No matching images in gallery')
    print(f'{args.model}: {len(rows):,} images, batch={args.batch_size}', flush=True)
    start = time.perf_counter()
    encoder = SemanticEncoder(args.model, max_num_patches=args.max_num_patches, qwen_max_pixels=args.qwen_max_pixels,
                              qwen_patch_proj=args.qwen_patch_proj, qwen_sdpa=args.qwen_sdpa)
    torch = encoder.torch
    torch.cuda.synchronize()
    print(f'Model loaded in {time.perf_counter() - start:.1f}s', flush=True)
    print('Warming up CUDA (first inference may take a while)...', flush=True)
    warmup = [load_image(r['path']) for r in rows[:min(args.batch_size, len(rows))]]
    encoder.encode_images(warmup)
    del warmup
    torch.cuda.synchronize()
    if args.barrier_dir is not None:
        (args.barrier_dir / f'{args.model}.ready').touch()
        deadline = time.monotonic() + 300
        while not (args.barrier_dir / 'start').exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('Parallel pilot start timed out')
            time.sleep(0.05)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    chunks = []
    for offset in range(0, len(rows), args.batch_size):
        images = [load_image(r['path']) for r in rows[offset:offset + args.batch_size]]
        chunks.append(encoder.encode_images(images))
        count = min(offset + args.batch_size, len(rows))
        if args.model == 'qwen' or offset == 0 or count == len(rows) or count // 32 != offset // 32:
            elapsed = time.perf_counter() - start
            speed = count / elapsed
            print(f'{count:,}/{len(rows):,} | {count / len(rows):.1%} | {speed:.2f} img/s | ETA {(len(rows)-count)/speed:.1f}s', flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30
    if args.barrier_dir is not None:
        (args.barrier_dir / f'{args.model}.encoded').write_text(str(elapsed), encoding='utf-8')
    embeddings = np.concatenate(chunks)
    query_image = load_image(rows[0]['path'])
    texts = ['a landscape painting with mountains', 'a portrait of a person', 'a photograph of a city street']
    query_vectors = {'image': encoder.encode_images([query_image])[0],
                     **dict(zip(texts, encoder.encode_texts(texts))),
                     'combined': encoder.encode_combined([query_image], [texts[0]])[0]}
    rankings = {}
    for name, vector in query_vectors.items():
        scores = embeddings @ vector
        indices = np.argsort(-scores)[:5]
        rankings[name] = [{'image_id': rows[i]['image_id'], 'path': rows[i]['path'], 'score': float(scores[i])} for i in indices]
        print(f'{name}: ' + ', '.join(f"{rows[i]['image_id']} ({scores[i]:.3f})" for i in indices), flush=True)
    report = dict(model=args.model, revision=encoder.revision, count=len(rows), dimension=encoder.dimension,
                  compute_dtype=str(encoder.dtype), combined_mode='native' if args.model == 'qwen' else 'equal_weight_normalized_sum',
                  batch_size=args.batch_size, max_num_patches=args.max_num_patches, qwen_max_pixels=args.qwen_max_pixels,
                  qwen_patch_proj=args.qwen_patch_proj if args.model == 'qwen' else None,
                  qwen_sdpa=args.qwen_sdpa if args.model == 'qwen' else None,
                  elapsed_seconds=elapsed, images_per_second=len(rows)/elapsed, peak_vram_gib=peak,
                  peak_reserved_gib=peak_reserved, self_similarity=float(embeddings[0] @ query_vectors['image']),
                  rankings=rankings, gallery=str(args.gallery), image_ids=[r['image_id'] for r in rows])
    output = args.output / args.model / f'batch_{args.batch_size}_n{len(rows)}_p{args.max_num_patches}_q{args.qwen_max_pixels}'
    if args.model == 'qwen':
        output = output.with_name(output.name + f'_{args.qwen_patch_proj}_{args.qwen_sdpa}')
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'embeddings.npy', embeddings)
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{len(rows)/elapsed:.2f} img/s | peak VRAM {peak:.2f} GiB allocated / {peak_reserved:.2f} GiB reserved | self similarity {report["self_similarity"]:.5f}', flush=True)
    print(f'Results: {output}', flush=True)


if __name__ == '__main__':
    main()

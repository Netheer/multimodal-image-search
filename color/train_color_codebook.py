import argparse
import json
import os
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from color.color_encoder import (CODEBOOK_PATH, COLOR_CONFIG, COLOR_DIMENSION, LUT_BITS, LUT_SIZE,
                           prepare_color_image, srgb_to_lab)


def squared_distances(points, centers):
    d = (points * points).sum(axis=1, keepdims=True) + (centers * centers).sum(axis=1)[None, :]
    d -= 2 * (points @ centers.T)
    return np.maximum(d, 0, out=d)


def kmeans(points, k, rng, iterations):
    if len(points) < k:
        raise ValueError('Not enough training pixels')
    centers = np.empty((k, 3), dtype=np.float32)
    centers[0] = points[rng.integers(len(points))]
    nearest = np.full(len(points), np.inf, dtype=np.float32)
    for i in range(1, k):
        d = ((points - centers[i - 1]) ** 2).sum(axis=1)
        np.minimum(nearest, d, out=nearest)
        total = nearest.sum(dtype=np.float64)
        if total <= 0:
            raise ValueError('Too few distinct palette colors')
        centers[i] = points[rng.choice(len(points), p=nearest.astype(np.float64) / total)]
    previous = float('inf')
    for iteration in range(1, iterations + 1):
        sums = np.zeros((k, 3), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        inertia = 0.0
        for offset in range(0, len(points), 8192):
            batch = points[offset:offset + 8192]
            d = squared_distances(batch, centers)
            labels = d.argmin(axis=1)
            inertia += float(d[np.arange(len(batch)), labels].sum(dtype=np.float64))
            counts += np.bincount(labels, minlength=k)
            for axis in range(3):
                sums[:, axis] += np.bincount(labels, weights=batch[:, axis], minlength=k)
        occupied = counts > 0
        centers[occupied] = (sums[occupied] / counts[occupied, None]).astype(np.float32)
        if not occupied.all():
            centers[~occupied] = points[rng.integers(len(points), size=(~occupied).sum())]
        print(f'K-means {iteration}/{iterations} | mean squared deltaE={inertia / len(points):.3f}', flush=True)
        if np.isfinite(previous) and abs(previous - inertia) / max(previous, 1e-9) < 0.0005:
            break
        previous = inertia
    return centers, iteration


def build_lut(centers):
    first = np.empty(LUT_SIZE, dtype=np.uint8)
    second = np.empty(LUT_SIZE, dtype=np.uint8)
    weight_second = np.empty(LUT_SIZE, dtype=np.float32)
    mask = (1 << LUT_BITS) - 1
    spacing = 1 << (8 - LUT_BITS)
    for offset in range(0, LUT_SIZE, 8192):
        ids = np.arange(offset, min(offset + 8192, LUT_SIZE), dtype=np.int32)
        rgb = np.stack((ids >> (2 * LUT_BITS), (ids >> LUT_BITS) & mask, ids & mask), axis=1)
        rgb = rgb.astype(np.float32) * spacing + (spacing - 1) / 2
        d = squared_distances(srgb_to_lab(rgb), centers)
        rows = np.arange(len(ids))
        near = d.argmin(axis=1)
        near_dist = np.sqrt(d[rows, near])
        d[rows, near] = np.inf
        far = d.argmin(axis=1)
        far_dist = np.sqrt(d[rows, far])
        weight = np.divide(near_dist, near_dist + far_dist, out=np.zeros_like(near_dist),
                           where=(near_dist + far_dist) > 0)
        first[ids], second[ids], weight_second[ids] = near, far, weight
    return first, second, weight_second


def sampled_rows(gallery, rng, per_type):
    groups = defaultdict(list)
    with gallery.open(encoding='utf-8') as file:
        for line in file:
            row = json.loads(line)
            if Path(row['path']).drive.upper() == 'A:' and row['image_type'] in ('photo', 'painting'):
                groups[row['image_type']].append(row)
    count = min(per_type, len(groups['photo']), len(groups['painting']))
    if count < 10:
        raise ValueError('Not enough validated SSD photos and paintings for balanced training')
    rows = []
    for group in ('photo', 'painting'):
        for i in rng.choice(len(groups[group]), size=count, replace=False):
            rows.append(groups[group][i])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', type=Path, default=Path('prepared/catalog/pilot_quality/gallery.jsonl'))
    parser.add_argument('--output', type=Path, default=CODEBOOK_PATH)
    parser.add_argument('--images-per-type', type=int, default=160)
    parser.add_argument('--pixels-per-image', type=int, default=256)
    parser.add_argument('--iterations', type=int, default=25)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.images_per_type, args.pixels_per_image, args.iterations) < 1:
        parser.error('Positive sizes required')
    if args.output.exists():
        parser.error(f'Codebook already exists: {args.output}; keep it immutable for indexing')
    rng = np.random.default_rng(args.seed)
    rows = sampled_rows(args.gallery, rng, args.images_per_type)
    start = time.perf_counter()
    samples = []
    for i, row in enumerate(rows, 1):
        with Image.open(row['path']) as image:
            pixels = np.asarray(prepare_color_image(ImageOps.exif_transpose(image)), dtype=np.uint8).reshape(-1, 3)
        sample = pixels[rng.choice(len(pixels), size=args.pixels_per_image, replace=len(pixels) < args.pixels_per_image)]
        samples.append(srgb_to_lab(sample))
        if i % 32 == 0 or i == len(rows):
            print(f'Sampled images: {i}/{len(rows)}', flush=True)
    points = np.concatenate(samples)
    print(f'{len(points):,} training pixels, {COLOR_DIMENSION} centers; starting K-means', flush=True)
    centers, actual_iterations = kmeans(points, COLOR_DIMENSION, rng, args.iterations)
    print(f'Building {LUT_SIZE:,}-entry 6-bit RGB lookup table...', flush=True)
    first, second, weight_second = build_lut(centers)
    metadata = dict(configuration=COLOR_CONFIG, seed=args.seed, iterations=actual_iterations,
                    pixels_per_image=args.pixels_per_image, samples=len(points), gallery=str(args.gallery.resolve()),
                    image_types=dict(Counter(r['image_type'] for r in rows)),
                    sources=dict(Counter(r['source'] for r in rows)), image_ids=[r['image_id'] for r in rows])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + '.tmp-' + uuid.uuid4().hex)
    with temp.open('wb') as file:
        np.savez_compressed(file, centers=centers, first=first, second=second, weight_second=weight_second,
                            metadata=np.array(json.dumps(metadata, ensure_ascii=False)))
        file.flush()
        os.fsync(file.fileno())
    if args.output.exists():
        raise RuntimeError('Codebook appeared concurrently; refusing to replace it')
    temp.rename(args.output)
    print(f'Saved {args.output}; {time.perf_counter()-start:.1f}s', flush=True)


if __name__ == '__main__':
    main()

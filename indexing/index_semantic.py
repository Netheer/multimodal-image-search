import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import shutil
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from models.semantic_encoder import MODELS, SemanticEncoder
from color.color_encoder import CODEBOOK_PATH, COLOR_DIMENSION, color_config, color_embedding


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GALLERY = ROOT / 'prepared/catalog_full/quality/gallery.jsonl'
DEFAULT_OUTPUT = ROOT / 'prepared/semantic_index'
FORMAT_VERSION = 1


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with temporary.open('w', encoding='utf-8') as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


@contextmanager
def writer_lock(output):
    """Prevent concurrent writers; OS releases lock even after process termination."""
    with (output / '.writer.lock').open('a+b') as file:
        file.seek(0, os.SEEK_END)
        if not file.tell():
            file.write(b'0')
            file.flush()
        file.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def matches(row, drive=None, source=None, split=None):
    return ((not drive or Path(row['path']).drive.upper() == drive.upper())
            and (source is None or row['source'] == source)
            and (split is None or row['split'] == split))


def selected_rows(gallery, drive=None, limit=None, source=None, split=None):
    count = 0
    with gallery.open('rb') as file:
        for expected, line in enumerate(file):
            row = json.loads(line)
            if row['row_index'] != expected:
                raise ValueError(f'Gallery row_index mismatch at line {expected + 1}')
            if not matches(row, drive, source, split):
                continue
            yield row
            count += 1
            if limit is not None and count >= limit:
                return


def gallery_identity(path, drive, limit, source=None, split=None):
    stat = path.stat()
    digest = hashlib.sha256()
    total = selected = 0
    with path.open('rb') as file:
        for total, line in enumerate(file, 1):
            digest.update(line)
            if not (drive or source is not None or split is not None) or matches(json.loads(line), drive, source, split):
                if limit is None or selected < limit:
                    selected += 1
    if not selected:
        raise ValueError('Gallery contains no matching rows')
    after = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError('Gallery changed during inspection')
    result = dict(path=str(path), sha256=digest.hexdigest(), bytes=stat.st_size, gallery_rows=total,
                  selected_rows=selected, drive=drive, limit=limit)
    if source is not None:
        result['source'] = source
    if split is not None:
        result['split'] = split
    return result


def group_rows(rows, max_rows):
    group = []
    for row in rows:
        group.append(row)
        if len(group) == max_rows:
            yield group
            group = []
    if group:
        yield group


def bounded_chunks(rows, max_images, max_bytes):
    """Estimate decoded Pillow RGB storage conservatively at four bytes per pixel."""
    chunk, used = [], 0
    for row in rows:
        size = max(1, int(row['width'])) * max(1, int(row['height'])) * 4
        if chunk and (len(chunk) >= max_images or used + size > max_bytes):
            yield chunk
            chunk, used = [], 0
        chunk.append(row)
        used += size
    if chunk:
        yield chunk


def decode_chunk(rows, on_error, include_color=False):
    valid, images, errors, colors = [], [], [], []
    start = time.perf_counter()
    for row in rows:
        try:
            with Image.open(row['path']) as source:
                oriented = ImageOps.exif_transpose(source)
                image = oriented.convert('RGB')
                if include_color:
                    colors.append(color_embedding(oriented))
            images.append(image)
            valid.append(row['row_index'])
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            details = dict(row_index=row['row_index'], image_id=row['image_id'], path=row['path'],
                           error=f'{type(error).__name__}: {error}')
            if on_error == 'fail':
                raise RuntimeError(f'Unable to decode {details}') from error
            errors.append(details)
    palette = np.stack(colors) if colors else np.empty((0, COLOR_DIMENSION), dtype=np.float32)
    return valid, images, errors, time.perf_counter() - start, palette


def decode_shared_chunk(rows, on_error, include_color=False):
    """Decode once, then publish packed RGB to all GPU worker processes in RAM."""
    started = time.perf_counter()
    valid, images, errors, _, palette = decode_chunk(rows, on_error, include_color)
    size = sum(image.width * image.height * 3 for image in images)
    memory = SharedMemory(create=True, size=max(1, size))
    descriptors = []
    offset = 0
    try:
        for image in images:
            rgb = image.tobytes()
            memory.buf[offset:offset + len(rgb)] = rgb
            descriptors.append((image.width, image.height, offset, len(rgb)))
            offset += len(rgb)
        return valid, (memory, descriptors), errors, time.perf_counter() - started, palette
    except BaseException:
        memory.close()
        memory.unlink()
        raise


def release_shared(payload):
    memory, _ = payload
    memory.close()
    memory.unlink()


_WORKER_ENCODER = None


def init_gpu_worker(key, max_num_patches, qwen_max_pixels):
    global _WORKER_ENCODER
    import torch
    torch.backends.cuda.enable_cudnn_sdp(False)
    _WORKER_ENCODER = SemanticEncoder(key, max_num_patches=max_num_patches, qwen_max_pixels=qwen_max_pixels)
    torch.cuda.synchronize()


def gpu_worker_ready():
    return _WORKER_ENCODER.dimension


def gpu_worker_encode(memory_name, descriptors, batch_size):
    encoder = _WORKER_ENCODER
    torch = encoder.torch
    memory = SharedMemory(name=memory_name)
    try:
        results = []
        for offset in range(0, len(descriptors), batch_size):
            images = []
            for width, height, start, size in descriptors[offset:offset + batch_size]:
                images.append(Image.frombytes('RGB', (width, height), memory.buf[start:start + size]))
            results.append(encoder.encode_images(images))
            del images
        torch.cuda.synchronize()
        array = np.concatenate(results) if results else np.empty((0, encoder.dimension), dtype=np.float32)
        return array, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30
    finally:
        memory.close()


def encode_batch(encoder, images, batch_size, stream):
    torch = encoder.torch
    results = []
    with torch.cuda.stream(stream):
        for offset in range(0, len(images), batch_size):
            result = encoder.encode_images(images[offset:offset + batch_size])
            if result.shape != (min(batch_size, len(images) - offset), encoder.dimension):
                raise RuntimeError('Model returned an unexpected embedding shape')
            results.append(result)
    stream.synchronize()
    return np.concatenate(results) if results else np.empty((0, encoder.dimension), dtype=np.float32)


def make_manifest(args, identity, models):
    packages = {}
    for name in ('torch', 'torchvision', 'transformers', 'open-clip-torch', 'timm', 'qwen-vl-utils', 'numpy', 'pillow'):
        packages[name] = importlib.metadata.version(name)
    manifest = dict(format_version=FORMAT_VERSION, gallery=identity, models={key: dict(repo=MODELS[key][0],
                revision=MODELS[key][1], dimension=MODELS[key][2]) for key in models},
                dtype=args.dtype, inference_dtype='bfloat16', max_num_patches=args.max_num_patches,
                qwen_max_pixels=args.qwen_max_pixels, qwen_patch='linear', qwen_sdpa='no-cudnn',
                global_cudnn_sdpa=False, on_error=args.on_read_error, shard_size=args.shard_size, packages=packages)
    if args.include_color:
        manifest['color_descriptor'] = color_config()
    return manifest


def scan_committed(output, manifest):
    """Trust only complete, contiguous, atomically renamed shards."""
    next_row = valid = failed = 0
    total = manifest['gallery']['selected_rows']
    for path in sorted((output / 'shards').glob('shard_*')):
        if not path.is_dir():
            raise RuntimeError(f'Unexpected shard path {path}')
        record = json.loads((path / 'shard.json').read_text(encoding='utf-8'))
        start, end = record['start'], record['end']
        if start != next_row or end <= start or end > total or path.name != f'shard_{start:09d}_{end:09d}':
            raise RuntimeError(f'Invalid or noncontiguous shard: {path}')
        n = record['valid']
        if n < 0 or record['failed'] < 0 or n + record['failed'] != end - start:
            raise RuntimeError(f'Invalid shard counts: {path}')
        index = np.load(path / 'row_indices.npy', mmap_mode='r', allow_pickle=False)
        if index.shape != (n,) or index.dtype != np.int64 or (n > 1 and np.any(index[1:] <= index[:-1])):
            raise RuntimeError(f'Invalid row indices: {path}')
        for key, model in manifest['models'].items():
            array = np.load(path / f'{key}.npy', mmap_mode='r', allow_pickle=False)
            if array.shape != (n, model['dimension']) or array.dtype != np.dtype(manifest['dtype']):
                raise RuntimeError(f'Invalid embedding array: {path / (key + ".npy")}')
            del array
        if 'color_descriptor' in manifest:
            array = np.load(path / 'color.npy', mmap_mode='r', allow_pickle=False)
            if array.shape != (n, manifest['color_descriptor']['dimension']) or array.dtype != np.dtype(manifest['dtype']):
                raise RuntimeError(f'Invalid color array: {path / "color.npy"}')
            del array
        del index
        next_row, valid, failed = end, valid + n, failed + record['failed']
    return next_row, valid, failed


def save_npy(path, array):
    with path.open('wb') as file:
        np.save(file, array, allow_pickle=False)
        file.flush()
        os.fsync(file.fileno())


def commit_shard(output, start, rows, indices, vectors, errors, dtype, runtime=None):
    end = start + len(rows)
    pending = output / 'shards' / ('pending_' + uuid.uuid4().hex)
    pending.mkdir()
    target = output / 'shards' / f'shard_{start:09d}_{end:09d}'
    save_npy(pending / 'row_indices.npy', np.asarray(indices, dtype=np.int64))
    for key, chunks in vectors.items():
        array = np.concatenate(chunks, axis=0).astype(dtype, copy=False)
        if len(array) != len(indices) or not np.isfinite(array).all():
            raise RuntimeError(f'Invalid output for {key}')
        save_npy(pending / f'{key}.npy', array)
    with (pending / 'errors.jsonl').open('w', encoding='utf-8') as file:
        for error in errors:
            file.write(json.dumps(error, ensure_ascii=False) + '\n')
        file.flush()
        os.fsync(file.fileno())
    atomic_json(pending / 'shard.json', dict(start=start, end=end, valid=len(indices), failed=len(errors), runtime=runtime or {}))
    if target.exists():
        raise RuntimeError(f'Shard already exists: {target}')
    pending.rename(target)


def process_shard(rows, encoders, batches, streams, model_pool, decode_pool, args, current, total, start_time,
                  workers=None, worker_peaks=None):
    indices, errors = [], []
    vectors = {key: [] for key in encoders}
    if args.include_color:
        vectors['color'] = []
    chunks = iter(bounded_chunks(rows, args.chunk_images, args.buffer_mib * 2**20))
    first = next(chunks)
    decoder = decode_shared_chunk if workers is not None else decode_chunk
    future = decode_pool.submit(decoder, first, args.on_read_error, args.include_color)
    processed = 0
    decode_time = wait_time = encode_time = 0.0
    last_progress = 0.0
    model_times = {key: 0.0 for key in encoders}
    try:
        while future is not None:
            waited = time.perf_counter()
            valid, images, failed, decoding, palette = future.result()
            future = None
            try:
                wait_time += time.perf_counter() - waited
                decode_time += decoding
                following = next(chunks, None)
                future = decode_pool.submit(decoder, following, args.on_read_error, args.include_color) if following is not None else None
                indices.extend(valid)
                errors.extend(failed)
                if args.include_color:
                    if palette.shape != (len(valid), COLOR_DIMENSION):
                        raise RuntimeError('Color descriptor count mismatch')
                    vectors['color'].append(palette)
                if failed:
                    print(f'WARNING: {len(failed)} files could not be decoded; excluded from every model.', flush=True)
                    if not valid or (len(errors) >= 8 and len(errors) / (processed + len(valid) + len(failed)) > 0.10):
                        raise RuntimeError('Too many failures in this shard; check drive availability before resuming. '
                                           f'First error: {errors[0]}')
                started = time.perf_counter()
                if workers is not None:
                    memory, descriptors = images
                    jobs = {}
                    try:
                        for key, worker in workers.items():
                            jobs[key] = worker.submit(gpu_worker_encode, memory.name, descriptors, batches[key])
                        for key, job in jobs.items():
                            array, allocated, reserved = job.result()
                            vectors[key].append(array)
                            worker_peaks[key] = (allocated, reserved)
                    finally:
                        wait(jobs.values())
                elif args.execution == 'parallel':
                    jobs = {key: model_pool.submit(encode_batch, encoder, images, batches[key], streams[key])
                            for key, encoder in encoders.items()}
                    for key, job in jobs.items():
                        vectors[key].append(job.result())
                else:
                    for key, encoder in encoders.items():
                        t = time.perf_counter()
                        vectors[key].append(encode_batch(encoder, images, batches[key], streams[key]))
                        model_times[key] += time.perf_counter() - t
                encode_time += time.perf_counter() - started
                processed += len(valid) + len(failed)
            finally:
                if workers is not None:
                    release_shared(images)
                del images
            if processed == len(rows) or time.monotonic() - last_progress >= 5:
                last_progress = time.monotonic()
                elapsed = max(time.perf_counter() - start_time, 1e-6)
                rate = (current + processed - args.resume_position) / elapsed
                remaining = total - current - processed
                print(f'All models: {current + processed:,}/{total:,} | {(current + processed)/total:.2%} | '
                      f'{rate:.2f} img/s | ETA {remaining / max(rate, 1e-9) / 3600:.2f} h | '
                      f'committed {current:,} | decode wait {wait_time:.1f}s', flush=True)
    finally:
        if workers is not None and future is not None and not future.cancel():
            try:
                _, pending_payload, _, _, _ = future.result()
                release_shared(pending_payload)
            except Exception:
                pass
    return indices, vectors, errors, dict(decode_seconds=decode_time, decode_wait_seconds=wait_time,
                                         encode_seconds=encode_time, model_seconds=model_times if args.execution == 'serial' else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', type=Path, default=DEFAULT_GALLERY)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--drive', help='Pilot filter, e.g. A: or G:')
    parser.add_argument('--source', help='Pilot source, e.g. openimages_v7')
    parser.add_argument('--split', help='Pilot split, e.g. train')
    parser.add_argument('--limit', type=int, help='Pilot only: maximum number of selected rows')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=['siglip2', 'mobileclip2', 'qwen'])
    parser.add_argument('--siglip-batch', type=int, default=32)
    parser.add_argument('--mobileclip-batch', type=int, default=64)
    parser.add_argument('--qwen-batch', type=int, default=8)
    parser.add_argument('--chunk-images', type=int, default=64)
    parser.add_argument('--buffer-mib', type=int, default=512, help='Approximate decoded RAM cap per chunk')
    parser.add_argument('--shard-size', type=int, default=2048)
    parser.add_argument('--max-num-patches', type=int, default=576)
    parser.add_argument('--qwen-max-pixels', type=int, default=524288)
    parser.add_argument('--dtype', choices=['float32', 'float16'], default='float32')
    parser.add_argument('--no-color', dest='include_color', action='store_false', help='Legacy semantic-only run; default computes color.npy')
    parser.add_argument('--execution', choices=['parallel', 'serial', 'process'], default='parallel')
    parser.add_argument('--on-read-error', choices=['fail', 'skip'], default='skip')
    parser.add_argument('--stop-after-shards', type=int, help='Controlled pause after this many newly committed shards')
    args = parser.parse_args()
    if min(args.siglip_batch, args.mobileclip_batch, args.qwen_batch, args.chunk_images, args.buffer_mib,
           args.shard_size, args.max_num_patches, args.qwen_max_pixels) < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Sizes must be positive')
    if len(set(args.models)) != len(args.models):
        parser.error('Duplicate models')
    if not args.gallery.is_file():
        parser.error(f'Gallery not found: {args.gallery} (finish build_gallery.py first)')
    args.gallery = args.gallery.resolve()
    args.output = args.output.resolve()
    if args.stop_after_shards is not None and args.stop_after_shards < 1:
        parser.error('stop-after-shards must be positive')
    if (args.drive or args.source or args.split or args.limit is not None) and args.output == DEFAULT_OUTPUT.resolve():
        parser.error('A pilot must use a separate --output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    batches = dict(siglip2=args.siglip_batch, mobileclip2=args.mobileclip_batch, qwen=args.qwen_batch)
    print('Checking immutable gallery and existing shards...', flush=True)
    identity = gallery_identity(args.gallery, args.drive, args.limit, args.source, args.split)
    manifest = make_manifest(args, identity, args.models)
    total = identity['selected_rows']
    with writer_lock(args.output), ExitStack() as stack:
        (args.output / 'shards').mkdir(exist_ok=True)
        manifest_path = args.output / 'manifest.json'
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text(encoding='utf-8'))
            if old != manifest:
                raise RuntimeError('Existing manifest differs: use the same gallery/settings or a new output directory')
        else:
            if any((args.output / 'shards').iterdir()):
                raise RuntimeError('Existing shards without manifest')
            atomic_json(manifest_path, manifest)
        if args.include_color:
            palette_copy = args.output / 'color_codebook.npz'
            expected_hash = manifest['color_descriptor']['codebook_sha256']
            if not palette_copy.exists():
                data = CODEBOOK_PATH.read_bytes()
                if hashlib.sha256(data).hexdigest() != expected_hash:
                    raise RuntimeError('Color codebook changed during setup')
                temporary = palette_copy.with_name(palette_copy.name + '.tmp-' + uuid.uuid4().hex)
                with temporary.open('wb') as file:
                    file.write(data)
                    file.flush()
                    os.fsync(file.fileno())
                temporary.rename(palette_copy)
            if hashlib.sha256(palette_copy.read_bytes()).hexdigest() != expected_hash:
                raise RuntimeError('Saved index color codebook does not match manifest')
        done, valid, failed = scan_committed(args.output, manifest)
        args.resume_position = done
        if done == total:
            summary_path = args.output / 'summary.json'
            existing_summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
            if not existing_summary.get('complete') or existing_summary.get('processed') != done:
                atomic_json(summary_path, dict(complete=True, processed=done, valid=valid, failed=failed))
            print(f'Index embedding shards already complete: {valid:,} valid, {failed:,} failed.', flush=True)
            return
        dimensions = sum(MODELS[key][2] for key in args.models) + (COLOR_DIMENSION if args.include_color else 0)
        output_bytes = (total - done) * (dimensions * np.dtype(args.dtype).itemsize + 8)
        free = shutil.disk_usage(args.output).free
        if free < output_bytes + 512 * 2**20:
            raise RuntimeError(f'Insufficient disk space: need approximately {output_bytes / 2**30:.1f} GiB plus reserve')
        print(f'Selected {total:,}; resumed {done:,}; remaining embedding storage ~{output_bytes / 2**30:.2f} GiB', flush=True)
        encoders = {}
        streams = {}
        workers = None
        worker_peaks = {}
        if args.execution == 'process':
            workers = {}
            ready = {}
            for key in args.models:
                print(f'Starting GPU worker {key}, batch={batches[key]}...', flush=True)
                worker = stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'),
                            initializer=init_gpu_worker, initargs=(key, args.max_num_patches, args.qwen_max_pixels)))
                workers[key] = worker
                ready[key] = worker.submit(gpu_worker_ready)
                encoders[key] = None
            for key, job in ready.items():
                if job.result() != MODELS[key][2]:
                    raise RuntimeError(f'Unexpected model dimension for {key}')
        else:
            import torch
            torch.backends.cuda.enable_cudnn_sdp(False)
            for key in args.models:
                print(f'Loading {key}, batch={batches[key]}...', flush=True)
                encoders[key] = SemanticEncoder(key, max_num_patches=args.max_num_patches, qwen_max_pixels=args.qwen_max_pixels)
                streams[key] = torch.cuda.Stream()
            torch.cuda.synchronize()
        print(f'All models on GPU. RAM prefetch: two chunks of up to {args.buffer_mib} MiB each (estimated).', flush=True)
        selected = selected_rows(args.gallery, args.drive, args.limit, args.source, args.split)
        for _ in range(done):
            next(selected)
        run_started = time.perf_counter()
        newly_committed = 0
        gallery_stat = args.gallery.stat()
        atomic_json(args.output / 'summary.json', dict(complete=False, processed=done, valid=valid, failed=failed))
        try:
            with ThreadPoolExecutor(max_workers=len(encoders)) as model_pool, ThreadPoolExecutor(max_workers=1) as decode_pool:
                for rows in group_rows(selected, args.shard_size):
                    began = time.perf_counter()
                    indices, vectors, errors, timing = process_shard(rows, encoders, batches, streams, model_pool,
                                                                    decode_pool, args, done, total, run_started, workers, worker_peaks)
                    current_stat = args.gallery.stat()
                    if (current_stat.st_size, current_stat.st_mtime_ns) != (gallery_stat.st_size, gallery_stat.st_mtime_ns):
                        raise RuntimeError('Gallery changed during indexing; shard not committed')
                    commit_shard(args.output, done, rows, indices, vectors, errors, args.dtype,
                                 dict(batches={key: batches[key] for key in encoders}, execution=args.execution,
                                      chunk_images=args.chunk_images, buffer_mib=args.buffer_mib, timing=timing))
                    done += len(rows)
                    valid += len(indices)
                    failed += len(errors)
                    peak_alloc = sum(p[0] for p in worker_peaks.values()) if workers is not None else torch.cuda.max_memory_allocated() / 2**30
                    peak_reserved = sum(p[1] for p in worker_peaks.values()) if workers is not None else torch.cuda.max_memory_reserved() / 2**30
                    status = dict(complete=done == total, processed=done, valid=valid, failed=failed,
                                  run_seconds=time.perf_counter() - run_started, last_shard_seconds=time.perf_counter() - began,
                                  last_shard_timing=timing, batches={key: batches[key] for key in encoders}, execution=args.execution,
                                  peak_allocated_gib=peak_alloc, peak_reserved_gib=peak_reserved,
                                  vram_peak_measurement='sum_of_worker_peaks' if workers is not None else 'one_process_peak')
                    atomic_json(args.output / 'summary.json', status)
                    print(f'Committed {done:,}/{total:,} | valid={valid:,} | failed={failed:,} | '
                          f'VRAM peak={status["peak_reserved_gib"]:.2f} GiB reserved | shard {status["last_shard_seconds"]:.1f}s', flush=True)
                    del vectors, indices, errors
                    newly_committed += 1
                    if args.stop_after_shards is not None and newly_committed >= args.stop_after_shards and done < total:
                        print('Controlled pause. Resume with the same command, without --stop-after-shards.', flush=True)
                        return 0
            if done != total:
                raise RuntimeError(f'Gallery selection ended early: {done}/{total}')
        except KeyboardInterrupt:
            print('\nStopped. Completed shards are preserved; run the same command to continue.', flush=True)
            return 130
        print(f'Complete: {valid:,} images, {failed:,} decode failures. Output: {args.output}', flush=True)
        return 0


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    raise SystemExit(main())

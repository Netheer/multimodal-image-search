import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from benchmarks.pilot_semantic import load_image
from models.semantic_encoder import SemanticEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-sizes', default='1,4,8,16')
    parser.add_argument('--backends', default='auto,no-cudnn')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--max-pixels', type=int, default=524288)
    parser.add_argument('--patch-proj', choices=['original', 'linear'], default='original')
    parser.add_argument('--gallery', type=Path, default=Path('prepared/catalog/pilot_quality/gallery.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('prepared/semantic_pilot/qwen_profile'))
    args = parser.parse_args()
    batches = [int(x) for x in args.batch_sizes.split(',')]
    backends = args.backends.split(',')
    if min(batches) < 1 or args.repeats < 1 or args.max_pixels < 4096:
        parser.error('Invalid batch size, repeat count, or max-pixels')
    if set(backends) - {'auto', 'no-cudnn', 'math', 'flash', 'efficient', 'cudnn'}:
        parser.error('Unknown backend')

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    print(f'GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}', flush=True)
    print('Loading Qwen...', flush=True)
    encoder = SemanticEncoder('qwen', qwen_max_pixels=args.max_pixels, qwen_patch_proj=args.patch_proj)
    embedder = encoder.model
    model = embedder.model
    print(f'Model parameter devices: {set(str(p.device) for p in model.parameters())}; '
          f'dtypes: {set(str(p.dtype) for p in model.parameters())}', flush=True)
    paths = []
    with args.gallery.open(encoding='utf-8') as file:
        for line in file:
            path = Path(json.loads(line)['path'])
            if path.drive.upper() == 'A:':
                paths.append(path)
            if len(paths) >= max(batches):
                break
    if len(paths) < max(batches):
        raise RuntimeError('Not enough SSD images')

    backend_map = {
        'no-cudnn': [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
        'math': SDPBackend.MATH, 'flash': SDPBackend.FLASH_ATTENTION,
        'efficient': SDPBackend.EFFICIENT_ATTENTION, 'cudnn': SDPBackend.CUDNN_ATTENTION,
    }
    report = []
    timings = {}

    def pre(name):
        def hook(*_):
            torch.cuda.synchronize()
            timings[name + '_start'] = time.perf_counter()
        return hook

    def post(name):
        def hook(*_):
            torch.cuda.synchronize()
            timings[name] = time.perf_counter() - timings[name + '_start']
        return hook

    for name, module in [('vision', model.visual), ('language', model.language_model), ('patch', model.visual.patch_embed),
                         ('block0', model.visual.blocks[0])]:
        module.register_forward_pre_hook(pre(name))
        module.register_forward_hook(post(name))

    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f'profile_{time.time_ns()}.json'
    for batch in batches:
        start = time.perf_counter()
        images = [load_image(p) for p in paths[:batch]]
        decode = time.perf_counter() - start
        start = time.perf_counter()
        conversations = [embedder.format_model_input(image=image) for image in images]
        cpu_inputs = embedder._preprocess_inputs(conversations)
        preprocess = time.perf_counter() - start
        start = time.perf_counter()
        inputs = {k: v.to(model.device) for k, v in cpu_inputs.items()}
        torch.cuda.synchronize()
        transfer = time.perf_counter() - start
        print(f'Batch {batch}: decode={decode:.3f}s | preprocessing={preprocess:.3f}s | H2D={transfer:.3f}s | '
              f'text sequence={inputs["input_ids"].shape[1]} | vision patches={inputs["pixel_values"].shape[0]}', flush=True)
        reference = None
        for backend in backends:
            for repeat in range(args.repeats):
                timings.clear()
                torch.cuda.reset_peak_memory_stats()
                try:
                    with torch.inference_mode(), (nullcontext() if backend == 'auto' else sdpa_kernel(backend_map[backend])):
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        outputs = embedder.forward(inputs)
                        pooled = embedder._pooling_last(outputs['last_hidden_state'], outputs['attention_mask'])
                        embeddings = encoder._normalize(pooled, batch)
                        torch.cuda.synchronize()
                        forward = time.perf_counter() - start
                    if reference is None:
                        reference = embeddings
                    similarity = float(np.min(np.sum(reference * embeddings, axis=-1)))
                    total = decode + preprocess + transfer + forward
                    record = dict(batch=batch, backend=backend, repeat=repeat + 1, decode_s=decode,
                                  preprocess_s=preprocess, transfer_s=transfer, forward_s=forward,
                                  vision_s=timings.get('vision'), language_s=timings.get('language'),
                                  patch_s=timings.get('patch'), block0_s=timings.get('block0'), patch_proj=args.patch_proj,
                                  estimated_img_per_s=batch/total, forward_img_per_s=batch/forward,
                                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, min_cosine=similarity)
                    print(f'{backend} repeat {repeat+1}: forward={forward:.3f}s | vision={timings.get("vision", 0):.3f}s | '
                          f'patch={timings.get("patch", 0):.3f}s | block0={timings.get("block0", 0):.3f}s | '
                          f'language={timings.get("language", 0):.3f}s | {batch/total:.2f} img/s | '
                          f'VRAM={record["peak_allocated_gib"]:.2f} GiB | cosine={similarity:.6f}', flush=True)
                    del outputs, pooled, embeddings
                except (RuntimeError, NotImplementedError) as error:
                    record = dict(batch=batch, backend=backend, repeat=repeat+1, error=str(error))
                    print(f'{backend}: {error}', flush=True)
                    torch.cuda.empty_cache()
                    report.append(record)
                    out.write_text(json.dumps({'max_pixels': args.max_pixels, 'results': report}, indent=2), encoding='utf-8')
                    break
                report.append(record)
                out.write_text(json.dumps({'max_pixels': args.max_pixels, 'results': report}, indent=2), encoding='utf-8')
        del inputs, cpu_inputs, images, conversations
    print(f'Report: {out}', flush=True)


if __name__ == '__main__':
    main()

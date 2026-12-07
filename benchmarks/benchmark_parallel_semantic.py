import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qwen-batch', type=int, default=8)
    parser.add_argument('--limit', type=int, default=825)
    args = parser.parse_args()
    if args.qwen_batch < 1 or args.limit < 1:
        parser.error('Batch and limit must be positive')
    root = Path(__file__).resolve().parents[1]
    output = root / 'prepared' / 'semantic_parallel_pilot' / f'run_{time.time_ns()}'
    output.mkdir(parents=True)
    batches = {'siglip2': 32, 'mobileclip2': 64, 'qwen': args.qwen_batch}
    processes = {}
    handles = []
    try:
        for model, batch in batches.items():
            log = (output / f'{model}.log').open('w', encoding='utf-8')
            handles.append(log)
            cmd = [sys.executable, '-u', '-m', 'benchmarks.pilot_semantic', '--model', model,
                   '--batch-size', str(batch), '--limit', str(args.limit), '--output', str(output),
                   '--barrier-dir', str(output)]
            processes[model] = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        print(f'Waiting for all three CUDA warmups; logs: {output}', flush=True)
        deadline = time.monotonic() + 300
        while not all((output / f'{model}.ready').exists() for model in batches):
            if any(p.poll() is not None for p in processes.values()):
                raise RuntimeError('A pilot stopped before start; inspect logs')
            if time.monotonic() > deadline:
                raise TimeoutError('Warmup timed out')
            time.sleep(0.2)
        start = time.monotonic()
        (output / 'start').touch()
        print('All models ready; concurrent encoding started.', flush=True)
        while any(p.poll() is None for p in processes.values()):
            if any(p.poll() not in (0, None) for p in processes.values()):
                raise RuntimeError('A pilot failed; inspect logs')
            status = []
            for model in batches:
                lines = (output / f'{model}.log').read_text(encoding='utf-8', errors='replace').splitlines()
                progress = next((line for line in reversed(lines) if 'img/s | ETA' in line), 'starting')
                status.append(f'{model}: {progress}')
            print(' | '.join(status), flush=True)
            time.sleep(5)
        if any(p.returncode != 0 for p in processes.values()):
            raise RuntimeError('A pilot failed; inspect logs')
        reports = {model: json.loads(next((output / model).rglob('report.json')).read_text(encoding='utf-8'))
                   for model in batches}
        ids = reports['qwen']['image_ids']
        if not all(report['image_ids'] == ids for report in reports.values()):
            raise RuntimeError('Pilot sets differ')
        result = {model: {key: report[key] for key in ('batch_size', 'elapsed_seconds', 'images_per_second', 'peak_vram_gib', 'peak_reserved_gib')}
                  for model, report in reports.items()}
        result['count'] = len(ids)
        result['encoding_makespan_seconds'] = max(r['elapsed_seconds'] for r in reports.values())
        result['wall_seconds_including_queries_and_exit'] = time.monotonic() - start
        (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
    finally:
        for p in processes.values():
            if p.poll() is None:
                p.terminate()
        for p in processes.values():
            p.wait()
        for handle in handles:
            handle.close()


if __name__ == '__main__':
    main()

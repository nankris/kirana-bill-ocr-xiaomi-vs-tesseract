"""Rerun the recorded sample using locally supplied dataset images and CUDA GPUs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True, help='Dataset root containing synthetic/ and regional/ images')
    parser.add_argument('--output-dir', type=Path, required=True, help='New or empty output directory')
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA GPU required for the Xiaomi run')
    if not shutil.which('tesseract'):
        parser.error('Install Tesseract with eng and hin language data')
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    sample = json.loads((ROOT / 'results/sample_meta.json').read_text())
    manifest = []
    for item in sample:
        path = (args.dataset_dir / item['config'] / item['file_name']).resolve()
        if not path.is_file():
            parser.error(f'dataset image missing: {path}')
        manifest.append({'id': item['id'], 'path': str(path)})
    (output / 'sample_meta.json').write_text(json.dumps(sample, ensure_ascii=False))
    started = time.time()
    with (output / 'raw_tesseract.jsonl').open('w') as f:
        for item in manifest:
            start = time.time()
            result = subprocess.run(['tesseract', item['path'], 'stdout', '-l', 'eng+hin', '--psm', '3'], capture_output=True, text=True, timeout=300)
            record = {'model': 'tesseract', 'id': item['id'], 'task': 'doc', 'text': result.stdout, 'sec_total': time.time() - start, 'error': result.stderr[-300:] if result.returncode else None}
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    n = torch.cuda.device_count()
    processes = []
    for gpu in range(n):
        shard = output / f'manifest_{gpu}.json'
        shard.write_text(json.dumps(manifest[gpu::n]))
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        processes.append(subprocess.Popen([sys.executable, str(ROOT / 'worker.py'), 'xiaomi', str(shard), str(output / f'raw_xiaomi_g{gpu}.jsonl'), 'doc,kie'], env=env))
    failures = [p.wait() for p in processes]
    if any(failures):
        raise SystemExit(f'Worker failures: {failures}')
    (output / 'run_info.json').write_text(json.dumps({'pilot': False, 'n': len(sample), 'models': ['xiaomi'], 'gpus': n, 'shards': n, 'wall_min': (time.time() - started) / 60}))
    print(f'Outputs saved to {output}; run score.py on this directory.')


if __name__ == '__main__':
    main()

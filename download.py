"""Download pinned sources. Keep datasets and CLIP outside Git."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
CLIP_REV = '6b7c523703ae26e39be4b03774966f8571c7f523'
DATA_REV = 'a3b0091dc58efd09d3661335fe0d764ceb839690'
CLIP = f'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{CLIP_REV}'
DATA = f'https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data/resolve/{DATA_REV}'
WEIGHTS = ['tokenizer.json', 'preprocessor_config.json',
           'onnx/text_model.onnx', 'onnx/vision_model.onnx']
SHARDS = [f'data/train-{i:05d}-of-00007.parquet' for i in range(7)]
DEV = 'data/dev_unseen-00000-of-00001.parquet'


def fetch(item):
    base, name = item
    path = CACHE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    temp = path.with_suffix(path.suffix + '.part')
    for attempt in range(4):
        try:
            with requests.get(f'{base}/{name}', stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with temp.open('wb') as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
                if 'Content-Length' in response.headers and 'Content-Encoding' not in response.headers:
                    if temp.stat().st_size != int(response.headers['Content-Length']):
                        raise IOError('Download incomplete')
            temp.replace(path)
            print(name, path.stat().st_size, flush=True)
            return
        except (requests.RequestException, OSError) as exc:
            print(name, type(exc).__name__, getattr(getattr(exc, 'response', None), 'status_code', ''), flush=True)
            if attempt == 3:
                raise RuntimeError(f'Cannot download {name}') from None
            time.sleep(2 ** attempt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', action='store_true', help='Download Hateful Memes after reviewing its license')
    args = parser.parse_args()
    files = [(CLIP, name) for name in WEIGHTS]
    if args.data:
        files += [(DATA, name) for name in ['train.jsonl', 'dev_seen.jsonl', 'dev_unseen.jsonl', DEV, *SHARDS]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))

"""Frozen CLIP ViT-B/32 towers. Each cache is tied to a pinned Parquet shard."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from download import CACHE, SHARDS, DEV


def normalize(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


class Clip:
    def __init__(self):
        cfg = json.loads((CACHE / 'preprocessor_config.json').read_text())
        self.mean = np.array(cfg['image_mean'], dtype=np.float32)
        self.std = np.array(cfg['image_std'], dtype=np.float32)
        self.tokenizer = Tokenizer.from_file(str(CACHE / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=77)
        self.tokenizer.enable_padding(pad_id=49407, pad_token='<|endoftext|>')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get('CLIP_THREADS', 6))
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        def session(name):
            path = CACHE / 'onnx' / f'{name}_model.onnx'
            return ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        self.text = session('text')
        self.vision = session('vision')

    def encode_text(self, texts):
        batch = self.tokenizer.encode_batch(list(texts))
        ids = np.asarray([item.ids for item in batch], dtype=np.int64)
        return normalize(self.text.run(None, {'input_ids': ids})[0])

    def preprocess(self, data):
        with Image.open(BytesIO(data)) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
        w, h = image.size
        short = min(w, h)
        resized = image.resize((w*224//short, h*224//short), Image.Resampling.BICUBIC)
        x, y = (resized.width-224)//2, (resized.height-224)//2
        crop = np.asarray(resized.crop((x, y, x+224, y+224)), dtype=np.float32)
        return ((crop / 255.0 - self.mean) / self.std).transpose(2, 0, 1)

    def encode_images(self, arrays):
        pixels = np.ascontiguousarray(np.stack(arrays))
        return normalize(self.vision.run(None, {'pixel_values': pixels})[0])


def extract(clip, name):
    target = (CACHE / name).with_suffix('.npz')
    if target.exists():
        return
    start = perf_counter()
    ids, digests, text_features, image_features = [], [], [], []
    source = pq.ParquetFile(CACHE / name)
    with ThreadPoolExecutor(4) as pool:
        for batch in source.iter_batches(batch_size=24):
            rows = batch.to_pylist()
            images = [row['image']['bytes'] for row in rows]
            pending = list(pool.submit(clip.preprocess, data) for data in images)
            ids.extend(row['id'] for row in rows)
            digests.extend(sha256(data).hexdigest() for data in images)
            text_features.append(clip.encode_text([row['text'] for row in rows]))
            image_features.append(clip.encode_images([p.result() for p in pending]))
            if len(ids) == 24 or len(ids) % 240 == 0:
                print(name, len(ids), round(perf_counter()-start, 1), flush=True)
    temp = target.with_suffix('.tmp.npz')
    np.savez(temp, ids=ids, sha=digests, text=np.vstack(text_features), image=np.vstack(image_features))
    temp.replace(target)
    print('OK', name, len(ids), round(perf_counter()-start, 1), flush=True)


if __name__ == '__main__':
    model = Clip()
    for shard in [DEV, *SHARDS]:
        extract(model, shard)

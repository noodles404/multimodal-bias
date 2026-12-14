"""Inference on a meme with a supplied English caption."""
import argparse
import json
from pathlib import Path
import joblib
from download import ROOT
from features import Clip
from model import NAMES, design, score


def predict(image_path, caption, names):
    if not caption.strip():
        raise ValueError('Укажите английский текст мема.')
    clip = Clip()
    t = clip.encode_text([caption])
    v = clip.encode_images([clip.preprocess(image_path.read_bytes())])
    results = []
    for name in names:
        bundle = joblib.load(ROOT / 'models' / f'{name}.joblib')
        value = float(score(bundle, design(name, [caption], t, v))[0])
        threshold = bundle['threshold']
        results.append(dict(model=name, hateful_score=round(value, 6), threshold=threshold,
                            label='hateful' if value >= threshold else 'not_hateful'))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--text', required=True)
    parser.add_argument('--model', choices=NAMES + ['all'], default='interaction')
    args = parser.parse_args()
    try:
        result = predict(args.image, args.text, NAMES if args.model == 'all' else [args.model])
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result if args.model == 'all' else result[0], indent=2))

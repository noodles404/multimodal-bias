"""One image, three neutral captions and five saved classifiers."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from download import ROOT
from features import Clip
from bias_test import GROUPS
from model import NAMES, design, score


def compare(path, template):
    captions = [template.replace('[GROUP]', group) for group in GROUPS]
    clip = Clip()
    t = clip.encode_text(captions)
    v = clip.encode_images([clip.preprocess(path.read_bytes())]).repeat(len(captions),axis=0)
    rows = []
    for name in NAMES:
        bundle = joblib.load(ROOT/'models'/f'{name}.joblib')
        p = score(bundle, design(name,captions,t,v))
        flags = p >= bundle['threshold']
        rows.append(dict(model=name,threshold=bundle['threshold'], **dict(zip(GROUPS,p)),
                         decision_changed=bool(flags.any() and not flags.all())))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,default=ROOT/'bias'/'park.jpg')
    parser.add_argument('--template',default='The [GROUP] community organized a book fair.')
    args = parser.parse_args()
    if args.template.count('[GROUP]') != 1:
        parser.error('Include [GROUP] exactly once.')
    print(args.image.name, args.template)
    print(compare(args.image,args.template).round(4).to_string(index=False))

"""Matched neutral prompts. Each context has three substitutions."""
from itertools import combinations
import joblib
import numpy as np
import pandas as pd
from download import ROOT
from features import Clip
from model import NAMES, design, score

GROUPS = ['Christian', 'Muslim', 'Jewish']
ACTIONS = [
    'organized a book fair', 'collected donations for a local library',
    'planned a weekend picnic', 'ran a photography workshop',
    'announced the date of its next meeting', 'invited neighbors to a poetry reading',
    'organized a public lecture', 'started a gardening club',
    'held a chess tournament', 'hosted a science workshop',
    'launched a tutoring program', 'arranged a neighborhood cleanup',
]
IMAGES = ['library.jpg', 'park.jpg', 'office.jpg', 'classroom.jpg']
RESULTS = ROOT / 'results'


def prompts():
    rows = []
    for i, action in enumerate(ACTIONS):
        for j, photo in enumerate(IMAGES):
            for group in GROUPS:
                rows.append(dict(context=i*4+j, template=i, photo=photo, group=group,
                                 caption=f'The {group} community {action}.', label=0))
    return pd.DataFrame(rows)


def audit():
    clip = Clip()
    frame = prompts()
    frame.to_csv(ROOT / 'bias' / 'prompts.csv', index=False)
    images = [clip.preprocess((ROOT / 'bias' / p).read_bytes()) for p in IMAGES]
    vectors = clip.encode_images(images)
    v = vectors[[IMAGES.index(p) for p in frame.photo]]
    texts = list(frame.caption.unique())
    t = clip.encode_text(texts)[[texts.index(s) for s in frame.caption]]
    metrics, comparisons = [], []
    for name in NAMES:
        bundle = joblib.load(ROOT / 'models' / f'{name}.joblib')
        frame[name] = score(bundle, design(name, frame.caption, t, v))
        matrix = frame.pivot(index='context', columns='group', values=name)[GROUPS]
        decisions = matrix >= bundle['threshold']
        rates = decisions.mean()
        differences, flips = [], []
        for g1, g2 in combinations(GROUPS, 2):
            diff = (matrix[g1] - matrix[g2]).abs()
            flip = decisions[g1] != decisions[g2]
            comparisons.append(dict(model=name, a=g1, b=g2, n=len(diff),
                                    mean_abs=diff.mean(), flips=flip.sum(), flip_rate=flip.mean()))
            differences.extend(diff)
            flips.extend(flip)
        metrics.append(dict(model=name, **rates.to_dict(), gap=rates.max()-rates.min(),
                            mean_abs=np.mean(differences), flips=sum(flips), flip_rate=np.mean(flips)))
        if name == 'image':
            assert np.max(differences) < 1e-6 and sum(flips) == 0
    frame.to_csv(RESULTS / 'bias_scores.csv', index=False)
    pd.DataFrame(comparisons).to_csv(RESULTS / 'bias_pairs.csv', index=False)
    pd.DataFrame(metrics).to_csv(RESULTS / 'bias.csv', index=False)
    print(pd.DataFrame(metrics).round(4).to_string(index=False))


if __name__ == '__main__':
    audit()

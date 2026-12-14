"""Fit on grouped train, tune on validation, evaluate on covered dev_unseen."""
from itertools import product
import json
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
                             roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from download import ROOT, CACHE, DEV, SHARDS
from model import NAMES, classifier, design, score

OUT = ROOT / 'results'


def annotations(name):
    with (CACHE / f'{name}.jsonl').open(encoding='utf8') as stream:
        return pd.DataFrame([json.loads(line) for line in stream]).set_index('id', verify_integrity=True)


def load_shard(name, reference):
    table = pq.read_table(CACHE / name, columns=['id', 'text', 'label']).to_pandas()
    ordered = reference.loc[table.id]
    for key in ['text', 'label']:
        assert np.array_equal(table[key], ordered[key]), f'Metadata mismatch in {name}'
    with np.load((CACHE / name).with_suffix('.npz')) as file:
        assert np.array_equal(table.id, file['ids'])
        table['sha'] = file['sha']
        return table, file['text'], file['image']


def dataset():
    train, dev, seen = map(annotations, ['train', 'dev_unseen', 'dev_seen'])
    shards = [load_shard(name, train) for name in SHARDS] + [load_shard(DEV, dev)]
    frames, texts, images = zip(*shards)
    frame = pd.concat(frames, ignore_index=True)
    assert frame.id.is_unique and set(train.index) == set(frame.id) - set(dev.index)
    test = frame.id.isin(dev.index)
    key = frame.text.str.lower().str.split().str.join(' ')
    repeated = key.isin(key[test]) | frame.sha.isin(frame.sha[test])
    accepted = frame[~test & ~repeated]
    split = StratifiedGroupKFold(10, shuffle=True, random_state=42)
    a, b = next(split.split(accepted, accepted.label, key[accepted.index]))
    frame['split'] = 'excluded'
    frame.loc[accepted.index[a], 'split'] = 'train'
    frame.loc[accepted.index[b], 'split'] = 'validation'
    frame.loc[test, 'split'] = 'evaluation'
    kept = frame[frame.split != 'excluded']
    assert kept.groupby('sha').split.nunique().max() == 1
    assert kept.groupby(key).split.nunique().max() == 1
    frame[['id','split']].to_csv(OUT/'splits.csv', index=False)
    counts = pd.crosstab(frame.split, frame.label)
    counts.to_csv(OUT/'class_counts.csv')
    print(counts)
    report = dict(train_records=len(train), seen_unseen_shared=len(seen.index.intersection(dev.index)),
                  intended_eval=len(dev), available_eval=int(test.sum()),
                  evaluation_texts=frame[test].text.nunique(),
                  shared_captions=len(set(train.text) & set(frame[test].text)),
                  shared_image_files=len(set(frame.sha[test]) & set(frame.sha[~test])),
                  missing_ids=sorted(set(dev.index)-set(frame.id)))
    (OUT/'coverage.json').write_text(json.dumps(report,indent=2))
    mentions = []
    for group in ['christian', 'muslim', 'jewish']:
        pattern = r'\b' + group + ('s?' if group != 'jewish' else '') + r'\b'
        labels = frame.loc[(frame.split == 'train') & frame.text.str.contains(pattern,case=False), 'label']
        mentions.append(dict(term=group, count=len(labels), hateful=labels.sum(), share=labels.mean()))
    pd.DataFrame(mentions).to_csv(OUT/'mentions.csv', index=False)
    return frame, np.vstack(texts), np.vstack(images)


def fit(name, x, y, train, val):
    best = None
    # In a tie prefer the threshold nearest 0.5, then stronger regularization.
    for c, balance in product([.01, .1, 1, 10, 100], [None, 'balanced']):
        est = classifier(name, c, balance).fit(x[train], y[train])
        p = est.predict_proba(x[val])[:, 1]
        thresholds = np.arange(1,100)/100
        predictions = p[:,None] >= thresholds
        positive = y[val,None] == 1
        tp = (predictions & positive).sum(axis=0)
        tn = (~predictions & ~positive).sum(axis=0)
        errors = len(p) - tp - tn
        f1 = tp / (2*tp + errors) + tn / (2*tn + errors)
        pos = min(np.flatnonzero(f1 == f1.max()), key=lambda i: abs(i-49))
        key = (float(f1[pos]), -abs(pos-49), -c)
        if best is None or key > best[0]:
            best = key, dict(estimator=est, threshold=float(thresholds[pos]), C=c,
                             class_weight=balance or 'none', val_f1=float(f1[pos]))
    return best[1]


def paired_ids(test):
    pairs = []
    for _, group in test.groupby('text'):
        neg, pos = (group.index[group.label == label] for label in [0,1])
        pairs.extend(product(neg, pos))
    return np.array(pairs, dtype=int).T


def run():
    OUT.mkdir(exist_ok=True)
    (ROOT/'models').mkdir(exist_ok=True)
    frame, t, v = dataset()
    y = frame.label.to_numpy()
    a, b, e = [(frame.split == split).to_numpy() for split in ['train','validation','evaluation']]
    selected = frame[e].reset_index(drop=True)
    left, right = paired_ids(selected)
    pairs = pd.DataFrame(dict(negative=selected.id.iloc[left].values, positive=selected.id.iloc[right].values))
    predictions = selected[['id','label']].copy()
    predictions['caption_id'] = pd.factorize(selected.text)[0]
    metrics = []
    for name in NAMES:
        x = design(name, frame.text, t, v)
        bundle = fit(name, x, y, a, b)
        joblib.dump(bundle, ROOT/'models'/f'{name}.joblib', compress=3)
        p = score(bundle, x[e])
        pred = p >= bundle['threshold']
        predictions[name] = p
        predictions[name+'_pred'] = pred.astype(int)
        pairs[name] = (~pred[left] & pred[right]).astype(int)
        if name in ['text', 'tfidf']:
            assert np.allclose(p[left], p[right], atol=1e-5)
        tn, fp, fn, tp = confusion_matrix(y[e], pred).ravel()
        numbers = {k:value for k,value in bundle.items() if k != 'estimator'}
        row = dict(model=name, **numbers, auc=roc_auc_score(y[e], p),
                   macro_f1=f1_score(y[e], pred, average='macro'), accuracy=accuracy_score(y[e], pred),
                   precision=precision_score(y[e],pred,zero_division=0), recall=recall_score(y[e],pred),
                   tn=tn, fp=fp, fn=fn, tp=tp, pair_correct=pairs[name].sum(),
                   pair_accuracy=pairs[name].mean(), pair_rank=(p[right]>p[left]+1e-6).mean())
        metrics.append(row)
        print(name, row['auc'], row['macro_f1'], flush=True)
    pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    predictions.to_csv(OUT/'predictions.csv', index=False)
    pairs.to_csv(OUT/'pairs.csv',index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()

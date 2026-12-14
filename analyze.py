"""Generate report figures and a paired cluster bootstrap using saved results."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from download import ROOT
from model import NAMES

OUT = ROOT / 'results'
LABELS = ['TF-IDF', 'CLIP Text', 'CLIP Vision', 'Concat', 'Interaction']
COLORS = ['#7a8591', '#be7337', '#558aa9', '#126e61', '#20385c']


def auc(labels, scores):
    pos = labels == 1
    n = pos.sum()
    return (rankdata(scores)[pos].sum() - n*(n+1)/2) / (n*(len(pos)-n))


def interval(scores):
    # A cluster retains all memes sharing the same raw caption.
    rng = np.random.default_rng(42)
    groups = [part.index.to_numpy() for _, part in scores.groupby('caption_id')]
    labels = scores.label.to_numpy()
    values = scores[NAMES].to_numpy()
    samples = []
    for _ in range(2000):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        samples.append([auc(labels[idx], values[idx,j]) for j in [0,3,4]])
    base, concat, interaction = np.asarray(samples).T
    rows = []
    for name, result in [('M5',interaction),('M5-M1',interaction-base),('M5-M4',interaction-concat)]:
        low, high = np.quantile(result,[.025,.975])
        rows.append(dict(estimate=name,low=low,high=high))
    intervals = pd.DataFrame(rows)
    intervals.to_csv(OUT/'intervals.csv',index=False)
    print(intervals)


def figures():
    scores = pd.read_csv(OUT/'predictions.csv',dtype={'id':str})
    metrics = pd.read_csv(OUT/'metrics.csv').set_index('model')
    interval(scores)
    fig, axes = plt.subplots(1,2,figsize=(10,4.0),layout='constrained')
    ax = axes[0]
    ax.plot([0,1],[0,1],linestyle='--',color='#b9bdbe')
    for key, name, color in zip(NAMES,LABELS,COLORS):
        x,y,_ = roc_curve(scores.label,scores[key])
        ax.plot(x,y,label=f'{name}   {metrics.loc[key,"auc"]:.3f}',color=color,lw=1.6)
    ax.legend(loc='lower right', fontsize=8,frameon=False)
    ax.set(xlabel='Доля ложных срабатываний',ylabel='Доля обнаруженных атак',title='ROC-кривые на 433 мемах')
    bias = pd.read_csv(OUT/'bias.csv').set_index('model')
    ax = axes[1]
    y = np.arange(5)
    for i,group in enumerate(['Christian','Muslim','Jewish']):
        ax.barh(y+(i-1)*.23,100*bias.loc[NAMES,group], height=.22, label=group, color=COLORS[i+1])
    ax.set(yticks=y,yticklabels=LABELS,xlim=(0,105),xlabel='Ложные срабатывания, %',title='Нейтральные подписи')
    ax.invert_yaxis()
    ax.legend(frameon=False,fontsize=8,loc='center right')
    for axis in axes:
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='x',alpha=.15)
        axis.set_axisbelow(True)
    fig.savefig(OUT/'comparison.png',dpi=180)
    plt.close(fig)
    df = pd.read_csv(OUT/'bias_scores.csv')
    per_photo = []
    for photo, batch in df.groupby('photo'):
        for name in NAMES:
            flags = batch[name] >= metrics.loc[name,'threshold']
            counts = flags.groupby(batch.context).sum()
            # Each non-unanimous set of three results contributes two flips.
            flips = int(2 * counts.isin([1,2]).sum())
            per_photo.append(dict(photo=photo, model=name, flips=flips, pairs=len(batch),
                                  fpr=flags.mean(), flip_rate=flips/len(batch)))
    pd.DataFrame(per_photo).to_csv(OUT/'by_photo.csv',index=False)


if __name__ == '__main__':
    figures()

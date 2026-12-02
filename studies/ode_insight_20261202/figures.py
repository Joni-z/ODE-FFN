"""Render the three descriptive figures from the collected tables."""
import csv
import sys
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOC=Path(__file__).resolve().parents[2]/'docs/report4/ode-insight'
COLORS={'K1':'#234a78','R1':'#8395b2','W1':'#0e7c63','W2':'#b75916',
        'W3':'#6f3c8a','T':'#bc80a5','T2':'#dd9471'}
LABEL={'T':'W3 twin','T2':'W2 twin'}


def read(name):
    with (DOC/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def paint(ax,label,x,y):
    ax.plot(x,y,color=COLORS[label],label=LABEL.get(label,label),marker='o',ms=3,
            ls='--' if label in ('R1','T','T2') else '-',lw=1.5)


def save(fig,name):
    dest=DOC/'figures'
    dest.mkdir(exist_ok=True)
    fig.savefig(dest/(name+'.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False})
    rows=read('operators')
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
    for label in COLORS:
        cells=[r for r in rows if r['model']==label]
        epochs=sorted({int(r['epoch']) for r in cells})
        for ax,col,title in zip(axes,('spectral_norm','largest_real_part'),('Spectral norm','Largest eigenvalue real part')):
            paint(ax,label,epochs,[mean(float(r[col]) for r in cells if int(r['epoch'])==e) for e in epochs])
            ax.set(xlabel='Training epoch',ylabel='Mean across stored operators',title=title)
    axes[1].legend(fontsize=8,ncols=2,frameon=False)
    save(fig,'operators')
    if '--operators-only' in sys.argv:
        return
    rows=read('flow')
    fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout='constrained',sharey=True)
    for ax,epoch in zip(axes,(100,120,160)):
        for label in COLORS:
            cells=[r for r in rows if r['model']==label and r['epoch']==str(epoch) and r['t'] not in ('pooled','')]
            if cells:
                ts=sorted({float(r['t']) for r in cells})
                paint(ax,label,ts,[median(float(r['r_median']) for r in cells if float(r['t'])==t) for t in ts])
        ax.set(title=f'Epoch {epoch}',xlabel='Flow-matching time')
        ax.set_xticks([.1,.3,.5,.7,.9])
    axes[0].set_ylabel('Median of 24 flow medians, r')
    axes[0].legend(fontsize=7,ncols=2,frameon=False)
    save(fig,'flow')
    rows=read('consistency')
    fig,ax=plt.subplots(figsize=(5.6,3.3),layout='constrained')
    for model in ('K1','W3'):
        cells=[r for r in rows if r['model']==model and r['output']=='velocity' and r['t']=='pooled']
        line=sorted((int(r['steps']),float(r['relative_l2'])*100) for r in cells if r['method']=='euler')
        paint(ax,model,*zip(*line))
        rk,=[r for r in cells if r['method']=='rk4']
        ax.scatter([8],[float(rk['relative_l2'])*100],s=70,marker='x',color=COLORS[model])
    ax.scatter([],[],marker='x',color='black',label='RK4 (8 steps)')
    ax.set(xticks=[1,2,4,8],xlabel='Hidden solver steps',ylabel='Relative velocity change (%)')
    ax.legend(frameon=False)
    save(fig,'consistency')


if __name__=='__main__':
    main()

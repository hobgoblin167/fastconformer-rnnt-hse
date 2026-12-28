"""Rebuild the three-run comparison from the two original HPC archives.

Usage: python update_exp03.py meeting_results.tar.gz exp03_results.tar.gz .
Requires matplotlib and numpy; uses the existing TFRecord parser.
"""
import argparse
import csv
import hashlib
import json
import re
import statistics
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from plot_from_archive import scalar_events, summary_for

RUNS = [('smoke', 'EXP-01 · 10 steps'), ('1000', 'EXP-02 · 1000 steps'), ('2000-b4', 'EXP-03 · 2000 steps')]
COLORS = ['#4878A8', '#D77A35', '#20866B']
METRICS = [
    ('train_loss', 'RNN-T training loss', 'Loss', '01_training_loss.png'),
    ('learning_rate', 'Learning-rate schedule', 'Learning rate', '02_learning_rate.png'),
    ('training_batch_wer', 'Training batch word error rate', 'WER (%)', '03_training_batch_wer.png'),
    ('val_wer', 'Validation word error rate', 'WER (%)', '04_validation_wer.png'),
    ('train_step_timing in s', 'Training step duration', 'Seconds', '05_step_duration.png'),
]

def chart(ax, records, tag, title, ylabel, color):
    rec = records.get(tag, [])
    if rec:
        x = np.array([s for s, _, _ in rec]); y = np.array([v for _, _, v in rec])
        if 'wer' in tag:
            y *= 100
        ax.plot(x, y, color=color, linewidth=1.5, marker='o' if len(x) <= 50 else None, markersize=3)
        if tag == 'train_loss' and len(x) >= 100:
            w = 50
            ax.plot(x[w-1:], np.convolve(y, np.ones(w)/w, mode='valid'), color='#222222', linewidth=2, label='50 logged points mean')
            ax.legend(fontsize=8)
        if tag == 'val_wer':
            ax.set_ylim(0, max(110, float(max(y))*1.05))
        if tag in ('training_batch_wer', 'train_step_timing in s'):
            ax.set_yscale('symlog', linthresh=1 if 'wer' in tag else .1)
        ax.set_title(f'{title}\n{len(rec)} logged points', fontsize=10)
    else:
        ax.set_title(title); ax.text(.5,.5,'Not logged',transform=ax.transAxes, ha='center')
    ax.set_xlabel('Logged optimizer step'); ax.set_ylabel(ylabel); ax.grid(alpha=.22)

def main():
    p = argparse.ArgumentParser(); p.add_argument('archive12',type=Path); p.add_argument('archive3',type=Path); p.add_argument('out',type=Path); a=p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs={}; hashes={}
    for path, spec in [(a.archive12,RUNS[:2]),(a.archive3,RUNS[2:])]:
        with tarfile.open(path) as t:
            for kind,label in spec:
                m=[m for m in t.getmembers() if m.isfile() and f'FastConformer-RNNT-{kind}/' in m.name and 'events.out.tfevents' in m.name]
                assert len(m)==1, m
                raw=t.extractfile(m[0]).read(); hashes[Path(m[0].name).name]=hashlib.sha256(raw).hexdigest(); runs[label]=scalar_events(raw)
            if path==a.archive3:
                log=t.extractfile('rnnt-2000-b4-4707781.log').read()
                for name in ['train_rnnt_2000_b4.sh','hse_rnnt_2000_b4.sbatch']:
                    m=next(m for m in t.getmembers() if Path(m.name).name==name)
                    (a.out/name).write_bytes(t.extractfile(m).read())
    summary={name:{tag:summary_for(rec) for tag,rec in data.items() if rec} for name,data in runs.items()}
    latest=runs[RUNS[-1][1]]; s=summary[RUNS[-1][1]]
    assert s['train_loss']['count']==40 and s['train_loss']['last_step']==1999
    assert abs(s['train_loss']['last']-2.351116)<1e-5 and s['val_wer']['count']==7 and s['val_wer']['min']==1
    preds=re.findall(r'predicted:([^\r\n]*)',log.decode(errors='replace'))
    audit={'job_id':4707781,'state':'COMPLETED','elapsed_seconds':710,'elapsed_source':'User supplied sacct output','max_steps':2000,'batch_size':4,'gpu':'Tesla V100-SXM2-32GB','optimizer_lr':.001,'min_lr':.00001,'warmup_steps':100,'log_every_n_steps':50,'logged_predictions':len(preds),'nonempty_logged_predictions':sum(bool(x.strip()) for x in preds),'validation_points':[{'step':i,'wer':v} for i,_,v in latest['val_wer']], 'median_train_step_seconds':statistics.median(v for _,_,v in latest['train_step_timing in s']),'archive_sha256':hashlib.sha256(a.archive3.read_bytes()).hexdigest(),'log_sha256':hashlib.sha256(log).hexdigest(),'tensorboard_event_sha256':hashes}
    (a.out/'exp03_run_summary.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    (a.out/'metrics_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (a.out/'tensorboard_scalars.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['experiment','tag','step','wall_time_unix','value'])
        for name,data in runs.items():
            for tag,rec in sorted(data.items()):
                for step,wall,v in rec: w.writerow([name,tag,step,f'{wall:.6f}',f'{v:.9g}'])
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    for tag,title,ylabel,filename in METRICS:
        fig,axes=plt.subplots(1,3,figsize=(15,4.6),constrained_layout=True)
        for ax,(name,data),color in zip(axes,runs.items(),COLORS): chart(ax,data,tag,name,ylabel,color)
        fig.suptitle(title+' — three independent runs',fontweight='bold',fontsize=15)
        fig.savefig(a.out/filename,dpi=200,facecolor='white'); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,(tag,title,ylabel,_) in zip(axes.flat,METRICS[:4]): chart(ax,latest,tag,title,ylabel,COLORS[-1])
    fig.suptitle('FastConformer RNN-T — EXP-03 · 2000 steps, batch 4',fontweight='bold',fontsize=16)
    fig.savefig(a.out/'07_experiment_2000_overview.png',dpi=200,facecolor='white'); plt.close(fig)
    print(json.dumps(audit,indent=2))

if __name__=='__main__': main()

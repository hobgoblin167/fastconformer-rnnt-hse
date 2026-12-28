import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import struct
import tarfile
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def varint(buf, pos):
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 127) << shift
        if not byte & 128:
            return value, pos
        shift += 7
        if shift > 70:
            raise ValueError("Invalid varint")


def fields(buf):
    pos = 0
    while pos < len(buf):
        key, pos = varint(buf, pos)
        field, typ = key >> 3, key & 7
        if typ == 0:
            value, pos = varint(buf, pos)
        elif typ == 1:
            value, pos = buf[pos:pos+8], pos+8
        elif typ == 2:
            length, pos = varint(buf, pos)
            value, pos = buf[pos:pos+length], pos+length
        elif typ == 5:
            value, pos = buf[pos:pos+4], pos+4
        else:
            raise ValueError(f"Unsupported protobuf wire type {typ}")
        yield field, typ, value


def scalar_events(raw):
    """Read scalar Summary.Value entries in TensorBoard TFRecord event files."""
    data = collections.defaultdict(list)
    pos = 0
    while pos < len(raw):
        if len(raw) - pos < 16:
            raise ValueError("Incomplete TFRecord header")
        n = struct.unpack_from("<Q", raw, pos)[0]
        start, end = pos+12, pos+12+n
        if end+4 > len(raw):
            raise ValueError("Incomplete TFRecord body")
        pos = end+4
        event = list(fields(raw[start:end]))
        wall = next((struct.unpack("<d", v)[0] for k,t,v in event if k == 1 and t == 1), 0.0)
        step = next((v for k,t,v in event if k == 2 and t == 0), 0)
        for k,t,summary in event:
            if k != 5 or t != 2:
                continue
            for k2,t2,value in fields(summary):
                if k2 != 1 or t2 != 2:
                    continue
                vfields = list(fields(value))
                tag = next((v.decode("utf-8") for k3,t3,v in vfields if k3==1 and t3==2), None)
                scalar = next((struct.unpack("<f", v)[0] for k3,t3,v in vfields if k3==2 and t3==5), None)
                if tag is not None and scalar is not None:
                    data[tag].append((step, wall, scalar))
    return dict(data)


def manifest_stats(raw, name):
    rows = [json.loads(s) for s in raw.decode("utf-8").splitlines() if s.strip()]
    ids = [Path(row["audio_filepath"]).stem for row in rows]
    speakers = sorted({uid.split("-")[0] for uid in ids})
    durations = [float(row["duration"]) for row in rows]
    return {
        "file": name,
        "records": len(rows),
        "unique_utterance_ids": len(set(ids)),
        "speaker_count": len(speakers),
        "duration_hours": round(sum(durations)/3600, 6),
        "duration_min_sec": min(durations),
        "duration_max_sec": max(durations),
        "duration_median_sec": statistics.median(durations),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "empty_transcripts": sum(not row["text"].strip() for row in rows),
    }, set(speakers), set(ids)


def summary_for(records):
    return {"count": len(records), "first": records[0][2], "last": records[-1][2],
            "min": min(v for _,_,v in records), "max": max(v for _,_,v in records),
            "first_step": records[0][0], "last_step": records[-1][0]}


def series(records, scale=1):
    return np.array([s for s,_,v in records]), np.array([v*scale for s,_,v in records])


def panel(ax, runs, tag, title, ylabel, *, smooth=False, wer=False, log=False):
    colors = ("#4878A8", "#D77A35")
    for (name, data), c in zip(runs.items(), colors):
        rec = data.get(tag, [])
        if not rec:
            continue
        x,y = series(rec, 100 if wer else 1)
        ax.plot(x, y, color=c, lw=1.6, marker="o" if len(x)<20 else None,
                markersize=4, alpha=.3 if smooth and len(x)>40 else 1, label=name)
        if smooth and len(x)>40:
            w = min(50, len(x))
            ma = np.convolve(y, np.ones(w)/w, mode="valid")
            ax.plot(x[w-1:], ma, color=c, lw=2, label=f"{name} · {w}-step mean")
    ax.set(title=title, xlabel="Logged optimizer step", ylabel=ylabel)
    if log:
        ax.set_yscale("symlog", linthresh=1.0 if wer else .1)
    if tag == "val_wer":
        upper = max([110.0] + [v*100*1.05 for data in runs.values() for _,_,v in data.get(tag,[])])
        ax.set_ylim(0, upper)
        end = max([10] + [s+1 for data in runs.values() for s,_,v in data.get("train_loss",[])])
        ax.set_xlim(0, end)
    ax.grid(alpha=.22)
    ax.legend(loc="best", fontsize=8)


def single_metric(out, runs, tag, title, ylabel, filename, *, smooth=False, wer=False, log=False):
    fig, axes = plt.subplots(1,2,figsize=(11,4.4), constrained_layout=True)
    for ax, item in zip(axes, runs.items()):
        panel(ax, dict([item]), tag, item[0], ylabel, smooth=smooth, wer=wer, log=log)
    fig.suptitle(title, fontweight="bold", fontsize=15)
    fig.savefig(out/filename, dpi=220, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out/"manifests").mkdir(exist_ok=True)
    (out/"configs").mkdir(exist_ok=True)
    (out/"tensorboard").mkdir(exist_ok=True)
    runs = {}
    with tarfile.open(args.archive, "r:gz") as t:
        event_names = [m.name for m in t.getmembers() if m.isfile() and "events.out.tfevents" in m.name]
        for kind, name in [("smoke", "EXP-01 · 10 steps"), ("1000", "EXP-02 · 1000 steps")]:
            matched = [s for s in event_names if f"FastConformer-RNNT-{kind}/" in s]
            assert len(matched)==1, matched
            raw = t.extractfile(matched[0]).read()
            runs[name] = scalar_events(raw)
            (out/"tensorboard"/Path(matched[0]).name).write_bytes(raw)
        audits = {}
        meta = {}
        for split in ("train", "val"):
            raw = t.extractfile(f"data/{split}.jsonl").read()
            stats, speakers, ids = manifest_stats(raw, f"manifests/{split}.jsonl")
            (out/"manifests"/f"{split}.jsonl").write_bytes(raw)
            audits[split] = stats
            meta[split] = (speakers,ids)
        audit = {"source_archive": args.archive.name, "manifests": audits,
                 "train_val_utterance_overlap": len(meta["train"][1]&meta["val"][1]),
                 "train_val_speaker_overlap": len(meta["train"][0]&meta["val"][0]),
                 "note": "Metadata audited from supplied manifest JSONL; actual audio files remain on HPC and were not re-read locally."}
        (out/"manifests_summary.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        for name in ("train_rnnt.sh","train_rnnt_1000.sh","hse_rnnt_1000.sbatch","prepare_librispeech.py","prepare_data.sbatch"):
            (out/"configs"/name).write_bytes(t.extractfile(name).read())
    with (out/"tensorboard_scalars.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment","tag","step","wall_time_unix","value"])
        for run, data in runs.items():
            for tag, records in sorted(data.items()):
                for step,wall,val in records:
                    w.writerow([run,tag,step,f"{wall:.6f}",f"{val:.9g}"])
    summary = {run:{tag:summary_for(rec) for tag,rec in data.items() if rec}
               for run, data in runs.items()}
    (out/"metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    assert abs(summary["EXP-02 · 1000 steps"]["train_loss"]["first"]-23.340158)<1e-4
    assert abs(summary["EXP-02 · 1000 steps"]["train_loss"]["last"]-4.798810)<1e-4
    assert summary["EXP-02 · 1000 steps"]["global_step"]["last"]==999
    assert summary["EXP-02 · 1000 steps"]["val_wer"]["min"]==1.0
    assert audits["train"]["records"]==1123 and audits["val"]["records"]==100
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False,"font.size":10.5})
    single_metric(out,runs,"train_loss","RNN-T training loss","Loss","01_training_loss.png",smooth=True)
    single_metric(out,runs,"learning_rate","Learning-rate schedule","Learning rate","02_learning_rate.png")
    single_metric(out,runs,"training_batch_wer","Training batch word error rate","WER (%) · symlog","03_training_batch_wer.png",wer=True,log=True)
    single_metric(out,runs,"val_wer","Validation word error rate","WER (%)","04_validation_wer.png",wer=True)
    single_metric(out,runs,"train_step_timing in s","Training step duration","Seconds · symlog","05_step_duration.png",log=True)
    fig,axes = plt.subplots(2,2,figsize=(12,8), constrained_layout=True)
    latest = {"EXP-02 · 1000 steps":runs["EXP-02 · 1000 steps"]}
    panel(axes[0,0],latest,"train_loss","Training loss","RNN-T loss",smooth=True)
    panel(axes[0,1],latest,"learning_rate","Learning-rate schedule","Learning rate")
    panel(axes[1,0],latest,"val_wer","Validation WER","WER (%)",wer=True)
    panel(axes[1,1],latest,"training_batch_wer","Training batch WER","WER (%) · symlog",wer=True,log=True)
    fig.suptitle("FastConformer RNN-T · EXP-02 · 1000 steps",fontsize=17,fontweight="bold")
    fig.savefig(out/"06_experiment_1000_overview.png",dpi=220,facecolor="white")
    plt.close(fig)
    print(json.dumps({"audit":audit,"scalars":summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

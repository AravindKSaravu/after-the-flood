"""Isolated acquisition-matched road-pixel experiment and fixed metric semantics."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SPEC=ROOT/'results/matched_roads'
WORK=ROOT/'work/matched_roads'
RAW=ROOT/'data/matched_roads'
BINS=10000
# Exact administrative artifact from the archived, original distinct-upload.tar.gz.
# The later local verification includes launcher/Slurm fixes. Neither copy is a result.
REMOTE_ADMIN_VERSIONS={'results/distinct_roads/implementation_verification.json':
                      'e6adb5647d374742eba7deedd4e3159339c43ceb1b77c3c77e9af4344e702c0d'}


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8');temp.replace(p)
def rows(p):return [json.loads(v) for v in Path(p).read_text(encoding='utf8').splitlines()]
def write_rows(p,items):
    p=Path(p);assert not p.exists(),p;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(v)+'\n' for v in items),encoding='utf8')
def protocol():
    p=read(SPEC/'protocol.json');assert sha(SPEC/'protocol.json')==read(SPEC/'protocol_lock.json')['sha256']
    for name,digest in p['spec_hashes'].items():assert sha(SPEC/name)==digest,name
    return p
def historical_digest_ok(name,actual,expected,local=True):
    return actual==expected or (not local and REMOTE_ADMIN_VERSIONS.get(name)==actual)

def historical(local=True):
    ref=read(SPEC/'historical_reference.json');checked=0
    for name,digest in ref.items():
        path=ROOT/name
        if not local and not path.exists():continue
        actual=sha(path)
        assert historical_digest_ok(name,actual,digest,local),name
        if actual!=digest:print({'verified_original_remote_administrative_artifact':name,'sha256':actual},flush=True)
        checked+=1
    return checked


def histogram(probability,target):
    known=target!=255;p=np.asarray(probability)[known];y=np.asarray(target)[known]
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.isin(y,[0,1]).all()
    indices=np.minimum((p*BINS).astype(np.int64),BINS-1);assert (indices>=0).all()
    return np.stack([np.bincount(indices[y==c],minlength=BINS) for c in [0,1]])


def metrics(tp,fp,fn,tn):
    tp,fp,fn,tn=map(int,[tp,fp,fn,tn])
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':tp/(tp+fp) if tp+fp else None,
            'recall':tp/(tp+fn) if tp+fn else None,'iou':tp/(tp+fp+fn) if tp+fp+fn else None,
            'f05':1.25*tp/(1.25*tp+.25*fn+fp) if tp+fn+fp else 0.}


def histogram_metrics(h,threshold_bin):
    return metrics(h[1,threshold_bin:].sum(),h[0,threshold_bin:].sum(),h[1,:threshold_bin].sum(),h[0,:threshold_bin].sum())


def choose_threshold(hists):
    best=None
    for threshold_bin in range(500,10000,500):
        events={name:histogram_metrics(h,threshold_bin) for name,h in hists.items()}
        assert all(m['recall'] is not None and m['iou'] is not None for m in events.values())
        minimum=min(m['recall'] for m in events.values());f05=float(np.mean([m['f05'] for m in events.values()]))
        iou=float(np.mean([m['iou'] for m in events.values()]));eligible=minimum>=.5
        key=(int(eligible),f05 if eligible else minimum,iou if eligible else f05,minimum if eligible else iou,-threshold_bin)
        item={'threshold_bin':threshold_bin,'threshold':threshold_bin/BINS,'events':events,
              'mean_f05':f05,'mean_iou':iou,'minimum_event_recall':minimum,'recall_floor_met':eligible,'selection_key':list(key)}
        if best is None or key>tuple(best['selection_key']):best=item
    return best


def epoch_key(value):
    ok=value['recall_floor_met']
    return (int(ok),value['mean_f05'] if ok else value['minimum_event_recall'],
            value['mean_iou'] if ok else value['mean_f05'],0. if ok else value['mean_iou'])

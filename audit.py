"""Reconstruct the original held-out TTS split and stress-test the saved checkpoints.
The original dataset and regenerated controls remain local. No audio is exported.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy import signal
from sklearn.metrics import accuracy_score, f1_score
from train import real_rows, split
from audio import load_audio, mfcc, SR
from predict import load_checkpoint
from networks import KEYS,NAMES
ROOT=Path(__file__).resolve().parent

def eligible_paths(rows,s):
    out=[]
    for path,group in rows:
        try:
            y=load_audio(path)
            if len(y)>=SR*s:out.append((y[:SR*s],group))
        except (ValueError,RuntimeError,OSError):pass
    return out

def heldout(real,fake,s):
    r=eligible_paths(real,s);f=eligible_paths(fake,s);rng=np.random.default_rng(42+s)
    for a,b in zip(split(r,42),split(f,43)):
        n=min(len(a),len(b));a=rng.choice(a,n,replace=False);b=rng.choice(b,n,replace=False);y=np.array([0]*n+[1]*n);order=rng.permutation(len(y))
        clips=[r[i][0] for i in a]+[f[i][0] for i in b]
    return [clips[i] for i in order],y[order]

def condition(y,name,rng):
    if name=='Clean':return y
    if name=='Noise (15 dB SNR)':
        n=rng.standard_normal(len(y));n*=np.sqrt(np.mean(y*y)/(np.mean(n*n)*10**1.5));return (y+n).astype(np.float32)
    if name=='Telephone-like bandpass':return signal.sosfilt(signal.butter(4,[300,3400],btype='bandpass',fs=SR,output='sos'),y).astype(np.float32)
    raise ValueError(name)

def run(a):
    torch.set_num_threads(2);real=real_rows(Path(a.dataset));fake=[(p,p.stem) for p in sorted(Path(a.fake_dir).glob('*.wav'))];out=[]
    for s in a.seconds:
        clips,y=heldout(real,fake,s)
        models={k:load_checkpoint(ROOT/'models'/a.mode/f'{k}_{s}s.pt') for k in KEYS}
        for name in ('Clean','Noise (15 dB SNR)','Telephone-like bandpass'):
            rng=np.random.default_rng(2026);X=torch.from_numpy(np.stack([mfcc(condition(w,name,rng),s) for w in clips]));preds=[]
            for k,n in zip(KEYS,NAMES):
                model,c=models[k]
                with torch.no_grad():p=torch.sigmoid(model((X-c['mean'])/c['std'])).numpy()
                pred=p>=.5;preds.append(p);out.append({'seconds':s,'condition':name,'model':n,'test_count':len(y),'accuracy':float(accuracy_score(y,pred)),'f1':float(f1_score(y,pred,zero_division=0))})
            p=np.stack(preds);accept=(p<.4).all(axis=0)|(p>.6).all(axis=0);pred=(p>.6).all(axis=0)
            out.append({'seconds':s,'condition':name,'model':'Unanimous screening','test_count':len(y),'coverage':float(accept.mean()),'accuracy':float(accuracy_score(y[accept],pred[accept])) if accept.any() else None,'accepted_count':int(accept.sum())})
            print(s,name,'complete',flush=True)
    (ROOT/'reports'/f'{a.mode}_robustness.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['tts','tts_augmented'],default='tts');p.add_argument('--dataset',required=True);p.add_argument('--fake-dir',required=True);p.add_argument('--seconds',type=int,nargs='+',default=[5,10,15],choices=[5,10,15]);run(p.parse_args())

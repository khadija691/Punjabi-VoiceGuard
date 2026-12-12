"""Multi-model screening and local explanations. All outputs are experimental."""
import numpy as np
import torch
from audio import SR, mfcc
from networks import KEYS, NAMES

LIMITATION = ('Experimental acoustic screening only. TTS checkpoints distinguish field-recorded Punjabi from '
              'low-fidelity eSpeak Punjabi, not validated Western Punjabi voice clones. '
              'Scores are uncalibrated; agreement is not independent corroboration.')

def label(score):
    return 'Likely genuine' if score < .4 else 'Likely synthetic' if score > .6 else 'Inconclusive'

def agreement(scores):
    labels=[label(x) for x in scores]
    # Unanimity is deliberately conservative. No vote weighting from test accuracy.
    return labels[0] if len(labels)==4 and len(set(labels))==1 else 'Inconclusive'

def investigate(y, seconds, checkpoints):
    if set(checkpoints)!=set(KEYS):
        raise ValueError('All four checkpoints for this duration are required for comparison.')
    for key,(_,c) in checkpoints.items():
        if c['key']!=key or c['seconds']!=seconds: raise ValueError('Checkpoint mismatch.')
    n=seconds*SR
    if len(y)<n: raise ValueError(f'Record at least {seconds} seconds of clear speech.')
    starts=list(range(0,len(y)-n+1,n))[:12]
    valid=[]; features=[]; windows=[]
    for i,start in enumerate(starts):
        a=y[start:start+n]; rms=float(np.sqrt(np.mean(a*a)))
        row={'start':start/SR,'end':(start+n)/SR,'rms':rms,'scores':None,'verdict':'Skipped: low signal'}
        if rms>=1e-4:
            valid.append(i);features.append(mfcc(a,seconds))
        windows.append(row)
    if not features: raise ValueError('No full window contains sufficient signal.')
    features=np.stack(features);scores={}
    for key,(model,c) in checkpoints.items():
        x=(torch.from_numpy(features)-c['mean'])/c['std']
        with torch.no_grad(): p=torch.sigmoid(model(x)).cpu().numpy()
        if not np.isfinite(p).all(): raise ValueError('Non-finite model output.')
        scores[key]=p
    for j,i in enumerate(valid):
        d={k:float(scores[k][j]) for k in KEYS}
        windows[i].update(scores=d,verdict=agreement(list(d.values())),mean=float(np.mean(list(d.values()))))
    models=[{'key':k,'name':name,'score':float(scores[k].mean()),'label':label(float(scores[k].mean()))} for k,name in zip(KEYS,NAMES)]
    verdicts=[windows[i]['verdict'] for i in valid]
    if 'Likely synthetic' in verdicts and 'Likely genuine' in verdicts: verdict='Mixed window predictions'
    elif len(valid)!=len(starts) or len(set(verdicts))!=1: verdict='Inconclusive'
    else: verdict=verdicts[0]
    if len(y)>len(starts)*n and verdict=='Likely genuine': verdict='Likely genuine (analyzed windows only)'
    highest=max(valid,key=lambda i:windows[i]['mean'])
    return {'verdict':verdict,'models':models,'windows':windows,'duration':len(y)/SR,
            'analyzed':len(valid)*seconds,'unprocessed':len(y)/SR-len(valid)*seconds,
            'seconds':seconds,'features':features,'valid':valid,'highest':highest,
            'peak':float(np.max(np.abs(y))), 'clipping_pct':100*float(np.mean(np.abs(y)>=.999))}

def explain(model,c,features):
    """Gradient times input relative to training mean; coefficient ablations measure score change."""
    x=((torch.from_numpy(features)-c['mean'])/c['std']).unsqueeze(0).detach().requires_grad_(True)
    model.eval(); p=torch.sigmoid(model(x))[0]
    grad=torch.autograd.grad(p,x)[0]; sal=(grad*x).detach().cpu().numpy()[0]
    with torch.no_grad():
        masked=x.detach().repeat(20,1,1)
        for i in range(20): masked[i,:,i]=0
        altered=torch.sigmoid(model(masked)).cpu().numpy()
    return {'saliency':sal,'delta':float(p.detach())-altered,'score':float(p.detach())}

def findings(r):
    out=[]
    for cls in ('Likely synthetic','Likely genuine','Inconclusive'):
        n=sum(m['label']==cls for m in r['models']);out.append(f'{n} of 4 models have mean scores in the {cls.lower()} band.')
    w=r['windows'][r['highest']]
    out.append(f"Highest mean synthetic score across models: {w['mean']:.1%} at {w['start']:.0f}-{w['end']:.0f} s. This locates a model response, not a proven edit.")
    out.append(f"{r['analyzed']:.0f} of {r['duration']:.2f} seconds analyzed; {r['unprocessed']:.2f} seconds not scored (partial tail, low signal or window limit).")
    out.append('The waveform, spectrogram and pitch are descriptive context, not independent proof of fabrication.')
    return out

def estimate_pitch(y):
    from scipy import signal
    size=int(.04*SR);hop=int(.02*SR);lo=int(SR/400);hi=int(SR/70)
    times=[];pitches=[]
    for start in range(0,len(y)-size+1,hop):
        a=y[start:start+size].astype(float);a-=a.mean()
        if np.sqrt(np.mean(a*a))<.003:continue
        c=signal.correlate(a,a,mode='full',method='fft')[size-1:];c/=max(c[0],1e-12)
        peaks,_=signal.find_peaks(c[lo:hi+1]);
        if not len(peaks):continue
        lag=int(peaks[np.argmax(c[lo+peaks])]+lo)
        if c[lag]>=.45:times.append((start+size/2)/SR);pitches.append(SR/lag)
    return np.asarray(times),np.asarray(pitches)

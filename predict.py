"""Load a trusted local checkpoint and score fixed-length speech windows."""
from pathlib import Path
import numpy as np
import torch
from audio import load_audio,mfcc,SR
from networks import build_model
ROOT=Path(__file__).resolve().parent

def load_checkpoint(path):
    c=torch.load(path,map_location='cpu',weights_only=True)
    model=build_model(c['key'],c['seconds']);model.load_state_dict(c['state_dict']);model.eval()
    return model,c

def predict(model,c,y):
    s=c['seconds'];n=s*SR
    if len(y)<n:raise ValueError(f'Please provide at least {s} seconds of clear speech.')
    # Up to 12 nonoverlapping windows, with no zero padding.
    starts=list(range(0,len(y)-n+1,n))[:12];features=np.stack([mfcc(y[i:i+n],s) for i in starts]);X=(torch.from_numpy(features)-c['mean'])/c['std']
    with torch.no_grad():scores=torch.sigmoid(model(X)).numpy()
    score=float(scores.mean());label='Inconclusive' if .4<=score<=.6 else ('Likely synthetic / fake' if score>.6 else 'Likely genuine / real')
    return {'score':score,'label':label,'window_scores':scores.tolist(),'features':features[0],'seconds_analyzed':len(starts)*s}

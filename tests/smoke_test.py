"""Run from project root: python -m tests.smoke_test"""
from pathlib import Path
import numpy as np
import torch
from audio import load_audio,mfcc,SR
from predict import load_checkpoint,predict
from networks import KEYS,build_model

def main():
    torch.set_num_threads(2)
    for s in (5,10,15):
        y=np.sin(2*np.pi*220*np.arange(SR*s)/SR).astype(np.float32)
        x=mfcc(y,s);assert x.shape==(s*100,20) and np.isfinite(x).all()
        for key in KEYS:
            with torch.no_grad():assert build_model(key,s)(torch.from_numpy(x[None])).shape==(1,)
    y=load_audio(Path('demo/synthetic_example.wav'))
    for p in sorted(Path('models').glob('*/*.pt')):
        model,c=load_checkpoint(p);result=predict(model,c,y);assert 0<=result['score']<=1;print(p.name,round(result['score'],4),result['label'])
    print('Smoke tests passed.')
if __name__=='__main__':main()

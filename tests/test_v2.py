"""Run with python -m tests.test_v2 from project root."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from audio import load_audio,SR
from investigation import investigate,explain,estimate_pitch,agreement
from report_export import pdf_report
from predict import load_checkpoint
from networks import KEYS

def main():
    torch.set_num_threads(2);p=Path('demo/synthetic_example.wav');y=load_audio(p);digest=hashlib.sha256(p.read_bytes()).hexdigest()
    assert agreement([.9,.8,.7,.61])=='Likely synthetic';assert agreement([.9,.8,.7,.39])=='Inconclusive'
    for mode,lengths in [('tts',(5,10,15)),('tts_augmented',(5,))]:
        for s in lengths:
            models={k:load_checkpoint(Path('models')/mode/f'{k}_{s}s.pt') for k in KEYS};r=investigate(y,s,models)
            assert len(r['models'])==4 and r['analyzed']<=r['duration']
            for key,(m,c) in models.items():
                e=explain(m,c,r['features'][0]);assert e['saliency'].shape==(s*100,20) and e['delta'].shape==(20,) and np.isfinite(e['delta']).all() and np.isfinite(e['saliency']).all()
            assert pdf_report(r,mode,digest).startswith(b'%PDF');print(mode,s,r['verdict'],flush=True)
            try:investigate(y[:SR],s,models);raise AssertionError('short clip accepted')
            except ValueError:pass
    t,f=estimate_pitch(np.sin(2*np.pi*200*np.arange(SR)/SR).astype(np.float32));assert len(f) and abs(np.median(f)-200)<5
    print('All V2 tests passed.')
if __name__=='__main__':main()

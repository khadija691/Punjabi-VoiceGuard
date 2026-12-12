"""Shared preprocessing: mono 16 kHz, normalization, noise floor reduction, MFCC."""
import io
import numpy as np
import soundfile as sf
from scipy import signal, fft
from functools import lru_cache
from math import gcd
SR=16000
DURATIONS=(5,10,15)

def load_audio(source):
    if isinstance(source,bytes): source=io.BytesIO(source)
    y,sr=sf.read(source,dtype='float32',always_2d=True); y=y.mean(axis=1)
    if sr!=SR:
        g=gcd(sr,SR); y=signal.resample_poly(y,SR//g,sr//g).astype(np.float32)
    if not len(y) or not np.isfinite(y).all() or np.sqrt(np.mean(y*y))<1e-4: raise ValueError('Empty, invalid or silent audio.')
    return y

@lru_cache(maxsize=1)
def mel_bank():
    edges=700*(10**(np.linspace(0,2595*np.log10(1+8000/700),42)/2595)-1)
    f=np.fft.rfftfreq(512,1/SR)
    return np.stack([np.maximum(0,np.minimum((f-a)/(b-a),(c-f)/(c-b))) for a,b,c in zip(edges[:-2],edges[1:-1],edges[2:])]).astype(np.float32)

def mfcc(y,seconds):
    if len(y)<SR*seconds: raise ValueError(f'Record at least {seconds} seconds.')
    y=y[:SR*seconds];y=y/(np.max(np.abs(y))+1e-8)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,(200,200)),400)[::160][:seconds*100]
    power=(np.abs(np.fft.rfft(frames*np.hanning(400),n=512,axis=1))**2).astype(np.float32)
    power=np.maximum(power-.5*np.quantile(power,.1,axis=0),1e-10)
    return fft.dct(np.log(np.maximum(power@mel_bank().T,1e-10)),type=2,axis=1,norm='ortho')[:,:20].astype(np.float32)

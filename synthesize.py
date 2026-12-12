"""Independent synthetic Punjabi controls, not RVC or validated Western Punjabi."""
import argparse,random,shutil,subprocess
from pathlib import Path
import soundfile as sf
from audio import load_audio,SR
SUBJECTS=['ਸਾਡੇ ਪਿੰਡ ਦੇ ਲੋਕ','ਮੇਰੇ ਘਰ ਦੇ ਬੱਚੇ','ਸਾਡੇ ਸਕੂਲ ਦੇ ਵਿਦਿਆਰਥੀ','ਮੇਰੇ ਪੁਰਾਣੇ ਦੋਸਤ','ਅੱਜ ਸਵੇਰੇ ਅਸੀਂ','ਸਾਡੇ ਗੁਆਂਢੀ','ਮੇਰੇ ਭਰਾ ਤੇ ਭੈਣ','ਖੇਤਾਂ ਵਿੱਚ ਕੰਮ ਕਰਨ ਵਾਲੇ ਲੋਕ','ਸਾਡੇ ਸ਼ਹਿਰ ਦੇ ਦੁਕਾਨਦਾਰ','ਘਰ ਦੇ ਸਾਰੇ ਜੀਅ','ਸਾਡੇ ਪਰਿਵਾਰ ਦੇ ਲੋਕ','ਅੱਜ ਦੁਪਹਿਰ ਨੂੰ ਅਸੀਂ']
ACTIONS=['ਬਾਜ਼ਾਰ ਵਿੱਚ ਜਾ ਕੇ ਤਾਜ਼ੀਆਂ ਸਬਜ਼ੀਆਂ ਲੈ ਕੇ ਆਏ','ਘਰ ਦੇ ਵਿਹੜੇ ਵਿੱਚ ਬੈਠ ਕੇ ਚਾਹ ਪੀਤੀ','ਸਵੇਰੇ ਉੱਠ ਕੇ ਖੇਤਾਂ ਵੱਲ ਤੁਰ ਪਏ','ਸਕੂਲ ਦੇ ਬਾਹਰ ਬੈਠ ਕੇ ਗੱਲਾਂ ਕਰਦੇ ਰਹੇ','ਮੀਂਹ ਤੋਂ ਪਹਿਲਾਂ ਆਪਣਾ ਸਾਰਾ ਕੰਮ ਮੁਕਾ ਲਿਆ','ਪਿੰਡ ਦੇ ਰਾਹ ਉੱਤੇ ਹੌਲੀ ਹੌਲੀ ਤੁਰਦੇ ਰਹੇ','ਦੋਸਤਾਂ ਨਾਲ ਮਿਲ ਕੇ ਨਵੀਂ ਕਿਤਾਬ ਪੜ੍ਹੀ','ਸ਼ਾਮ ਨੂੰ ਘਰ ਆ ਕੇ ਰੋਟੀ ਖਾਧੀ','ਨੇੜੇ ਦੀ ਦੁਕਾਨ ਤੋਂ ਫਲ ਖਰੀਦ ਕੇ ਲਿਆਏ','ਅੱਜ ਦੇ ਮੌਸਮ ਬਾਰੇ ਗੱਲਾਂ ਕਰਦੇ ਰਹੇ','ਬਾਗ ਵਿੱਚ ਬੈਠ ਕੇ ਪੰਛੀਆਂ ਦੀ ਆਵਾਜ਼ ਸੁਣੀ','ਘਰ ਵਿੱਚ ਬੈਠ ਕੇ ਪੁਰਾਣੇ ਦਿਨਾਂ ਨੂੰ ਯਾਦ ਕੀਤਾ']
ENDINGS=['ਫੇਰ ਅਸੀਂ ਘਰ ਵਾਪਸ ਆਏ ਤੇ ਸਾਰੇ ਮਿਲ ਕੇ ਖਾਣਾ ਖਾਧਾ।','ਅੱਜ ਸਾਰਾ ਦਿਨ ਮੌਸਮ ਚੰਗਾ ਰਿਹਾ ਤੇ ਹਵਾ ਵੀ ਠੰਢੀ ਸੀ।','ਇਸ ਤੋਂ ਬਾਅਦ ਸਾਰੇ ਆਪਣੇ ਆਪਣੇ ਕੰਮ ਵਿੱਚ ਲੱਗ ਗਏ।','ਸ਼ਾਮ ਨੂੰ ਫੇਰ ਸਾਰੇ ਇਕੱਠੇ ਹੋਏ ਤੇ ਬਹੁਤ ਦੇਰ ਤੱਕ ਗੱਲਾਂ ਕੀਤੀਆਂ।','ਸਾਡੇ ਪਿੰਡ ਵਿੱਚ ਅੱਜ ਬਹੁਤ ਰੌਣਕ ਸੀ ਤੇ ਲੋਕ ਖੁਸ਼ ਸਨ।','ਅਗਲੇ ਦਿਨ ਅਸੀਂ ਫੇਰ ਮਿਲਣ ਦਾ ਫੈਸਲਾ ਕੀਤਾ ਤੇ ਘਰ ਚਲੇ ਗਏ।']
def generate(dest,count,exe=None):
    exe=exe or shutil.which('espeak-ng') or shutil.which('espeak')
    if not exe:raise RuntimeError('Install eSpeak NG or provide --exe PATH.')
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);rng=random.Random(42);pairs=[(s,a) for s in SUBJECTS for a in ACTIONS];rng.shuffle(pairs)
    if not 1<=count<=len(pairs):raise ValueError('Count must be 1 to 144.')
    for i,(s,a) in enumerate(pairs[:count]):
        text=f'{s} {a}। '+ ' '.join(rng.choice(ENDINGS) for _ in range(4));p=dest/f'tts_{i:03d}.wav'
        subprocess.run([exe,'-v','pa','-s',str(rng.randint(105,140)),'-p',str(rng.randint(35,65)),'-w',str(p),text],check=True,capture_output=True)
        sf.write(p,load_audio(p),SR,subtype='PCM_16')
    print('Generated independent Punjabi TTS controls; not RVC.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dest',default='data/fake_tts');p.add_argument('--count',type=int,default=120);p.add_argument('--exe');a=p.parse_args();generate(a.dest,a.count,a.exe)

"""Reproducible balanced group splits and evaluation for all 12 experiments."""
import argparse,json,csv,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score
from audio import load_audio,mfcc,DURATIONS,SR
from networks import build_model,KEYS,NAMES
ROOT=Path(__file__).resolve().parent

def split(rows,seed):
    g=np.array([r[1] for r in rows]);idx=np.arange(len(g))
    if len(set(g))<7:raise ValueError('Need at least 7 independent groups.')
    tr,h=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=seed).split(idx,groups=g));v,t=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed+1).split(h,groups=g[h]));return tr,h[v],h[t]
def real_rows(root):
    return [(root/r['audio_filepath'],r['recording']) for name in ('train','dev','test') for line in (root/f'{name}.jsonl').read_text(encoding='utf-8').splitlines() if (r:=json.loads(line))]
def eligible(rows,s):
    out=[]
    for p,g in rows:
        try:
            y=load_audio(p)
            if len(y)>=s*SR:out.append((mfcc(y,s),g))
        except (ValueError,RuntimeError,OSError) as e:print('Skipped audio:',type(e).__name__)
    return out
def dataset(real,fake,s,mode):
    if mode=="tts_augmented":return augmented_dataset(real,fake,s)
    r=eligible(real,s);f=eligible(fake,s);rng=np.random.default_rng(42+s);parts=[]
    if mode=='rvc':
        both=r+f;labels=np.array([0]*len(r)+[1]*len(f));indices=[(i[labels[i]==0],i[labels[i]==1]-len(r)) for i in split(both,42)]
    else:indices=zip(split(r,42),split(f,43))
    for a,b in indices:
        n=min(len(a),len(b))
        if n<1:raise ValueError('Every split needs both classes.')
        a=rng.choice(a,n,replace=False);b=rng.choice(b,n,replace=False);X=np.stack([r[i][0] for i in a]+[f[i][0] for i in b]);y=np.array([0]*n+[1]*n);order=rng.permutation(len(y));parts.append((X[order],y[order]))
    mean=parts[0][0].mean((0,1));std=parts[0][0].std((0,1)).clip(1e-5);parts=[((X-mean)/std,y) for X,y in parts]
    return parts,mean,std,{'eligible_real':len(r),'eligible_fake':len(f),'train':len(parts[0][1]),'validation':len(parts[1][1]),'test':len(parts[2][1])}
def augmented_dataset(real,fake,s):
    # Exact original source-group split; add two views of TRAINING clips only.
    from scipy import signal
    def waves(rows):
        out=[]
        for p,g in rows:
            try:
                y=load_audio(p)
                if len(y)>=s*SR:out.append((y[:s*SR],g))
            except (ValueError,RuntimeError,OSError):pass
        return out
    r=waves(real);f=waves(fake);rng=np.random.default_rng(42+s);aug=np.random.default_rng(9042+s);parts=[];original_train=0
    for j,(a,b) in enumerate(zip(split(r,42),split(f,43))):
        n=min(len(a),len(b));a=rng.choice(a,n,replace=False);b=rng.choice(b,n,replace=False);y=np.array([0]*n+[1]*n);order=rng.permutation(len(y));clips=[r[i][0] for i in a]+[f[i][0] for i in b];X=np.stack([mfcc(w,s) for w in clips])[order];y=y[order];clips=[clips[i] for i in order]
        if j==0:
            original_train=len(y);views=[];filt=signal.butter(4,[300,3400],btype='bandpass',fs=SR,output='sos')
            for w in clips:
                noise=aug.standard_normal(len(w));snr=aug.uniform(10,25);noise*=np.sqrt(np.mean(w*w)/(np.mean(noise*noise)*10**(snr/10)));views.append(mfcc((w+noise).astype(np.float32),s))
            band=[mfcc(signal.sosfilt(filt,w).astype(np.float32),s) for w in clips];X=np.concatenate([X,np.stack(views),np.stack(band)]);y=np.tile(y,3)
        parts.append((X,y))
    mean=parts[0][0].mean((0,1));std=parts[0][0].std((0,1)).clip(1e-5);parts=[((X-mean)/std,y) for X,y in parts]
    return parts,mean,std,{'eligible_real':len(r),'eligible_fake':len(f),'train':len(parts[0][1]),'original_train':original_train,'validation':len(parts[1][1]),'test':len(parts[2][1])}
def evaluate(model,X,y):
    model.eval()
    with torch.no_grad():
        logits=torch.cat([model(torch.from_numpy(x)) for x in np.array_split(X,max(1,(len(X)+15)//16))]);prob=torch.sigmoid(logits).numpy();loss=nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(y,dtype=torch.float32)).item()
    pred=(prob>=.5).astype(int)
    return {'loss':loss,'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'auc':float(roc_auc_score(y,prob)),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}
def run(a):
    torch.set_num_threads(a.threads);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    if a.mode in ('tts','tts_augmented'):real=real_rows(Path(a.dataset));fake=[(p,p.stem) for p in sorted(Path(a.fake_dir).glob('*.wav'))]
    else:
        real=[];fake=[];base=Path(a.manifest).resolve().parent
        with open(a.manifest,encoding='utf-8-sig',newline='') as file:
            for row in csv.DictReader(file):
                if row['label'] not in ('real','fake'):raise ValueError('label must be real or fake')
                (real if row['label']=='real' else fake).append((base/row['path'],row['group']))
        if not set(g for _,g in fake).issubset(set(g for _,g in real)):raise ValueError('Each converted group requires its real group.')
        if a.include_licensed_real:
            real.extend((p,'licensed:'+g) for p,g in real_rows(Path(a.dataset)))
    dest=ROOT/'models'/a.mode;dest.mkdir(parents=True,exist_ok=True);report=ROOT/'reports'/f'{a.mode}_metrics.json';report.parent.mkdir(exist_ok=True);results=json.loads(report.read_text()) if report.exists() else []
    for s in a.seconds:
        parts,mean,std,counts=dataset(real,fake,s,a.mode);(X,y),(V,vy),(T,ty)=parts;print(s,counts,flush=True)
        for key in a.models:
            torch.manual_seed(42);model=build_model(key,s);opt=torch.optim.Adam(model.parameters(),lr=.001);loss_fn=nn.BCEWithLogitsLoss();hist=[]
            loader=DataLoader(TensorDataset(torch.from_numpy(X),torch.tensor(y,dtype=torch.float32)),batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42))
            for epoch in range(a.epochs):
                model.train();total=0.;correct=0
                for xb,yb in loader:
                    opt.zero_grad();logits=model(xb);loss=loss_fn(logits,yb);loss.backward();opt.step();total+=loss.item()*len(yb);correct+=((logits.detach()>=0)==yb.bool()).sum().item()
                v=evaluate(model,V,vy);hist.append({'epoch':epoch+1,'train_loss':total/len(y),'train_accuracy':correct/len(y),'val_loss':v['loss'],'val_accuracy':v['accuracy']})
            test=evaluate(model,T,ty);torch.save({'state_dict':model.state_dict(),'mean':torch.tensor(mean),'std':torch.tensor(std),'seconds':s,'key':key,'mode':a.mode,'epochs':a.epochs},dest/f'{key}_{s}s.pt')
            results=[v for v in results if (v['model'],v['seconds'])!=(key,s)]+[{'model':key,'name':NAMES[KEYS.index(key)],'seconds':s,'mode':a.mode,'epochs':a.epochs,'counts':counts,'metrics':test,'history':hist}];report.write_text(json.dumps(results,indent=2));print(key,s,test,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['tts','tts_augmented','rvc'],default='tts');p.add_argument('--dataset',default='data/source/punjabi-asr-sample');p.add_argument('--fake-dir',default='data/fake_tts');p.add_argument('--manifest',default='data/rvc_manifest.csv');p.add_argument('--include-licensed-real',action='store_true');p.add_argument('--seconds',nargs='+',type=int,choices=DURATIONS,default=list(DURATIONS));p.add_argument('--models',nargs='+',choices=KEYS,default=list(KEYS));p.add_argument('--epochs',type=int,default=20);p.add_argument('--threads',type=int,default=2);run(p.parse_args())

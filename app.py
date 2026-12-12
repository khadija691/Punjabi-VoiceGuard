"""Punjabi VoiceGuard V2: research screening, not authenticity certification."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
from scipy import signal
from audio import load_audio,SR
from networks import KEYS,NAMES
from predict import load_checkpoint
from investigation import investigate, explain, findings, LIMITATION
from report_export import pdf_report
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Punjabi VoiceGuard | Research Lab',page_icon='🎙️',layout='wide')
torch.set_num_threads(2)
st.markdown('''<style>.block-container {max-width:1250px;padding-top:2rem} [data-testid="stMetric"] {border:1px solid #334155;border-radius:12px;padding:14px} .stTabs [data-baseweb="tab-list"] {gap:14px} </style>''',unsafe_allow_html=True)
st.title('Punjabi VoiceGuard  /  Research Lab')
st.caption('WESTERN PUNJABI • AUDIO AUTHENTICITY SCREENING • ML & CYBERSECURITY')
files=list((ROOT/'models').glob('*/*.pt'))
if not files: st.error('No checkpoints found. Follow README.md.');st.stop()
modes=sorted({p.parent.name for p in files}); mode=st.radio('Experiment',modes,index=modes.index('tts_augmented') if 'tts_augmented' in modes else 0,horizontal=True,format_func=lambda x:{'tts':'Original TTS baseline','tts_augmented':'Augmented TTS baseline (5 s)','rvc':'RVC research experiment'}.get(x,x))
if mode.startswith('tts'):st.warning(LIMITATION)
else:st.info('RVC research mode. Results depend on consented data and independent evaluation; scores are not proof.')
@st.cache_resource
def checkpoint(path,mtime):return load_checkpoint(path)
def models_for(seconds):
    return {k:checkpoint(str(p),p.stat().st_mtime) for k in KEYS if (p:=ROOT/'models'/mode/f'{k}_{seconds}s.pt').exists()}

tab0,tab1,tab2,tab3,tab4=st.tabs(['Overview','Live detection','Investigation','Model performance','Research & dataset'])
with tab0:
    a,b,c,d=st.columns(4);a.metric('Architectures',4);b.metric('Saved checkpoints',sum(p.parent.name==mode for p in files));c.metric('MFCC features',20);d.metric('Window sizes','5 / 10 / 15 s')
    st.subheader('How to investigate a recording')
    st.markdown('Record or upload speech in **Live detection**, then open **Investigation** to inspect each model, audio windows and feature attribution. Download a report after reviewing the findings.')
    st.info('A genuine sample is not bundled due to dataset redistribution restrictions. Record your own voice or upload an authorized local sample. The synthetic demo is an independent eSpeak example, not a realistic voice clone.')
    if st.button('Clear session results and history'):
        for k in ('analysis','history'):st.session_state.pop(k,None)
        st.rerun()
    if st.session_state.get('history'):st.dataframe(pd.DataFrame(st.session_state.history),hide_index=True,use_container_width=True)
    st.caption('History is session-only and contains scores and input hashes, not audio files. Reloading or clearing the session removes it.')
with tab1:
    lengths=[s for s in (5,10,15) if all((ROOT/'models'/mode/f'{k}_{s}s.pt').exists() for k in KEYS)]
    if not lengths:st.error('Train all four models for at least one duration.');st.stop()
    seconds=st.selectbox('Analysis window (seconds)',lengths,help='5 seconds is practical for a live demonstration. Full windows only; up to 12 per recording.')
    method=st.radio('Audio source',['Record microphone','Upload audio','Synthetic demo'],horizontal=True)
    data=None
    if method=='Record microphone':
        st.caption(f'Speak naturally in Punjabi for at least {seconds} seconds. Allow microphone permission in your browser.')
        f=st.audio_input('Record Punjabi speech');data=f.getvalue() if f else None
    elif method=='Upload audio':
        f=st.file_uploader('Choose audio',type=['wav','mp3','ogg','flac']);data=f.getvalue() if f else None
    else:
        p=ROOT/'demo/synthetic_example.wav';data=p.read_bytes() if p.exists() else None
        st.caption('Known synthetic source: independent eSpeak TTS. Not a held-out benchmark or RVC example.')
    if data:
        digest=hashlib.sha256(data).hexdigest();st.audio(data)
        if st.button('Analyze with all four models',type='primary',use_container_width=True):
            st.session_state.pop('analysis',None)
            try:
                with st.spinner('Extracting MFCCs and comparing models...'):
                    y=load_audio(data);r=investigate(y,seconds,models_for(seconds))
                st.session_state.analysis={'result':r,'wave':y,'mode':mode,'digest':digest}
                h=st.session_state.get('history',[]);st.session_state.history=([{'Input hash':digest[:12],'Experiment':mode,'Window (s)':seconds,'Result':r['verdict']}]+h)[:30]
            except Exception as e:st.error(f'Analysis failed: {e}')
        a=st.session_state.get('analysis')
        if a and (a['digest'],a['mode'],a['result']['seconds'])==(digest,mode,seconds):
            r=a['result'];st.subheader(r['verdict']);x,y,z=st.columns(3);x.metric('Models predicting synthetic',f"{sum(m['label']=='Likely synthetic' for m in r['models'])}/4");y.metric('Audio duration',f"{r['duration']:.2f} s");z.metric('Analyzed',f"{r['analyzed']} s")
            st.caption('Agreement requires all four models to agree in a window. Scores below 40% or above 60% are experimental decision bands; not calibrated probabilities.')
            st.markdown('Open **Investigation** for evidence, comparison and export.')
with tab2:
    a=st.session_state.get('analysis')
    if not a or a['mode']!=mode:st.info('Run an analysis in Live detection first.')
    else:
        r=a['result'];y=a['wave'];s=r['seconds'];st.subheader(r['verdict']);st.caption(f"Last analyzed input SHA-256: {a['digest'][:16]}... | {s}s windows")
        st.markdown('### Model comparison')
        for m in r['models']:
            l,rr=st.columns([2,3]);l.write(f"**{m['name']}** | {m['label']}");rr.progress(m['score'],text=f"Synthetic score: {m['score']:.1%}")
        st.markdown('### Time-localized findings')
        rows=[]
        for w in r['windows']:
            row={'Start (s)':w['start'],'End (s)':w['end'],'Agreement':w['verdict']}
            row.update({name:round(w['scores'][k]*100,2) if w['scores'] else None for k,name in zip(KEYS,NAMES)});rows.append(row)
        df=pd.DataFrame(rows);st.dataframe(df,hide_index=True,use_container_width=True);st.caption('Per-model scores in percent. A high-scoring window is not evidence of an actual splice.')
        fig,ax=plt.subplots(figsize=(10,2.4));stride=max(1,len(y)//20000);ax.plot(np.arange(0,len(y),stride)/SR,y[::stride],lw=.6,color='#2563eb')
        for w in r['windows']:
            color={'Likely synthetic':'#ef4444','Likely genuine':'#10b981','Inconclusive':'#f59e0b'}.get(w['verdict'],'#94a3b8');ax.axvspan(w['start'],w['end'],color=color,alpha=.15)
        ax.set(xlabel='Time (seconds)',ylabel='Amplitude',title='Waveform with model-agreement windows');fig.tight_layout();st.pyplot(fig);plt.close(fig)
        for line in findings(r):st.write(line)
        st.markdown('### Explain a specific prediction')
        left,right=st.columns(2);wi=left.selectbox('Window',r['valid'],index=r['valid'].index(r['highest']),format_func=lambda i:f"{r['windows'][i]['start']:.0f} - {r['windows'][i]['end']:.0f} seconds");key=right.selectbox('Explain model',KEYS,index=1,format_func=lambda k:NAMES[KEYS.index(k)])
        model,c=models_for(s)[key];feat=r['features'][r['valid'].index(wi)];e=explain(model,c,feat);clip=y[int(r['windows'][wi]['start']*SR):int(r['windows'][wi]['end']*SR)]
        l,rr=st.columns(2)
        f,t,z=signal.spectrogram(clip,SR,nperseg=400,noverlap=240);fig,ax=plt.subplots(figsize=(6,3));im=ax.pcolormesh(t,f,10*np.log10(np.maximum(z,1e-12)),shading='auto',cmap='magma');ax.set(xlabel='Seconds in window',ylabel='Frequency (Hz)',title='Power spectrogram');fig.colorbar(im,ax=ax,label='dB');fig.tight_layout();l.pyplot(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,3));im=ax.imshow(feat.T,aspect='auto',origin='lower',extent=(0,s,0.5,20.5),cmap='viridis');ax.set(xlabel='Seconds in window',ylabel='Coefficient (1-20)',title='MFCC input');fig.colorbar(im,ax=ax);fig.tight_layout();rr.pyplot(fig);plt.close(fig)
        st.caption('Spectrogram shows energy by frequency; MFCC summarizes the acoustic spectrum for the classifier. Neither graph alone establishes authenticity.')
        from investigation import estimate_pitch
        times,pitches=estimate_pitch(clip)
        fig,ax=plt.subplots(figsize=(10,2));ax.scatter(times,pitches,s=8,color='#2563eb');ax.set(xlabel='Seconds in window',ylabel='Estimated F0 (Hz)',title='Approximate voiced pitch');fig.tight_layout();st.pyplot(fig);plt.close(fig)
        st.caption('Autocorrelation estimates pitch only in frames with sufficient periodicity. Noise, music and octave errors may affect the estimates. Pitch is descriptive, not a fake-audio rule.')
        fig,ax=plt.subplots(figsize=(10,2.8));v=max(float(np.abs(e['saliency']).max()),1e-10);im=ax.imshow(e['saliency'].T,aspect='auto',origin='lower',extent=(0,s,.5,20.5),cmap='coolwarm',vmin=-v,vmax=v);ax.set(xlabel='Seconds in window',ylabel='MFCC coefficient',title='Local gradient × input attribution');fig.colorbar(im,ax=ax);fig.tight_layout();st.pyplot(fig);plt.close(fig)
        st.caption('Red: local positive contribution toward the synthetic score relative to standardized zero. Blue: negative contribution. This is a local sensitivity approximation, not a causal explanation.')
        order=np.argsort(np.abs(e['delta']))[::-1];ad=pd.DataFrame({'MFCC coefficient':order+1,'Original minus ablated score (percentage points)':100*e['delta'][order]});st.dataframe(ad.head(5),hide_index=True,use_container_width=True)
        top=int(order[0]);delta=float(e['delta'][top]);description=f"{NAMES[KEYS.index(key)]}, window {r['windows'][wi]['start']:.0f}-{r['windows'][wi]['end']:.0f}s: replacing coefficient {top+1} with its training mean changed the synthetic score from {e['score']:.1%} to {e['score']-delta:.1%} (original minus ablated: {100*delta:+.2f} percentage points). This is a model sensitivity test, not evidence of a specific synthesis artifact."
        st.write(description);st.caption(f"Peak amplitude: {r['peak']:.3f}; near-full-scale samples: {r['clipping_pct']:.3f}%. These are descriptive quality indicators.")
        st.download_button('Download investigation PDF',pdf_report(r,mode,a['digest'],description),'voiceguard_investigation.pdf','application/pdf');st.download_button('Download window scores CSV',df.to_csv(index=False),'voiceguard_windows.csv','text/csv')
with tab3:
    p=ROOT/'reports'/f'{mode}_metrics.json';results=json.loads(p.read_text()) if p.exists() else []
    if not results:st.info('Train models to create a performance report.')
    else:
        st.subheader('Measured held-out test results')
        rows=[{'Model':r['name'],'Seconds':r['seconds'],'Train':r['counts']['train'],'Validation':r['counts']['validation'],'Test':r['counts']['test'],**{k.title():round(r['metrics'][k]*100,2) for k in ['accuracy','precision','recall','f1','auc']}} for r in results];df=pd.DataFrame(rows);st.dataframe(df,hide_index=True,use_container_width=True)
        st.caption('Metrics shown as percentages. Fake is the positive class. Small test sets produce unstable estimates. Models are not selected using test accuracy.')
        chart=df.pivot(index='Model',columns='Seconds',values='Accuracy');chart.columns=[f'{c} sec' for c in chart.columns];st.bar_chart(chart)
        idx=st.selectbox('Inspect experiment',range(len(results)),format_func=lambda i:f"{results[i]['name']} | {results[i]['seconds']} seconds")
        r=results[idx];hist=pd.DataFrame(r['history']).set_index('epoch');a,b=st.columns(2);a.markdown('Training & validation accuracy');a.line_chart(hist[['train_accuracy','val_accuracy']]);b.markdown('Training & validation loss');b.line_chart(hist[['train_loss','val_loss']]);st.markdown('Confusion matrix (rows = actual, columns = predicted)');st.dataframe(pd.DataFrame(r['metrics']['confusion_matrix'],index=['Actual real','Actual fake'],columns=['Predicted real','Predicted fake']),use_container_width=True)
        st.download_button('Download measured metrics CSV',df.to_csv(index=False),'metrics.csv','text/csv')
    audit_path=ROOT/'reports'/f'{mode}_robustness.json'
    if audit_path.exists():
        st.subheader('Controlled robustness audit')
        audit=pd.DataFrame(json.loads(audit_path.read_text()));a=audit
        individual=a[a['model']!='Unanimous screening'].copy();individual['Accuracy (%)']=(100*individual['accuracy']).round(2)
        st.dataframe(individual[['seconds','condition','model','test_count','Accuracy (%)']],hide_index=True,use_container_width=True)
        consensus=a[a['model']=='Unanimous screening'].copy();consensus['Accepted accuracy (%)']=(100*consensus['accuracy']).round(2);consensus['Coverage (%)']=(100*consensus['coverage']).round(2)
        st.dataframe(consensus[['seconds','condition','test_count','accepted_count','Coverage (%)','Accepted accuracy (%)']],hide_index=True,use_container_width=True)
        st.caption('Same reconstructed held-out TTS split, with deterministic noise and telephone-like bandpass. Augmented results are development comparisons on the previously used test set, not fresh independent validation. Accepted accuracy excludes inconclusive cases; coverage gives the fraction accepted.')
    if mode=='tts_augmented':st.info('Augmented mode uses the same 114 original 5-second training clips plus 228 noise/bandwidth views. These are not additional independent recordings.')
    st.subheader('Reference paper: reported Urdu accuracy (%)')
    st.dataframe(pd.DataFrame({'Model':NAMES,'5 s':[97.78,98.89,70,92.20],'10 s':[98.89,92.22,83.33,98.89],'15 s':[98.33,93.33,77.78,93.33]}),hide_index=True,use_container_width=True)
    st.caption('Reference only. Different dataset and fake generator, so these are not directly comparable performance claims.')
with tab4:
    st.subheader('From speech to classification')
    st.markdown('1. Record or load Punjabi audio.\n2. Resample to mono 16 kHz, normalize volume and reduce the spectral noise floor.\n3. Create 5, 10 or 15 second windows; extract 20 MFCC coefficients every 10 ms.\n4. Pass the feature sequence into a deep neural network.\n5. Apply sigmoid to the output and display the experimental classification.')
    st.table(pd.DataFrame({'Model':NAMES,'Role':['Learn sequential speech patterns using RNN and LSTM (8 units each)','Find local patterns, then weight important frames with attention','Learn temporal patterns through dilated causal convolutions and residual connections','Find local patterns with CNN, then process sequence with RNN (8 units)']}))
    st.markdown('**Training:** Adam, binary cross-entropy, 20 epochs by default, dropout 0.2 (5 s) or 0.3 (10/15 s). Approximate 70/15/15 group split. Group sizes and class balancing affect exact counts. No audio from the same source recording is intentionally shared within an experiment. Distinct speakers across recordings are not guaranteed.')
    st.markdown('**Cybersecurity context:** Voice spoofing detection is useful for fraud triage, identity impersonation and audio evidence review. A model result is not proof of authenticity. Verify suspicious recordings independently.')
    st.markdown('**Augmented extension:** The 5-second model family was retrained for 20 epochs using noise and telephone-bandwidth transformations of training clips only. It is a separate extension, not a setting reported in the paper.')
    st.markdown('**Reference:** Ahmad et al., IEEE Access, 2025, DOI: 10.1109/ACCESS.2025.3571293. See README for differences and replication requirements.')

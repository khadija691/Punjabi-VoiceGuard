# V2 update

Read **START_HERE.md** first for the new interface, augmented training, robustness results and launch instructions. The original documentation below describes V1 and remains useful for research-methodology details.

# Punjabi VoiceGuard

A beginner-friendly Machine Learning and Cybersecurity semester project. It adapts the four architectures from Ahmad et al., *Deepfake Audio Detection for Urdu Language Using Deep Neural Networks* (IEEE Access, 2025, DOI: 10.1109/ACCESS.2025.3571293) to Western Punjabi genuine speech.

## Read this first

**The supplied archive contains genuine Pakistani Punjabi speech only.** It has 103 clips from 65 recording groups, not 103 verified distinct speakers. There is no labelled fake audio or RVC model. The included trained models are an experimental genuine-versus-eSpeak TTS baseline, not an exact replication of the Urdu experiment. The eSpeak Punjabi voice uses Gurmukhi input and its Pakistani accent is unverified; it is low-fidelity and much easier to distinguish than modern voice conversion. Its measured results must not be presented as realistic deepfake accuracy. We did not clone the licensed speakers, reuse their transcripts for generation, or redistribute their recordings. The included synthetic demo is independent of the training prompts. The classifier is not a language identifier, speaker verifier, or forensic authenticity certificate.

## 1. Start on Windows (no API key)

1. Extract the project ZIP, e.g. to `D:\PunjabiDeepfake`.
2. Open the extracted folder in VS Code. Ensure Python 3.11, 3.12 or 3.13 (64-bit) is installed. Use your existing Python 3.13 if supported by the dependencies.
3. Double-click `setup.bat`. This creates an isolated `.venv` and installs dependencies. Internet is needed for package installation only. PyTorch is the largest package.
4. Double-click `run.bat`. Streamlit opens in your browser (typically http://localhost:8501).
5. Choose the 5-second model for a fast demo. Allow microphone permission when prompted. Speak naturally for at least 5 seconds, stop recording, then press Analyze audio.
6. Select Upload audio to analyze a WAV (preferred), FLAC, OGG or MP3. Alternatively choose Synthetic demo and analyze the included original TTS recording. Use an audio clip from your own downloaded dataset for a real example, preferably a held-out recording if evaluating rather than demonstrating.
7. Open Model evaluation for the actual metrics, training curves, confusion matrices and downloadable CSV. Research methodology explains the processing and architectures.

PowerShell alternative (no environment activation needed):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If PyTorch installs a large GPU package, install the CPU build first using the official PyTorch CPU wheel index:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Retrain the baseline yourself

The dataset is not included in this ZIP due to its licence. Place your original `1795193749239-punjabi-asr-sample.tar(1).gz` in the project folder. Read the accompanying licence first. Extract it locally:

```powershell
.\.venv\Scripts\python.exe prepare.py "1795193749239-punjabi-asr-sample.tar(1).gz"
```

Install eSpeak NG for Windows from its official releases (https://github.com/espeak-ng/espeak-ng/releases). Make sure the installed executable is in PATH or use `--exe "C:\path\to\espeak-ng.exe"`. The bundled trained models do not require eSpeak to run.

```powershell
.\.venv\Scripts\python.exe synthesize.py --count 120
.\.venv\Scripts\python.exe train.py --mode tts
```

For a shorter training experiment:

```powershell
.\.venv\Scripts\python.exe train.py --mode tts --seconds 5 --models rnn_lstm
```

Run the full command for all four models and three durations. Each experiment uses the same 20 epochs, Adam optimizer (learning rate 0.001), batch size 32, binary cross-entropy and duration-dependent dropout. Model weights and measured test metrics are saved automatically. Exact numerical results may vary by software version or TTS engine. The provided models were trained with eSpeak (not eSpeak NG) on Linux CPU.

## 3. Paper-faithful RVC experiment (required for actual replication)

The reference paper generated voice-converted fake clips with Retrieval-based Voice Conversion (RVC). The supplied dataset does not contain those fake clips or consent to clone individual speakers. The licence restricts redistribution and reconstruction and prohibits identification. Do not use it to clone the people in it. Use only audio you are authorized to use.

- Collect independent Western Punjabi recordings from consenting group members/volunteers. Obtain explicit permission for voice conversion and for research use. Record at least 15 seconds per clip, preferably more, with multiple recording sessions and speakers.
- With instructor-approved RVC tooling, generate converted speech using only authorized source and target voices. Keep the original and converted version linked under a common anonymous provenance group. Record the generator version and settings. Prefer many independent groups and avoid sharing source or target speakers across splits. Where identities are known and consented, group by speaker/connected source-target groups, not individual clips. If this collapses groups, obtain more independent speakers. No external RVC system or generated RVC examples are bundled.
- Save genuine WAVs in `data/real` and converted WAVs in `data/fake`. Copy `data/rvc_manifest_example.csv` to `data/rvc_manifest.csv`. Replace the illustrative rows with your actual relative paths, label (`real` or `fake`) and group. At least seven independent groups are required by the code; substantially more are needed for meaningful testing. Every fake group must have a real group, and each split must contain both classes.
- Optionally add the original licensed Punjabi real clips (local training only) using `--include-licensed-real`. Do not include them if this conflicts with your licence or institutional requirements. The additional real samples are grouped by recording; speaker independence across recordings is not guaranteed.

```powershell
.\.venv\Scripts\python.exe train.py --mode rvc --manifest data/rvc_manifest.csv --include-licensed-real
```

If you did not extract the licensed dataset locally, omit `--include-licensed-real`. Once models are trained, restart Streamlit and choose RVC experiment. Results remain separate from the baseline. This is the path toward reproducing the paper's fake-generation method, not an already completed RVC experiment. For a more rigorous evaluation, match recording conditions and durations, use multiple conversion methods, and reserve independent live microphone recordings and unseen generators for testing.

## 4. Implementation map

| Paper component | This project |
|---|---|
| URFV Urdu dataset | Western Punjabi ASR genuine clips + independent TTS controls; RVC import path |
| 5, 10 and 15 seconds | Same fixed durations, only sufficiently long audio, no padding shortcut |
| 20 MFCC coefficients | Same count, 10 ms hop, 500/1000/1500 frames |
| Volume/noise processing | Peak normalization and mild spectral noise-floor reduction |
| 70/15/15 | Approximate recording-group split, balanced within each split; exact counts vary |
| RNN + LSTM | 8 simple RNN units, 8 LSTM units |
| CNN + Attention | 64/128 filters, learned temporal attention pooling |
| TCN | 64 filters, kernel 3, four residual causal dilated blocks |
| CNN + RNN | 64/128 filters, simple RNN with 8 units |
| Adam, binary cross entropy | Same optimizer/loss, sigmoid at inference (BCEWithLogitsLoss during training) |
| Dropout | 0.2 for 5 s, 0.3 for 10/15 s |
| Epochs | 20 by default for all four, following methodology text rather than inconsistent plot epoch counts |
| Metrics | Accuracy, precision, recall, F1, confusion matrix; ROC-AUC added |
| Interface | Streamlit microphone, upload, independent TTS example, waveform and MFCC display |

The paper does not disclose all exact implementation settings. Sample rate (16 kHz), 25 ms frame, 40 mel filters, convolution kernel size 3 and pooling size 4, attention scoring, TCN dilation sequence 1/2/4/8, optimizer learning rate, batch size, standardization and random seed are documented implementation choices, not claims about the authors' code. Some reported paper confusion matrices and epoch counts disagree with the prose; the interface reproduces only reported accuracy as reference. Our metrics are calculated independently. The paper's source clips were randomly split, while we use grouped splits to reduce recording leakage. The existing archive ASR splits are recombined and regrouped for the 70/15/15 target; the per-duration experiments are separate, not a single shared split across durations.

## 5. Files to understand for viva

- `audio.py`: loads speech and converts it into 20 MFCC values per frame.
- `networks.py`: defines the four compact PyTorch models.
- `train.py`: loads local datasets, splits groups, balances classes, trains and evaluates.
- `predict.py`: loads trained weights and classifies new audio.
- `app.py`: user interface and visualization.
- `prepare.py`: extracts your original local archive.
- `synthesize.py`: independent TTS controls, not RVC.
- `reports/tts_metrics.json`: measured test metrics and epoch history.
- `models/tts/`: actual trained model checkpoints.
- `demo/`: independently generated synthetic example; no licensed original audio.
- `VIVA_GUIDE.md`: short study guide.

## 6. Honest evaluation

The archive has 82 clips at least 5 seconds long, 48 at least 10 seconds long, and 14 at least 15 seconds long before decoding checks. Each eligible clip contributes one training candidate per duration (the first window). Real and fake examples are balanced separately within the group splits. This small dataset limits reliability, especially for 15 seconds. Grouping by recording does not guarantee distinct people across recordings; independent synthetic prompt combinations also share an engine and template vocabulary. A model could learn source recording, TTS engine, accent, microphone or background noise instead of manipulation artifacts. Test accuracy is therefore only an estimate on this narrow baseline. The supplied demonstration uses a raw sigmoid score; 0.4–0.6 is an illustrative inconclusive range, not a calibrated threshold. Evaluation uses a 0.5 threshold. For long audio the app averages up to twelve complete windows and ignores the remainder. No language identification or proof of manipulation is provided.

## 7. GitHub / Streamlit deployment

Do not upload the original archive, extracted files, transcripts, recordings, or derived data that reveal original audio. `.gitignore` excludes the local data directory and archives. Review the licence before sharing trained outputs; it permits distribution only when the licensed data cannot be disclosed or readily reconstructed. The baseline checkpoints are small discriminative classifiers, not speech generators. Review your institution's policies and model privacy before public distribution. Public Streamlit hosting is optional: create a repository containing the project code, dependencies, allowed synthetic example and approved weights, then deploy `app.py` from Streamlit Community Cloud. No API key required. Microphone use requires browser permission and secure context (localhost or HTTPS). Uploaded recordings are processed in app memory; on a hosted instance they are sent to the hosting server, so keep personal/sensitive speech local.

Dataset attribution: Mozilla Data Collective, Western Punjabi Speech Recognition Dataset (`punjabi-asr` sample), MDC Data Licence Agreement 1.0. Source: user-supplied archive. No source audio or metadata is distributed here.

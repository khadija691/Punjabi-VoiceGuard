# Punjabi VoiceGuard V2

## Run on Windows
1. Extract this ZIP into a NEW folder, for example D:\PunjabiVoiceGuardV2. Do not overwrite your previous project.
2. Open the inner PunjabiDeepfake folder in VS Code. Open PowerShell in that folder.
3. Run `py -m venv .venv`, then run the following commands:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Alternatively run setup.bat once and run.bat afterwards. No API key and no training required for the included models. Default: Augmented TTS baseline (5 s). Original TTS baseline retains 5, 10, 15 second models.

## Demonstration
- Live detection: record your own Punjabi speech for 5-10 seconds, or upload an authorized WAV. Click Analyze with all four models.
- Investigation: see four scores, window decisions, spectrogram, pitch, MFCC and gradient attribution. Select a window and model to see the actual score change from replacing a coefficient with its training mean. Export PDF/CSV.
- Try Synthetic demo: the supplied eSpeak recording is labelled by its known origin. It is not a voice clone. In the tested augmented 5-second mode, the demo received a likely synthetic verdict. Live microphone results vary.
- Performance: inspect actual accuracy, precision, recall, F1, confusion matrices and the new controlled robustness tables. Dashboard retains recent session results only. It does not save audio files.

## What is new
16 checkpoints: 12 original models and 4 newly trained 5-second augmented models. Each augmented model ran 20 epochs with Adam and binary cross entropy. Training contains 114 original clips and 228 transformed training views. The validation and test groups are unchanged (28 and 22 clips). No test clip is added to training. Augmentation uses 10-25 dB noise and a 300-3400 Hz bandpass. The original paper did not prescribe this augmentation; it is an extension. The audit uses the same reconstructed test split and transformations, so it is a development comparison rather than a new independent benchmark. No RVC evaluation is claimed.

The app uses a conservative decision: all four models must fall in the same class band within each scored window. If any model disagrees, the window is inconclusive. A recording with both unanimously real and unanimously synthetic windows is labelled mixed. Unprocessed tails and skipped windows are reported. Thresholds 0.4/0.6 are heuristic. Accuracy in the research evaluation uses 0.5. Unanimous accepted accuracy excludes rejected cases; coverage reports the accepted fraction.

Attribution is a local gradient-times-input approximation and a single-coefficient ablation against the training mean. It does not prove a specific voice artifact. Pitch and spectrogram are descriptive.

## RVC research experiment (outstanding)
The paper used RVC-generated fake speech. The uploaded archive contains genuine speech only. The licence prohibits redistribution and reidentification; do not clone dataset speakers. Collect recordings from consenting adult group members or other consenting volunteers, with explicit permission for voice conversion and research, and keep the audio private. Obtain converted clips from a permitted RVC workflow using consented voices. Keep all clips connected to the same source or target speaker in one split group, including the originals and their converted versions. Avoid reusing target speakers across split groups. Use at least seven independent groups; more independent groups are strongly preferred. Collect at least 15 seconds of clear speech per clip if testing all durations. Place original and converted audio locally and fill data/rvc_manifest.csv using the example. Each group must contain original and converted speech. Include only recordings with appropriate rights. Do not create voice clones from the uploaded archive.

```powershell
.\.venv\Scripts\python.exe train.py --mode rvc --manifest data/rvc_manifest.csv --seconds 5 10 15
```

If you have lawful access to the original archive and want to include its genuine samples as additional negatives, extract it locally with prepare.py; optionally add `--include-licensed-real --dataset data/source/punjabi-asr-sample`. Never publish the raw archive or consented recordings. The existing trainer supports local manifest import; RVC software and converted clips are not bundled. Once all four models of a duration are trained, the RVC experiment will appear in the app. See README.md for the original methodology and VIVA_GUIDE.md for the original study guide.

## Repeat the augmentation experiment
Extract your archive locally and generate the independent synthetic controls with synthesize.py (requires eSpeak). The original README gives commands. Then run:

```powershell
.\.venv\Scripts\python.exe train.py --mode tts_augmented --seconds 5
.\.venv\Scripts\python.exe audit.py --mode tts_augmented --seconds 5 --dataset data/source/punjabi-asr-sample --fake-dir data/fake_tts
```

Do not label the results as verified detection of Pakistani Punjabi voice clones. The fake controls are eSpeak Punjabi (accent not validated). The original test sets are small. Independent speaker-disjoint evaluation on realistic RVC speech is still necessary.

## Verification
All 16 saved checkpoints, multi-model inference, attribution shapes/finite values, pitch estimator on a known tone, short-audio rejection and PDF byte generation tested with tests/test_v2.py. A sample PDF was generated and visually inspected. Streamlit was unavailable in the execution environment, so browser and microphone integration have not been tested end to end. Run locally to verify these features.

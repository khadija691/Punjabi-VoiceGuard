# V2 viva additions

- Why compare all four models? Agreement is a screening rule; disagreement triggers an inconclusive result. It is not proof.
- Why add noise and bandwidth augmentation? Original clean accuracy fell substantially under channel changes. Training with transformed clips improved this controlled test. Only the training split is augmented.
- What is feature ablation? Replace one standardized MFCC coefficient with zero (its training mean) and measure the score difference. This reveals sensitivity, not a causal explanation.
- What is coverage? The fraction of test clips where all four models agree beyond the decision bands. Accepted accuracy only measures those clips.
- What remains? Independent realistic, consented RVC fake samples are needed. The paper used RVC; this baseline uses eSpeak.

# Viva guide: Punjabi VoiceGuard

## What are we solving?
AI-generated speech is used for voice impersonation, fraud and misinformation. Our project explores whether deep learning distinguishes recorded Western Punjabi speech from machine-generated speech. The paper studied Urdu; we use Punjabi. The included demonstration is a TTS baseline because the given dataset has no RVC labels. Do not claim the original paper's accuracy or that our models detect every deepfake.

## How does the system work?
Audio input → resample/normalize → fixed-duration window → MFCC feature matrix → trained model → sigmoid score → likely real, likely fake, or inconclusive. At 5 seconds we obtain 500 time frames, each with 20 features. A feature matrix is a numerical representation of speech patterns, not a transcript. The model learns from labelled examples and does not translate Punjabi.

## Four models in simple words
- RNN (Recurrent Neural Network) reads a sequence of frames in time order. LSTM (Long Short-Term Memory) learns which past information to retain. Together they analyze changes in speech over time.
- CNN (Convolutional Neural Network) looks for local patterns. Attention assigns learned weights to important parts of the sequence.
- TCN (Temporal Convolutional Network) applies causal, dilated convolutions with residual connections to look across time.
- CNN + RNN first extracts local patterns with convolutions, then processes their time sequence with a recurrent layer.

## Why MFCC?
Mel-Frequency Cepstral Coefficients describe the spectral envelope of sound on a frequency scale inspired by human hearing. Real and synthetic audio may differ in spectral and temporal patterns. MFCC features do not guarantee a distinction for every generator.

## How was the model trained?
Each real clip long enough for the chosen duration supplies one window. The genuine recordings are grouped by source recording, and synthetic prompts by generated file. The split targets 70/15/15 at group level. Each split contains equal class counts. Standardization is fitted on training data only. Adam updates model weights to reduce binary cross-entropy. Validation shows learning behavior; the test split is held out for evaluation. Fake is label 1 and real is label 0.

## Metrics
- Accuracy = correct predictions / all predictions.
- Precision = correctly detected fake / all predicted fake.
- Recall = correctly detected fake / all actual fake.
- F1 = harmonic mean of precision and recall.
- Confusion matrix: rows actual, columns predicted. Top-left true real; top-right false alarm; bottom-left missed fake; bottom-right detected fake.
- ROC-AUC measures ranking ability across thresholds.

## Live demonstration plan
1. Start the app. Explain that 5 seconds is the practical demo choice due to more available genuine clips.
2. Record at least 5 seconds of natural Punjabi speech and analyze. The output is an estimate; do not guarantee a particular result.
3. Analyze the independent included synthetic speech. Explain why simple TTS is easier than realistic voice clones.
4. Upload a locally available genuine or authorized fake file. Compare waveform and MFCC display. These graphs illustrate audio features, not proof of authenticity.
5. Open Model evaluation and show the actual held-out metrics and confusion matrix. Explain the small test sets and source bias. Show the reference Urdu results as a separate table.
6. Explain the RVC experiment path and what labelled converted recordings are needed to reproduce the original study.

## Common questions
**Why not use only 30 clips?** The small dataset benefits from more diverse examples. We use all eligible real recordings and balance the fake class, while keeping independent groups separate.

**Why three durations?** The paper compares performance across clip lengths. Longer clips contain more context, but fewer provided clips are long enough, so the 15-second estimate is less reliable.

**Is the score a probability?** It is the sigmoid output, not a calibrated probability. It is a model score only.

**Is 100% test accuracy proof?** No. With few clips and a simple TTS generator the model may recognize the generator or recording environment. It does not prove generalization to other speakers or sophisticated attacks.

**Is this exactly the Urdu paper?** It implements all four architectural families, durations, MFCC count and key training parameters. The current fake class differs: eSpeak controls versus RVC. Exact reproduction needs consented labelled RVC clips and full settings not specified in the paper.

# Voice-Cloning_TL

A voice cloning and speech synthesis studio: audio analysis with librosa, zero-shot cloning
with Coqui XTTS-v2, and a Gradio web app with spectrogram comparison.

## Week 1: Audio basics

**Implemented**
- `audio_analysis/analyze.py`: loads a `.wav`, plots the waveform, FFT and Mel-spectrogram,
  and compares two voices (median pitch and spectral centroid). Pitch is measured with
  `librosa.pyin` on voiced frames only.

**Libraries:** librosa, matplotlib, NumPy, soundfile

**How to run**

    pip install -r requirements.txt
    python audio_analysis/analyze.py --demo
    python audio_analysis/analyze.py --audio path/to/any_clip.wav
    python audio_analysis/analyze.py --compare clip_a.wav clip_b.wav

**Results**
- `docs/Analysis.png`: waveform, FFT and Mel-spectrogram of one speaker (clip `5703-47212-0000`,
  LibriSpeech example audio bundled with librosa). The FFT peak near 80 Hz is the speaker's
  pitch, with a second peak near 160 Hz (its first overtone).
- `docs/Voice_comparison.png`: Mel-spectrograms of two different speakers side by side.
  The second speaker's harmonic stripes are spaced further apart.

All plots come from librosa's example speech.

**Learnings:** a waveform shows loudness over time, the FFT shows which frequencies are
present, and a Mel-spectrogram shows how those frequencies change over time on a scale close
to human hearing. Pitch and timbre differ visibly between two voices.

## Voice cloning studio 

Run on a GPU, for example in Google Colab: open `notebooks/voice_cloning.ipynb` and run
the cells. The last cell starts the web studio. To run it yourself:

    pip install -r requirements.txt
    python app.py

In the studio you record or upload a 5-10 s sample, type text, choose a language and
generate speech. The sample is cleaned with `noisereduce` first. The original and generated
audio are shown as waveforms and Mel-spectrograms side by side.

**Files**
- `studio/clone.py`: loads XTTS-v2, checks inputs, generates speech
- `app.py`: Gradio web app
- `notebooks/voice_cloning.ipynb`: Colab notebook

**Model:** Coqui XTTS-v2, a zero-shot model. It turns the reference clip into a speaker
embedding and generates the text in that voice without any training.


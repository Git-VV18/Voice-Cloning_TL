# Voice-Cloning_TL

## Week 1: Audio basics

**Implemented**
- `audio_analysis/analyze.py`: loads a `.wav`, plots the waveform, FFT and Mel-spectrogram,
  and compares two voices (median pitch and spectral centroid)

**Libraries:** librosa, matplotlib, NumPy, soundfile

**How to run**

    pip install -r requirements.txt
    python audio_analysis/analyze.py --demo
    python audio_analysis/analyze.py --audio samples/me.wav
    python audio_analysis/analyze.py --compare samples/me.wav samples/friend.wav

**Learnings:** a waveform shows loudness over time, the FFT shows which frequencies are
present, and a Mel-spectrogram shows how those frequencies change over time on a scale close
to human hearing. Pitch and timbre differ visibly between two voices.

**Results:** see `docs/` for the plots.

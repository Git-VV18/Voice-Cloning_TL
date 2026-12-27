"""Mark generated audio with an audible double beep and a metadata comment."""
import numpy as np
import soundfile as sf

NOTICE = "AI-generated synthetic speech"


def watermark(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    t = np.arange(int(sr * 0.12)) / sr
    beep = 0.2 * np.sin(2 * np.pi * 1000 * t)
    gap = np.zeros_like(beep)
    intro = np.concatenate([beep, gap, beep, gap]).astype("float32")
    out = np.concatenate([np.repeat(intro[:, None], y.shape[1], axis=1), y])
    with sf.SoundFile(path, "w", sr, y.shape[1], subtype="PCM_16") as f:
        f.comment = NOTICE
        f.write(out)
    return path

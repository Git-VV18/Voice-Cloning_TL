"""Fetch a few CMU ARCTIC sentences and build a short reference clip per speaker.

usage: python tools/get_arctic_samples.py bdl slt
Streams each speaker's archive (about 100 MB), keeps the first three sentences, and
writes them to samples/arctic/ plus one joined reference clip of about 8 s.
"""
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

URL = "http://festvox.org/cmu_arctic/packed/cmu_us_{}_arctic.tar.bz2"
WANTED = ["arctic_a0001.wav", "arctic_a0002.wav", "arctic_a0003.wav"]
OUT = Path("samples/arctic")


def fetch(speaker):
    OUT.mkdir(parents=True, exist_ok=True)
    saved = []
    with urllib.request.urlopen(URL.format(speaker), timeout=60) as resp:
        with tarfile.open(fileobj=resp, mode="r|bz2") as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and "/wav/" in member.name and name in WANTED:
                    path = OUT / f"{speaker}_{name}"
                    path.write_bytes(tar.extractfile(member).read())
                    saved.append(path)
                    if len(saved) == len(WANTED):
                        break
    if not saved:
        raise SystemExit(f"No audio found for speaker {speaker}")
    return sorted(saved)


def join(clips, out_path):
    parts = []
    for p in clips:
        y, sr = sf.read(p)
        parts += [y, np.zeros(int(0.3 * sr))]  # short pause between sentences
    sf.write(out_path, np.concatenate(parts), sr)
    print("Wrote", out_path)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["bdl", "slt"]:
        join(fetch(s), OUT / f"{s}_reference.wav")

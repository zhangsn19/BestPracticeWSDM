"""Decode local 16 kHz mono signed 16-bit PCM with pywhispercpp in an optional environment."""

import json
import sys
from pathlib import Path

import numpy as np
from pywhispercpp.model import Model


def segments(model_file, pcm):
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if not len(samples) or not np.any(samples):
        return []
    model = Model(
        str(model_file.resolve(strict=True)),
        context_params={"use_gpu": False},
        n_threads=2,
        language="auto",
        translate=False,
        print_progress=False,
        print_realtime=False,
        print_timestamps=False,
        print_special=False,
        redirect_whispercpp_logs_to=None,
    )
    return [
        {"from_seconds": s.t0 / 100, "to_seconds": s.t1 / 100, "text": s.text.strip()}
        for s in model.transcribe(samples)
        if s.text.strip()
    ]


if __name__ == "__main__":
    print(
        json.dumps(
            segments(Path(sys.argv[1]), sys.stdin.buffer.read()), ensure_ascii=False
        )
    )

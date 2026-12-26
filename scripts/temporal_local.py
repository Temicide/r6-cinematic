"""Small, local temporal models. Read only the reviewed ONNX bytes and never download on use."""

from pathlib import Path
import hashlib

import cv2
import numpy as np


class Temporal:
    def __init__(self, file, checksum, input_shape, output):
        path = Path(file)
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 10 * 1024 * 1024:
            raise ValueError(f"Missing trusted temporal model {path.name}")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != checksum:
            raise ValueError(f"Unexpected model revision for {path.name}")
        self.input = input_shape
        self.out = output
        self.hash = checksum
        try:
            self.net = cv2.dnn.readNetFromONNX(np.frombuffer(blob, np.uint8))
        except cv2.error as exc:
            raise ValueError("OpenCV cannot read this temporal model") from exc

    def run(self, x):
        if not len(x) or x.shape[1:] != self.input or not np.isfinite(x).all():
            raise ValueError("Invalid reference window")
        chunks = []
        for start in range(0, len(x), 64):
            h = np.ascontiguousarray(x[start : start + 64], np.float32)
            try:
                self.net.setInput(h)
                raw = self.net.forward()
            except cv2.error as exc:
                raise ValueError("Temporal inference failed") from exc
            if raw.shape != (len(h), self.input[0], self.out) or not np.isfinite(raw).all():
                raise ValueError("Invalid temporal prediction")
            chunks.append(raw)
        return np.concatenate(chunks)


def probability(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -25.0, 25.0)))

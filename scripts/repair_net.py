"""M12 can suggest a change. Only measured playback may accept one."""

from pathlib import Path
from repair_features import input_windows, WINDOW, WIDTH
from temporal_local import Temporal, probability

MODEL = Path(__file__).resolve().parents[1] / "assets" / "repair.onnx"
SHA = "a8c3e4321f3bbc570f6f0f5cb98b74bd435fb9baf900df3d837174cea72fe3d8"


class Reader(Temporal):
    threshold = 0.995

    def __init__(self, file=MODEL):
        super().__init__(file, SHA, (WINDOW, WIDTH), 13)

    def __call__(self, b):
        result = self.run(input_windows(b))[:, WINDOW // 2]
        q = result.reshape(4, b.count, -1).transpose(1, 0, 2)
        return probability(q[:, :, 3]), q[:, :, :2] * b.height[:, None, None]

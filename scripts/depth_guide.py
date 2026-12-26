"""Optional independent RTMW3D projections for visual comparison, never an approval signal."""

import cv2
import numpy as np
from install_rtmw import DEPTH, available
from motion_evidence import ENDS, JOINTS, shots
from played_arc import length
from wholebody import patch

# COCO-WholeBody indices. Average the metacarpals for approximate palms.
MAP = (
    (11, 12),
    (5, 6),
    (3, 4),
    (6,),
    (8,),
    (10,),
    (5,),
    (7,),
    (9,),
    (12,),
    (14,),
    (16,),
    (11,),
    (13,),
    (15,),
    (20, 21),
    (17, 18),
    (22,),
    (19,),
    (117, 121, 125, 129),
    (96, 100, 104, 108),
)


def session():
    file = available(DEPTH)
    if not file:
        raise ValueError(
            "Install onnxruntime and the verified guide with install_rtmw.py --depth --download"
        )
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    net = ort.InferenceSession(str(file), sess_options=options, providers=["CPUExecutionProvider"])
    if net.get_inputs()[0].shape != [1, 3, 384, 288] or [q.shape for q in net.get_outputs()] != [
        [1, 133, 576],
        [1, 133, 768],
        [1, 133, 576],
    ]:
        raise ValueError("Expected 133 XYZ distributions from RTMW3D-x")
    return net


def detect(net, image, region):
    """Keep all 133 maxima and peak strengths for an independent diagnostic."""
    if (
        image is None
        or not np.isfinite(region).all()
        or len(region) != 4
        or not (region[2] > region[0] and region[3] > region[1])
    ):
        raise ValueError("A 3D guide needs a readable source frame and a non-empty actor rectangle")
    # This model was trained with RGB normalization. The input from cv2 is BGR.
    x, (origin, extent, size) = patch(image[:, :, ::-1], region)
    outputs = net.run(None, {net.get_inputs()[0].name: x[None]})
    if not all(np.isfinite(v).all() for v in outputs):
        raise ValueError("Nonfinite 3D guide output")
    xx, yy, zz = [v[0] for v in outputs]
    bins = np.stack([xx.argmax(1), yy.argmax(1)], axis=1)
    points = ((bins / [576, 768] - 0.5) * extent + origin) / size
    return np.c_[points, zz.argmax(1), xx.max(1), yy.max(1), zz.max(1)]


def unpack(raw, info, b, uv, seen):
    if raw.shape != (b.count, 133, 6):
        raise ValueError("Expected one RTMW3D result per source tick")
    q = np.full((b.count, len(JOINTS), 3), np.nan)
    score = np.full((b.count, len(JOINTS)), np.nan)
    canvas = np.array(info.get("canvas", [1.0, 1.0]))
    for j, ids in enumerate(MAP):
        values = raw[:, ids]
        xy = (values[:, :, :2] - 0.5) * [b.refs.aspect, -1.0] * canvas
        p = np.minimum(values[:, :, 3], values[:, :, 4])
        d = values[:, :, 5]
        ok = np.isfinite(values).all(-1) & (p > 0.11) & (d > 0.012)
        w = np.where(ok, p, 0.0)
        total = w.sum(1)
        total[total < 1.0e-5] = np.nan
        q[:, j, :2] = (np.where(ok[..., None], xy, 0.0) * w[..., None]).sum(1) / total[:, None]
        q[:, j, 2] = (np.where(ok, values[:, :, 2], 0.0) * w).sum(1) / total
        score[:, j] = np.where(total > 0, total / np.maximum(ok.sum(1), 1), np.nan)
    # Reject a second person's torso. Keep a disagreeing wrist for the animator
    # even when the numerical solver would normally prefer the original track.
    spine = length(uv[:, 1] - uv[:, 0])
    step = length(q[:, :2, :2] - uv[:, :2])
    failed = (
        (~seen[:, :2].all(1))
        | ~np.isfinite(step).all(1)
        | (step.max(1) > 0.82 * np.maximum(spine, 0.07))
    )
    q[failed] = np.nan
    score[failed] = np.nan
    # The network predicts depth from the hips, positive away from the lens.
    # Estimate the scale per shot using a nominal 0.52 m shoulder-to-hip length.
    # This quantity is only a guide. It cannot recover world scale from one camera.
    proposal = q[:, :, :2].copy()
    q -= q[:, :1].copy()
    for a, e in shots(b.refs.cut):
        use = spine[a:e][~failed[a:e]]
        if len(use):
            q[a:e, :, 2] *= -(2.1744869 / 288.0) * (np.median(use) / 0.52)
    # High 2D scores are detector responses, not calibrated probabilities.
    return q, proposal.copy(), proposal, score[:, ENDS], np.full((b.count, 2), np.nan)


class Reader:
    def __init__(self, folder, box=None, net=None):
        self.folder = folder
        self.box = box
        self.network = net
        self.raw = None
        self.regions = None

    def __call__(self, info, b, uv, seen):
        net = self.network if self.network is not None else session()
        self.raw = np.full((b.count, 133, 6), np.nan)
        self.regions = np.full((b.count, 4), np.nan)
        for key, d in info["frames"].items():
            i = int(key) - 1
            if b.refs.r6[i] or d["method"] != "2d" or d.get("roll", 0):
                continue
            region = d.get("focus") or self.box or info.get("region", [0.0, 0.0, 1.0, 1.0])
            path = self.folder / "ref" / f"{i + 1:04d}.jpg"
            if not path.is_file() or not path.resolve().is_relative_to(self.folder.resolve()):
                raise ValueError(f"Missing local source image at frame {i + 1}")
            self.raw[i] = detect(net, cv2.imread(str(path)), region)
            self.regions[i] = region
        return unpack(self.raw, info, b, uv, seen)

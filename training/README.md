# R6 landmark model

The CPU runtime uses OpenCV DNN. Training is optional. No camera footage, user animation, Blender rig, Roblox model, motion capture, scraped dataset or pretrained model is used in training. The generator draws projections of six analytic boxes with random actions, views, colours, occlusion, background lines, blur and distractors.

## Reproduce the base model

Start with a separate Python 3.12 environment. The original training run used PyTorch 2.11.0 on Apple MPS. The script also selects CUDA or CPU when available. Device kernels and versions can change the exact result.

```sh
python -m pip install -r requirements.txt
python -m pip install -r training/requirements.txt
python training/train.py runs/base --steps 22000 --batch 48 --seed 615
```

This draws 1,056,000 synthetic training samples including blank or distractor-only images. The script writes a state dictionary and an ONNX file in a fresh path. It checks an OpenCV forward pass before replacing each checkpoint. Only resume from a state dictionary you trust. Evaluate the generated ONNX in a disposable checkout before changing the bundled weights. The live detector reads `assets/estimator.onnx`.

The optional `--varied` and `--uniform` training modes are for experiments with more difficult views and clothing. A better wrist result in one shot does not justify losing the subject on half the frames. Compare the same tests and measure skipped frames.

## Model inputs and outputs

The network takes one 96 by 96 BGR image in the range −1 to 1 and two constant channels for a known camera quadrant. Both channels are zero when no side is given. A residual convolutional network estimates eleven landmark heat maps, eleven relative-depth maps, a camera direction and a figure logit. The 24 by 24 heat maps support subcell positions through a weighted average of pixel centres. Treat dispersion as a warning about ambiguous images. It is not a calibrated confidence interval.

The generator draws random projections using the R6 block dimensions. The method draws on [domain randomization](https://arxiv.org/abs/1703.06907) and [integral pose regression](https://arxiv.org/abs/1711.08229). No code or weights from these papers are included. The model is released under the repository's MIT license.

The training log evaluates a fixed synthetic development batch. Use [the independent playback exercise](../references/benchmark.md) for end-to-end measurements. A monocular estimate cannot establish physical depth, ownership or whether a hidden hand touched another object.

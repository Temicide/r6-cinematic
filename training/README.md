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

## Reproduce the clothing model

Continue from the base state dictionary. Both stages use the same architecture. The first expands elevation, orientation, clutter and appearance. The second favours paired sleeves, footwear, hair, foreshortened limbs, dark-on-dark clothing and coordinated swings.

```sh
python training/train.py runs/varied --resume runs/base/last.pt --steps 18000 --batch 48 --seed 716 --varied
python training/train.py runs/uniform --resume runs/varied/last.pt --steps 22000 --batch 48 --seed 817 --uniform
```

These stages add 1,920,000 synthetic projections. The resulting ONNX file is distributed as `assets/uniform.onnx`. The base model stays available for the original block colours. A whole-shot comparison chooses the reader, then whole-pose candidates compete across the shot. Disagreement about an end cap remains visible in the evidence. The two networks share training ancestry and cannot serve as independent judges of the performance.

## Reproduce the stride model

The stride branch starts at the base checkpoint and draws 1,248,000 synthetic samples. The generator varies leg phase, recovery height, chest rotation and arm timing. The bundled file is `assets/stride.onnx`. At runtime this branch only runs on clear, full-rate alternating shots of a block rig.

```sh
python training/train.py runs/stride --resume runs/base/last.pt --stride --steps 26000 --batch 48 --seed 1021
```

## Model inputs and outputs

The network takes one 96 by 96 BGR image in the range −1 to 1 and two constant channels for a known camera quadrant. Both channels are zero when no side is given. A residual convolutional network estimates eleven landmark heat maps, eleven relative-depth maps, a camera direction and a figure logit. The 24 by 24 heat maps support subcell positions through a weighted average of pixel centres. Treat dispersion as a warning about ambiguous images. It is not a calibrated confidence interval.

The generator draws random projections using the R6 block dimensions. The method draws on [domain randomization](https://arxiv.org/abs/1703.06907) and [integral pose regression](https://arxiv.org/abs/1711.08229). No code or weights from these papers are included. The model is released under the repository's MIT license.

The training log evaluates a fixed synthetic development batch. Use [the independent playback exercise](../references/benchmark.md) for end-to-end measurements. A monocular estimate cannot establish physical depth, ownership or whether a hidden hand touched another object.

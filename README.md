# Differentiable Active Foveation Network (DAFN)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mSharifHub/Differentiable-Active-Foveation/blob/main/biliearn_interpolation_testing.ipynb)

DAFN is a recurrent visual attention model that learns **where to look**, entirely through backpropagation. It does not use reinforcement learning. Each step, a planner picks a gaze location and zoom level `(tx, ty, s)`. A differentiable bilinear sampler (`F.affine_grid` + `F.grid_sample`) then cuts a high-resolution "foveal" patch from the image. A GRU memory combines the glimpses over time, and the classifier reads **only** that foveal memory, so the model can't skip active foveation and classify from the low-resolution peripheral view.

The task is **Translated MNIST**: a 28×28 digit placed at a random position on a 64×64 black canvas.

## Results

Held-out test set (10,000 images, fixed positions), using the best validation checkpoint after 12 epochs:

| Metric | Value |
|---|---|
| **Test accuracy** | **95.96%** |
| Test loss | 0.1368 |
| Final validation accuracy | 95.42% |
| Final train accuracy | 95.69% |
| Trainable parameters | 449,357 |

Test accuracy after each glimpse:

| Glimpse | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Accuracy | 90.25% | 95.20% | 95.86% | 95.96% |

Most of the gain comes from the second glimpse. The learned gaze spreads evenly across the canvas (std(x, y) ≈ (0.27, 0.27)), which is close to the theoretical spread of digit centers (≈ 0.325). The mean zoom settles at s ≈ 0.65, a window of about 42×42 pixels that fits a whole digit with some margin.

## Architecture

```
64×64 input ──avg_pool(4)──► 16×16 peripheral image + (x, y) coord channels (CoordConv)
                                   │
                          Peripheral CNN (BatchNorm) ──► periph_feat (128)
                                   │
        ┌──────────────── for t = 1..4 glimpses ─────────────────┐
        │  Planner: LayerNorm → Linear → GELU → LayerNorm → Linear │
        │     [periph_feat, h_{t-1}] ──► raw_u ──► (tx, ty, s)     │
        │        tx, ty = 0.85·tanh(u),  s ∈ [0.25, 0.70] (sigmoid) │
        │                                                          │
        │  Bilinear sampler (affine_grid + grid_sample) ──► 20×20  │
        │  Foveal CNN (BatchNorm) ──► fovea_feat (128)             │
        │  Location encoder (tx, ty, s) ──► loc_feat (32)          │
        │  GRUCell([fovea_feat, loc_feat], h_{t-1}) ──► h_t        │
        │  Classifier(h_t) ──► logits_t                            │
        └──────────────────────────────────────────────────────────┘
```

**Loss:** cross-entropy on the last glimpse, plus an auxiliary cross-entropy averaged over the earlier glimpses (weight 0.2), plus a small penalty on the raw planner outputs (`1e-3 · mean(raw_u²)`) that keeps tanh and sigmoid out of their flat, saturated regions.

## Training setup

| Setting | Value |
|---|---|
| Data split | 54,000 train (random positions every epoch) / 6,000 val (fixed positions) / 10,000 test (fixed positions) |
| Optimizer | Adam, weight decay 1e-4 |
| Learning rates | 1e-3 for most of the model, **1e-4 for the planner** |
| Schedule | Cosine annealing over 12 epochs |
| Gradient clipping | Global norm 1.0 |
| Batch size | 128 |
| Hardware | Google Colab, Tesla T4 (~11 s/epoch) |

## Repository contents

| File | Description |
|---|---|
| `biliearn_interpolation_testing.ipynb` | Full pipeline: dataset, model, training, test evaluation, plots, and gaze visualizations |
| `Evaluation of Training Results and Causes of Model Failure-1.pdf` | Two-part write-up (see below) |

## Report summary

**Part I: why the first experiment failed.** The first version reached 30.47% validation accuracy in epoch 1 and then collapsed to chance level (about 11% accuracy, loss ≈ ln 10 ≈ 2.30). The report traces this to a feedback loop. A planner gradient spike moved the gaze onto empty background. Black patches give almost no coordinate gradient (the "background trap"). The planner outputs then saturated in tanh/sigmoid and some ReLU units stopped activating, so gradient flow stopped.

**Part II: the fixes.** The core design stayed the same: the bilinear sampler, the 4-glimpse loop, and the classifier reading only memory. The targeted fixes were:

- A fixed-position validation split, so validation scores are comparable between epochs
- CoordConv coordinate channels in the peripheral encoder
- BatchNorm in both CNN encoders
- A planner using LayerNorm and GELU instead of plain ReLU
- A 10× lower learning rate for the planner, and gradient clipping tightened from 5.0 to 1.0
- The `u_reg` penalty against saturation, plus logging of gaze statistics every epoch

Together these added only 1,344 parameters. They took validation accuracy from 11.20% to 95.42%, and the model came through a gradient surge in epochs 3–4 that would have collapsed the original version.

## Running

1. Click the **Open in Colab** badge above (a GPU runtime is recommended).
2. The notebook mounts Google Drive and saves outputs to `/content/drive/MyDrive/DAFN_Project/`. Change `SAVE_DIR` to save somewhere else, or remove the Drive cells to run locally.
3. Run all cells. MNIST downloads automatically.

**Dependencies:** `torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`.

**Saved outputs:** `dafn_best_weights.pt`, `dafn_full_checkpoint.pt`, `test_metrics.json`, `confusion_matrix.png`, `training_and_glimpse_curves.png`, `foveation_correct_examples.png`, `foveation_error_examples.png`.

## Future work

- Train for longer (validation accuracy was still rising at epoch 12)
- Test on cluttered canvases (`add_clutter=True`) and larger canvases (96×96, 128×128) to push the model to zoom in more
- Run ablations to measure how much CoordConv, the separate planner learning rate, and `u_reg` each contribute
- Study the gaze paths of individual glimpses

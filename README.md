# 3D AxP-Net

TensorFlow code for **3D AxP-Net: A Lightweight Axial-Attention and Gated Dual-Path Network for 3D MRI Reconstruction**.

![Architecture of 3D AxP-Net](assets/architecture.png)

3D AxP-Net is an encoder-bottleneck-decoder network with 5.21M parameters:

- **GDPA (Gated Dual-Path Aggregation):** two convolutional paths, one with slice-wise channel attention, combined by a voxel-wise gate.
- **MSAA (Multi-Scale Axial Attention):** weighted multi-scale 3D convolutions followed by parallel height and width attention.
- **Asymmetric decoder:** upsamples depth first, then height and width, with additive skip connections.

## Installation

```bash
pip install -r requirements.txt
```

## Build the model

```python
from model import build_axpnet

model = build_axpnet((64, 128, 128, 3))  # D, H, W, channels
model.summary()
```

The output is a `64 x 128 x 128 x 1` volume with values between 0 and 1.

## Data

No data is included in this repository. Request the [Duke Liver Dataset](https://zenodo.org/record/7774566) from its authors and follow its terms of use. Arrange it with one folder per subject:

```
DATA_DIR/
  subject_01/   (any sub-folders)/*.dcm
  subject_02/
```

Each MRI series becomes one sample. Files in folders with "mask" in their name are ignored.

## Training and testing

```bash
python train.py --data-dir /path/to/data --out-dir runs/duke --slice-step 4
```

`--slice-step N` sets the task: the network sees only every N-th slice, with the gaps filled by linear interpolation, and must recover the full volume. The three input channels are the axial, coronal and sagittal arrangements of that interpolated volume. `N` must be at least 2.

Subjects are split into training, validation and test sets. The best validation weights are tested on the held-out subjects and compared with plain linear interpolation.

| Output file | Content |
|---|---|
| `config.json` | Settings and the subject split |
| `best.weights.h5` | Weights with the lowest validation loss |
| `history.csv` | Training and validation loss |
| `test_results.csv` | MAE, MSE, PSNR, SSIM and Dice for each test series |
| `efficiency.json` | Parameters, training time, mean GPU power and energy |

`Dice_0.5` compares voxels brighter than 0.5. It does not measure liver segmentation.

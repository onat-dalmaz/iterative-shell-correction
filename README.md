# Iterative shell correction

Iterative shell correction (ISC) reduces off-resonance blur in 3D center-out MRI using the complex image and its readout timing. It estimates a field from phase increments between time-segmented k-space shells, updates the correction on the original data, and removes residual shell phase before summing the shells.

## Try it

Python 3.10–3.12. The standalone Python package uses NumPy and SciPy and runs on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
isc demo --out demo
```

The demo generates an artificial 3D object with a short center-out readout and 80 Hz of off-resonance. It writes the uncorrected and corrected complex volumes, the timing array, both field outputs and the run record. It checks the workflow without requiring scan data.

## Run your own scan

| Input | What to provide |
|---|---|
| `volume.npy` | Finite, coil-combined **complex** image on its native Cartesian reconstruction grid, shape `[z, x, y]`. |
| `timing_s.npy` | Real, nonnegative sample time relative to the k-space center, in **seconds**, on the **centered Fourier grid** of that image. Use the same axes and shape as the image. |
| `--spacing-mm` | Voxel spacing in millimeters, in the order `z x y`. |

```bash
isc correct volume.npy timing_s.npy --spacing-mm 1.5 0.55 0.55 --out corrected_scan
```

For non-Cartesian data, reconstruct the complex image and prepare the timing map from the trajectory first. A frequency offset `f` encodes phase as `exp(-i 2π f t)` in this convention. Keep the same orientation and FFT centering for both arrays. Use the acquired timing for your scan. A DICOM magnitude image alone is insufficient. If you have raw data, the handoff starts with the complex image, trajectory, sample times, and voxel spacing.

```python
import numpy as np
from isc import correct

image, field_hz, effective_hz, info = correct(
    np.load("volume.npy"),
    np.load("timing_s.npy"),
    voxel_mm=(1.5, 0.55, 0.55),
)
```

| Output | Meaning |
|---|---|
| `corrected.npy` | Complex corrected image on the input grid. |
| `accumulated_field_hz.npy` | Accumulated field used by conjugate-phase correction. |
| `effective_field_hz.npy` | Accumulated field plus a summary of the final shell-phase correction. |
| `run.json` | Shell count, effective times, field-update history, and stopping information. |

The portable entry point chooses the shell count from the readout with 0.6 ms spacing. The residual fit uses eligible shells with effective times of at least 1 ms. Check the recorded shell count and update history, especially on short readouts. The software is for research and has been evaluated on phantom and breast 3D cones data. Pediatric scans and other acquisitions need their own validation. Full 3D volumes can take substantial memory and CPU time.

## Recent breast MRI examples

The presentation panels use susceptibility-initialized ISC. The portable quickstart uses zero initialization.

![Matched breast MRI patches in volunteers V4 and V3, comparing uncorrected images, autofocus, ISC, and measured-field conjugate-phase correction](assets/isc-presentation-boundaries.png)

![Matched breast MRI patches in volunteers V5 and V4 with the same four reconstruction methods](assets/isc-presentation-tissue-detail.png)

## Reproduce the abstract

The fixed experiment scripts retain their 16-shell configuration. Install their additional figure dependency with `python -m pip install -r requirements.txt`. The [example-data release](https://github.com/onat-dalmaz/iterative-shell-correction/releases/tag/ismrm-example-data-v1) provides one phantom condition and one volunteer. See [INPUTS.txt](INPUTS.txt) for the fixed manifests, scoring, and figure commands. The [original reproduction quickstart](https://github.com/onat-dalmaz/iterative-shell-correction/tree/0b939a11c7b14b234b5fc08c016268dca2f45b81) includes both single-case commands.

Shell phase tracking builds on Brian Hargreaves’ [hierarchical shell correction](https://github.com/mribri999/timesegmentedphase).

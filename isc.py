"""Portable CPU entry point for iterative shell correction."""
import argparse
import json
from pathlib import Path

import numpy as np

from autofocus import _fft3, _ifft3, kr_norm_zxy
import ring_b0_corr

OUTPUTS = ("corrected.npy", "accumulated_field_hz.npy", "effective_field_hz.npy")


def correct(volume, timing, *, voxel_mm, cache_dir=None):
    """Correct a coil-combined complex center-out volume on its native grid."""
    return ring_b0_corr.correct(volume, timing, voxel_mm=voxel_mm, cache_dir=cache_dir,
                                require_abstract_shells=False)


def demo_inputs():
    """An artificial object and constant off-resonance for a smoke test."""
    shape = (32, 48, 48)
    z, x, y = np.ogrid[-1:1:32j, -1:1:48j, -1:1:48j]
    object_mag = np.sqrt(z*z + x*x + y*y) < .62
    bar = (abs(y) < .1) & (abs(x+.14) < .22) & (abs(z) < .45)
    truth = object_mag.astype(np.float32) + .45 * bar
    radius = kr_norm_zxy(shape)
    t = (np.minimum(radius, 1.) * np.float32(.003192)).astype(np.float32)
    encoded = _fft3(truth.astype(np.complex64)) * (radius <= 1.)
    shifted = _ifft3(encoded * np.exp(-2j * np.pi * 80. * t))
    rng = np.random.default_rng(3)
    noise = .002 * (rng.standard_normal(shape) + 1j*rng.standard_normal(shape))
    return (shifted + noise).astype(np.complex64), t, (2., 2., 2.)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("correct", help="correct one center-out scan")
    run.add_argument("volume", type=Path, help="complex image .npy, [z, x, y]")
    run.add_argument("timing", type=Path, help="centered Fourier grid .npy, seconds")
    run.add_argument("--spacing-mm", required=True, type=float, nargs=3, metavar=("Z","X","Y"))
    run.add_argument("--out", required=True, type=Path, help="new output directory")
    run.add_argument("--cache-dir", type=Path, help="optional timing-specific noise calibration cache")
    demo = actions.add_parser("demo", help="generate an artificial scan and correct it")
    demo.add_argument("--out", required=True, type=Path, help="new output directory")
    return parser, parser.parse_args()


def main():
    parser, args = parse()
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    try:
        if args.action == "demo":
            v, t, spacing = demo_inputs()
            cache = None
        else:
            v = np.load(args.volume, allow_pickle=False)
            t = np.load(args.timing, allow_pickle=False)
            if not isinstance(v, np.ndarray) or not isinstance(t, np.ndarray):
                raise ValueError("use one .npy file per input array")
            spacing, cache = args.spacing_mm, args.cache_dir
        image, field, effective, info = correct(v, t, voxel_mm=spacing, cache_dir=cache)
        args.out.mkdir(parents=True)
        for name, values in zip(OUTPUTS, (image, field, effective)):
            np.save(args.out / name, values, allow_pickle=False)
        if args.action == "demo":
            np.save(args.out / "uncorrected.npy", v, allow_pickle=False)
            np.save(args.out / "timing_s.npy", t, allow_pickle=False)
        (args.out / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved {args.out} · {info['shells']} shells · {len(info['iterations'])} field reads")


if __name__ == "__main__":
    main()

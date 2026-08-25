#!/usr/bin/env python3
"""Calculate moving-window AR(1) from monthly STL-residual GeoTIFFs.

By default, input and output paths are resolved relative to this script:

    data/residual/residual_kNDVI_YYYYMM.tif
    results/ar1/autocorrelation_YYYYMM.tif

The defaults can be overridden with command-line arguments; run
``python AR_tif.py --help`` for details.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import re

import numpy as np
import rasterio
from rasterio.windows import Window
import statsmodels.api as sm
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = SCRIPT_DIR / "data" / "residual"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results" / "ar1"
DEFAULT_MEAN_OUTPUT = SCRIPT_DIR / "results" / "kNDVIAR_20012021_mean.tif"
DATE_PATTERN = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate lag-1 autocorrelation in moving windows of monthly "
            "STL-residual GeoTIFFs."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Monthly residual GeoTIFF directory (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Moving-window AR(1) output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=60,
        help="Moving-window length in months (default: 60).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=1,
        help="Moving-window step in months (default: 1).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Raster processing block size in pixels (default: 256).",
    )
    parser.add_argument(
        "--mean-output",
        type=Path,
        default=DEFAULT_MEAN_OUTPUT,
        help=(
            "Output path for the temporal mean of the moving-window AR(1) "
            f"layers (default: {DEFAULT_MEAN_OUTPUT})."
        ),
    )
    parser.add_argument(
        "--skip-mean",
        action="store_true",
        help="Do not create the temporal-mean AR(1) GeoTIFF.",
    )
    return parser.parse_args()


def extract_month(path: Path) -> str:
    """Extract a YYYYMM label from a filename and validate the month."""
    match = DATE_PATTERN.search(path.stem)
    if match is None:
        raise ValueError(f"No YYYYMM date was found in filename: {path.name}")

    label = match.group(1)
    year, month = int(label[:4]), int(label[4:])
    if year < 1 or not 1 <= month <= 12:
        raise ValueError(f"Invalid YYYYMM date in filename: {path.name}")
    return label


def month_index(label: str) -> int:
    """Convert YYYYMM to a monotonically increasing integer month index."""
    return int(label[:4]) * 12 + int(label[4:]) - 1


def list_monthly_tifs(input_dir: Path) -> list[Path]:
    """Return monthly GeoTIFFs in chronological order after continuity checks."""
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}\n"
            "Create data/residual beside AR_tif.py, or pass --input-dir."
        )

    files = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    ]
    if not files:
        raise FileNotFoundError(f"No .tif or .tiff files were found in: {input_dir}")

    dated_files = sorted((extract_month(path), path) for path in files)
    labels = [label for label, _ in dated_files]
    if len(labels) != len(set(labels)):
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        raise ValueError(f"Duplicate monthly files detected: {', '.join(duplicates)}")

    for previous, current in zip(labels, labels[1:]):
        if month_index(current) - month_index(previous) != 1:
            raise ValueError(
                "The monthly sequence is not continuous between "
                f"{previous} and {current}."
            )

    return [path for _, path in dated_files]


def validate_raster_grid(files: list[Path]) -> tuple[dict, int, int]:
    """Check that all inputs use the same raster grid and return output metadata."""
    with rasterio.open(files[0]) as reference:
        profile = reference.profile.copy()
        height, width = reference.height, reference.width
        reference_crs = reference.crs
        reference_transform = reference.transform

    for path in files[1:]:
        with rasterio.open(path) as source:
            if (
                source.height != height
                or source.width != width
                or source.crs != reference_crs
                or source.transform != reference_transform
            ):
                raise ValueError(f"Raster grid does not match the first input: {path}")

    profile.update(dtype="float32", count=1, nodata=np.nan)
    return profile, height, width


def calculate_ar1(series: np.ndarray) -> np.float32:
    """Calculate AR(1) only for a complete, non-constant monthly window."""
    if not np.all(np.isfinite(series)) or np.ptp(series) == 0:
        return np.float32(np.nan)
    return np.float32(sm.tsa.acf(series, fft=False, nlags=1)[1])


def iter_blocks(height: int, width: int, chunk_size: int):
    """Yield rasterio windows that tile a raster."""
    for row_off in range(0, height, chunk_size):
        block_height = min(chunk_size, height - row_off)
        for col_off in range(0, width, chunk_size):
            block_width = min(chunk_size, width - col_off)
            yield Window(col_off, row_off, block_width, block_height)


def calculate_moving_ar1(
    files: list[Path],
    output_dir: Path,
    profile: dict,
    height: int,
    width: int,
    window_size: int,
    step: int,
    chunk_size: int,
) -> list[Path]:
    """Create one AR(1) GeoTIFF for each requested moving window."""
    output_dir.mkdir(parents=True, exist_ok=True)
    start_indices = list(range(0, len(files) - window_size + 1, step))
    output_files: list[Path] = []

    for sequence_number, start_index in enumerate(start_indices, start=1):
        window_files = files[start_index : start_index + window_size]
        end_month = extract_month(window_files[-1])
        output_path = output_dir / f"autocorrelation_{end_month}.tif"

        with rasterio.open(output_path, "w", **profile) as destination:
            blocks = list(iter_blocks(height, width, chunk_size))
            progress = tqdm(
                blocks,
                desc=f"AR(1) window {sequence_number}/{len(start_indices)} ({end_month})",
            )
            for block in progress:
                monthly_arrays = []
                for path in window_files:
                    with rasterio.open(path) as source:
                        array = source.read(1, window=block, masked=True)
                    monthly_arrays.append(array.astype(np.float64).filled(np.nan))

                stack = np.stack(monthly_arrays, axis=-1)
                block_height, block_width = stack.shape[:2]
                result = np.full((block_height, block_width), np.nan, dtype=np.float32)

                for row in range(block_height):
                    for col in range(block_width):
                        result[row, col] = calculate_ar1(stack[row, col, :])

                destination.write(result, 1, window=block)

        output_files.append(output_path)

    return output_files


def write_temporal_mean(
    ar1_files: list[Path],
    output_path: Path,
    profile: dict,
    height: int,
    width: int,
    chunk_size: int,
) -> None:
    """Write the pixel-wise arithmetic mean of all moving-window AR(1) layers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    blocks = list(iter_blocks(height, width, chunk_size))

    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(path)) for path in ar1_files]
        destination = stack.enter_context(rasterio.open(output_path, "w", **profile))

        for block in tqdm(blocks, desc="Temporal mean AR(1)"):
            total = np.zeros((int(block.height), int(block.width)), dtype=np.float64)
            count = np.zeros((int(block.height), int(block.width)), dtype=np.uint32)

            for source in sources:
                array = (
                    source.read(1, window=block, masked=True)
                    .astype(np.float64)
                    .filled(np.nan)
                )
                valid = np.isfinite(array)
                total[valid] += array[valid]
                count[valid] += 1

            mean = np.full(total.shape, np.nan, dtype=np.float32)
            valid = count > 0
            mean[valid] = (total[valid] / count[valid]).astype(np.float32)
            destination.write(mean, 1, window=block)


def main() -> None:
    args = parse_args()
    if args.window_size < 2:
        raise ValueError("--window-size must be at least 2.")
    if args.step < 1 or args.chunk_size < 1:
        raise ValueError("--step and --chunk-size must be positive integers.")

    files = list_monthly_tifs(args.input_dir.resolve())
    if len(files) < args.window_size:
        raise ValueError(
            f"Only {len(files)} monthly files were found, fewer than the "
            f"requested {args.window_size}-month window."
        )

    profile, height, width = validate_raster_grid(files)
    ar1_files = calculate_moving_ar1(
        files=files,
        output_dir=args.output_dir.resolve(),
        profile=profile,
        height=height,
        width=width,
        window_size=args.window_size,
        step=args.step,
        chunk_size=args.chunk_size,
    )

    if not args.skip_mean:
        write_temporal_mean(
            ar1_files=ar1_files,
            output_path=args.mean_output.resolve(),
            profile=profile,
            height=height,
            width=width,
            chunk_size=args.chunk_size,
        )

    print(f"Completed: {len(ar1_files)} moving-window AR(1) raster(s).")
    print(f"Moving-window outputs: {args.output_dir.resolve()}")
    if not args.skip_mean:
        print(f"Temporal-mean output: {args.mean_output.resolve()}")


if __name__ == "__main__":
    main()

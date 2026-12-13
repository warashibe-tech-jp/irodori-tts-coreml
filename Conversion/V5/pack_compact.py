"""Repack a v5 model folder for a smaller download without converting models again.

The token embedding tables go from FP16 to INT8 with one scale per row (`.q8`),
and the duration weights go from FP32 to FP16 (`.f16`). Core ML models are linked
unchanged. Only NumPy is needed, so a downloaded bundle can be repacked anywhere.
"""

import argparse
import os
from pathlib import Path
import shutil
import struct

import numpy as np


WIDTH = 768
EMBEDDINGS = ("text-embeddings", "style-embeddings")
DURATION = "duration-weights"
ROWS_PER_STEP = 8192


def pack_embeddings(source: Path, target: Path):
    """Write "IRQ8", version, rows, width, float32 row scales, then int8 rows."""
    table = np.memmap(source, dtype="<f2", mode="r")
    if table.size == 0 or table.size % WIDTH:
        raise ValueError(f"Unexpected embedding table size: {source.name}")
    table = table.reshape(-1, WIDTH)
    rows = table.shape[0]
    scales = np.zeros(rows, dtype="<f4")
    worst = 0.0
    with target.open("wb") as output:
        output.write(b"IRQ8" + struct.pack("<3I", 1, rows, WIDTH))
        output.write(scales.tobytes())
        for start in range(0, rows, ROWS_PER_STEP):
            block = table[start:start + ROWS_PER_STEP].astype(np.float32)
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite embedding in {source.name}")
            scale = np.abs(block).max(axis=1) / 127
            divisor = np.where(scale > 0, scale, 1)[:, None]
            quantized = np.rint(block / divisor).astype(np.int8)
            scales[start:start + ROWS_PER_STEP] = scale
            restored = quantized.astype(np.float32) * scale.astype(np.float32)[:, None]
            worst = max(worst, float(np.abs(restored.astype(np.float16).astype(np.float32) - block).max()))
            output.write(quantized.tobytes())
        output.seek(16)
        output.write(scales.tobytes())
    return worst


def pack_duration(source: Path, target: Path):
    weights = np.memmap(source, dtype="<f4", mode="r")
    if weights.size == 0 or source.stat().st_size % 4:
        raise ValueError("Unexpected duration weight size")
    half = weights.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("Duration weights do not fit FP16")
    half.tofile(target)
    return float(np.abs(half.astype(np.float32) - weights).max())


def link(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def size(folder: Path):
    files = {f.stat().st_ino: f.stat().st_size for f in folder.rglob("*") if f.is_file()}
    return sum(files.values())


def pack(source: Path, output: Path):
    replaced = {f"{name}.f2": f"{name}.q8" for name in EMBEDDINGS} | {f"{DURATION}.f32": f"{DURATION}.f16"}
    missing = [name for name in replaced if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Not an unpacked v5 model folder, missing {', '.join(missing)}")
    output.mkdir(parents=True)
    report = {}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part.startswith(".") for part in relative.parts) or not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError(f"Symbolic link in input: {relative}")
        name = relative.as_posix()
        if name not in replaced:
            link(path, output / relative)
        elif name.endswith(".f2"):
            report[name] = pack_embeddings(path, output / replaced[name])
        else:
            report[name] = pack_duration(path, output / replaced[name])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Models or Models-INT8 folder")
    parser.add_argument("output", type=Path, help="New folder for the compact copy")
    args = parser.parse_args()
    if args.output.exists() or args.source.resolve() in args.output.resolve().parents:
        parser.error("use a new output folder outside the source model")
    for name, error in pack(args.source, args.output).items():
        print(f"{name}: largest absolute difference {error:.6f}")
    before, after = size(args.source), size(args.output)
    print(f"{before:,} -> {after:,} bytes ({(before - after) / 1e6:.1f} MB smaller)")

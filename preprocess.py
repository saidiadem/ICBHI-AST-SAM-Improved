"""
Preprocess the ICBHI 2017 dataset into a single .npz file ready for training.

Pipeline:
    1. Read the official train/test split file (ICBHI_challenge_train_test.txt).
    2. For each .wav file, load it at 16 kHz mono.
    3. Read the matching .txt annotation file:
            start_seconds  end_seconds  crackle  wheeze
    4. Cut each respiratory cycle out of the parent recording.
    5. Apply CYCLIC PADDING to a target duration of 8 seconds (16 000 * 8 = 128 000
       samples). Cyclic padding repeats the signal end-to-end; this keeps the
       model from being fooled by long stretches of zero-padded silence.
    6. Compute the 4-class label:
            0 = Normal       (crackle=0, wheeze=0)
            1 = Crackle      (crackle=1, wheeze=0)
            2 = Wheeze       (crackle=0, wheeze=1)
            3 = Both         (crackle=1, wheeze=1)
    7. Save train/test waveforms, labels and device IDs to a .npz archive.

Usage:
    python preprocess.py \
        --data_dir ./data/ICBHI_final_database \
        --split_file ./data/ICBHI_challenge_train_test.txt \
        --output_path ./icbhi_ast_16k_8s.npz

Notes:
    The whole 920-file corpus takes ~2-3 minutes on a Colab CPU and produces
    a ~3.5 GB .npz on disk. Make sure you have enough free space.
"""

import argparse
import os
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm


TARGET_SR = 16000
TARGET_DURATION = 8.0       # seconds
TARGET_SAMPLES = int(TARGET_SR * TARGET_DURATION)

# Map device names found in ICBHI filenames to a small integer ID.
# We keep this for downstream domain-adaptation experiments.
DEVICE_MAP = {
    "AKGC417L": 0,
    "LittC2SE": 1,
    "Litt3200": 2,
    "Meditron": 3,
}


def get_device_id(filename: str) -> int:
    """Extract the recording device ID from an ICBHI filename.

    File names look like '101_1b1_Al_sc_Meditron'; the device is always the
    last underscore-separated token.
    """
    name = Path(filename).stem
    dev = name.split("_")[-1]
    return DEVICE_MAP.get(dev, -1)


def cyclic_padding(wav: np.ndarray, target_len: int) -> np.ndarray:
    """Repeat `wav` end-to-end until it reaches `target_len` samples.

    If the input is longer than the target, it is truncated.

    This is the "signal-preserving" padding strategy proposed by Işık et al.
    (arXiv:2512.22564). Compared to zero-padding, it avoids feeding long
    stretches of silence to the AST encoder.
    """
    n = len(wav)
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)
    if n >= target_len:
        return wav[:target_len].astype(np.float32)
    repeats = (target_len // n) + 1
    return np.tile(wav, repeats)[:target_len].astype(np.float32)


def label_from_annotations(crackle: int, wheeze: int) -> int:
    """Return the 4-class label encoded by (crackle, wheeze) flags."""
    if crackle == 0 and wheeze == 0:
        return 0  # Normal
    if crackle == 1 and wheeze == 0:
        return 1  # Crackle
    if crackle == 0 and wheeze == 1:
        return 2  # Wheeze
    return 3      # Both


def process_file(
    wav_path: Path,
    txt_path: Path,
):
    """Yield (chunk, label, device_id) triples for one recording."""
    audio, _ = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    device_id = get_device_id(wav_path.name)

    annotations = pd.read_csv(
        txt_path,
        sep=r"\s+",
        names=["start", "end", "crackle", "wheeze"],
        engine="python",
    )

    for _, row in annotations.iterrows():
        start = max(int(float(row["start"]) * TARGET_SR), 0)
        end = min(int(float(row["end"]) * TARGET_SR), len(audio))
        if end - start < 100:
            # Too short to be informative - skip.
            continue
        chunk = audio[start:end]
        label = label_from_annotations(int(row["crackle"]), int(row["wheeze"]))
        padded = cyclic_padding(chunk, TARGET_SAMPLES)
        yield padded, label, device_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess ICBHI 2017 into a fixed-length .npz archive.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/ICBHI_final_database",
        help="Folder containing the .wav and .txt files.",
    )
    parser.add_argument(
        "--split_file",
        type=str,
        default="./data/ICBHI_challenge_train_test.txt",
        help="Official train/test split file.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./icbhi_ast_16k_8s.npz",
        help="Where to write the resulting .npz archive.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    split_file = Path(args.split_file)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    if not split_file.is_file():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    split_df = pd.read_csv(
        split_file, sep=r"\s+", names=["filename", "set_type"], engine="python"
    )

    # Buckets: train + test, each holding waveforms / labels / device IDs.
    bucket = {
        "train": {"X": [], "y": [], "d": []},
        "test": {"X": [], "y": [], "d": []},
    }
    label_counter = {0: 0, 1: 0, 2: 0, 3: 0}
    skipped = 0

    for _, row in tqdm(
        split_df.iterrows(), total=len(split_df), desc="Processing"
    ):
        fname, set_type = row["filename"], row["set_type"]
        wav_path = data_dir / f"{fname}.wav"
        txt_path = data_dir / f"{fname}.txt"
        if not wav_path.exists() or not txt_path.exists():
            skipped += 1
            continue

        try:
            for chunk, label, device_id in process_file(wav_path, txt_path):
                bucket[set_type]["X"].append(chunk)
                bucket[set_type]["y"].append(label)
                bucket[set_type]["d"].append(device_id)
                label_counter[label] += 1
        except Exception as e:  # pragma: no cover - safety net
            print(f"Failed on {fname}: {e}")
            skipped += 1

    X_train = np.asarray(bucket["train"]["X"], dtype=np.float32)
    y_train = np.asarray(bucket["train"]["y"], dtype=np.int64)
    d_train = np.asarray(bucket["train"]["d"], dtype=np.int64)
    X_test = np.asarray(bucket["test"]["X"], dtype=np.float32)
    y_test = np.asarray(bucket["test"]["y"], dtype=np.int64)
    d_test = np.asarray(bucket["test"]["d"], dtype=np.int64)

    print()
    print("=" * 60)
    print(f"Train cycles : {len(y_train):>5}    Test cycles : {len(y_test):>5}")
    print(f"Skipped files: {skipped}")
    print("Per-class counts (Normal / Crackle / Wheeze / Both):")
    print(
        f"  Train: "
        f"{(y_train == 0).sum()} / {(y_train == 1).sum()} / "
        f"{(y_train == 2).sum()} / {(y_train == 3).sum()}"
    )
    print(
        f"  Test : "
        f"{(y_test == 0).sum()} / {(y_test == 1).sum()} / "
        f"{(y_test == 2).sum()} / {(y_test == 3).sum()}"
    )
    print("=" * 60)

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        X_train=X_train,
        y_train=y_train,
        device_train=d_train,
        X_test=X_test,
        y_test=y_test,
        device_test=d_test,
    )
    print(f"Saved {out_path}  ({os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

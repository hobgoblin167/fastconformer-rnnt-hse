#!/usr/bin/env python3
"""Create JSONL manifests that reference existing LibriSpeech audio in place."""
import argparse
import json
import random
import wave
from pathlib import Path


def audio_info(path: Path):
    """Return duration, sample rate, channel count from WAV/FLAC headers."""
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / wav.getframerate(), wav.getframerate(), wav.getnchannels()
    with path.open("rb") as file:
        if file.read(4) != b"fLaC":
            raise ValueError(f"Not a native FLAC file: {path}")
        header = file.read(4)
        if len(header) != 4 or header[0] & 127 != 0 or int.from_bytes(header[1:], "big") != 34:
            raise ValueError(f"Invalid FLAC STREAMINFO: {path}")
        info = file.read(34)
        if len(info) != 34:
            raise ValueError(f"Truncated FLAC STREAMINFO: {path}")
        packed = int.from_bytes(info[10:18], "big")
        rate = packed >> 44
        channels = ((packed >> 41) & 7) + 1
        sample_count = packed & ((1 << 36) - 1)
        if not rate or not sample_count:
            raise ValueError(f"Missing sample rate or duration in {path}")
        return sample_count / rate, rate, channels


def make_manifest(split_dir, output, limit, seed):
    pairs = []
    seen = set()
    for transcript in sorted(split_dir.glob("*/*/*.trans.txt")):
        for line in transcript.read_text(encoding="utf-8").splitlines():
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                continue
            utterance_id, text = fields
            if utterance_id in seen:
                raise ValueError(f"Duplicate utterance {utterance_id} in {split_dir}")
            seen.add(utterance_id)
            pairs.append((transcript.parent, utterance_id, " ".join(text.lower().split())))
    if not pairs:
        raise RuntimeError(f"No LibriSpeech transcripts (*.trans.txt) found in {split_dir}")
    random.Random(seed).shuffle(pairs)
    count = 0
    total = 0.0
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for directory, utterance_id, text in pairs:
            audio = directory / (utterance_id + ".flac")
            if not audio.is_file():
                audio = directory / (utterance_id + ".wav")
            if not audio.is_file():
                raise FileNotFoundError(f"No FLAC/WAV audio for {utterance_id} in {directory}")
            duration, rate, channels = audio_info(audio)
            if rate != 16000 or channels != 1:
                raise ValueError(f"Expected 16 kHz mono audio, got {rate} Hz/{channels} channels: {audio}")
            # Match the default maximum duration of the FastConformer training recipe.
            if not 0.1 <= duration <= 16.7:
                continue
            entry = {"audio_filepath": str(audio.resolve()), "duration": duration, "text": text}
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            total += duration
            count += 1
            if limit and count >= limit:
                break
    if not count:
        raise RuntimeError(f"No valid audio in {split_dir}")
    tmp.replace(output)
    print(f"{output}: {count} examples, {total / 3600:.2f} hours")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/datasets/openslr"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--train-limit", type=int, default=2000, help="0 = all eligible examples")
    parser.add_argument("--val-limit", type=int, default=100, help="0 = all eligible examples")
    args = parser.parse_args()
    if args.train_limit < 0 or args.val_limit < 0:
        parser.error("limits must be >= 0")
    make_manifest(args.root / "train-clean-100", args.output / "train.jsonl", args.train_limit, 42)
    make_manifest(args.root / "dev-clean", args.output / "val.jsonl", args.val_limit, 43)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import os
import argparse
import json
import torchaudio
from tqdm import tqdm
import torch


def crop_audio(input_path, output_path, start_sec=15, duration_sec=30, target_sr=24000):
    """
    Load audio, resample to target_sr, crop [start_sec, start_sec+duration_sec),
    pad with zeros if shorter, and save.
    """
    waveform, sr = torchaudio.load(input_path)

    # resample to target_sr
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        sr = target_sr

    start_sample = int(start_sec * sr)
    target_len = int(duration_sec * sr)

    if start_sample >= waveform.size(1):
        cropped = waveform.new_zeros((waveform.size(0), target_len))
    else:
        end_sample = start_sample + target_len
        cropped = waveform[:, start_sample:min(end_sample, waveform.size(1))]
        if cropped.size(1) < target_len:
            pad = target_len - cropped.size(1)
            cropped = torch.nn.functional.pad(cropped, (0, pad))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torchaudio.save(output_path, cropped, sr)




def process_dataset(
    deam_audio_dir, manifest_file, output_audio_dir, output_manifest_file
):
    """
    Process the dataset: crop audios and update manifest.
    """
    print(f"Reading manifest: {manifest_file}")
    records = []

    with open(manifest_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    new_manifest = []

    print(f"Processing {len(records)} audio files...")
    for record in tqdm(records, desc="Processing audio"):
        audio_id = str(record["id"])
        input_audio_path = os.path.join(deam_audio_dir, f"{audio_id}.mp3")
        if not os.path.exists(input_audio_path):
            print(f"Warning: audio file not found for id {audio_id}")
            continue

        output_audio_path = os.path.join(output_audio_dir, f"{audio_id}.mp3")
        crop_audio(input_audio_path, output_audio_path)

        # Add new audio_path field
        record["audio_path"] = output_audio_path
        new_manifest.append(record)

    # Save updated manifest
    os.makedirs(os.path.dirname(output_manifest_file), exist_ok=True)
    with open(output_manifest_file, "w", encoding="utf-8") as f:
        for rec in new_manifest:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Processed {len(new_manifest)} records.")
    print(f"Updated manifest saved: {output_manifest_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Crop DEAM audio dataset based on manifest"
    )
    parser.add_argument(
        "--deam_audio_dir",
        required=True,
        help="Path to DEAM audio directory containing id.mp3 files"
    )
    parser.add_argument(
        "--manifest_file",
        default="data/testset_mead_subset.jsonl",
        help="Path to dataset manifest jsonl file (must contain 'id' field)"
    )
    parser.add_argument(
        "--output_audio_dir",
        required=True,
        help="Directory to save cropped audio files"
    )
    parser.add_argument(
        "--output_manifest_file",
        default="data/testset_mead_subset_updated.jsonl",
        help="Path to save updated manifest jsonl file"
    )
    args = parser.parse_args()

    process_dataset(
        args.deam_audio_dir, args.manifest_file, args.output_audio_dir,
        args.output_manifest_file
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Wrapper script: iterate SNGS-* folders under DATA_DIR/<split> and produce the JSON
using the existing `write_json_file_team` module.

Usage:
  python recupJSONSNGS.py --config configs/config.yaml --split test

This reuses the same config keys as the repo scripts.
"""
import os
import argparse
import yaml
import traceback

from write_json_file_team import main as write_main


def process_all(data_dir: str, split: str, specific_video: str | None = None) -> None:
    folder_path = os.path.join(data_dir, split)
    if not os.path.isdir(folder_path):
        print(f"Folder not found: {folder_path}")
        return

    if specific_video:
        vdo_names = [specific_video]
    else:
        # Only SNGS-* directories
        vdo_names = sorted([d for d in os.listdir(folder_path) if d.startswith('SNGS-') and os.path.isdir(os.path.join(folder_path, d))])

    if not vdo_names:
        print(f"No SNGS-* folders found in {folder_path}")
        return

    for vdo_name in vdo_names:
        vdo_path = os.path.join(folder_path, vdo_name)
        # If there are subfolders (clips) inside the video folder, iterate them as the
        # original `write_json_file_team` expects. Otherwise call with the vdo_path.
        subfolders = [f for f in sorted(os.listdir(vdo_path)) if os.path.isdir(os.path.join(vdo_path, f))]
        if not subfolders:
            try:
                print(f"Processing {vdo_name} (no subfolders) -> {vdo_path}")
                write_main(vdo_path, vdo_path, vdo_name)
            except Exception:
                print(f"Error processing {vdo_name}:")
                traceback.print_exc()
        else:
            for folder_name in subfolders:
                vdo_clip_path = os.path.join(vdo_path, folder_name)
                try:
                    print(f"Processing {vdo_name}/{folder_name} -> {vdo_clip_path}")
                    write_main(vdo_clip_path, vdo_path, vdo_name)
                except Exception:
                    print(f"Error processing {vdo_name}/{folder_name}:")
                    traceback.print_exc()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--video", type=str, default=None,
                        help="Process only this video folder (e.g. SNGS-116)")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    data_dir = cfg.get('DATA_DIR', '.')
    process_all(data_dir, args.split, args.video)


if __name__ == '__main__':
    main()

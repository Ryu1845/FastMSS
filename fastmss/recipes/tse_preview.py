# Copyright 2024-2026 Samuele Cornell and FastMSS contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Write a few on-the-fly TSE examples to disk and time the data loader.

python -m fastmss.recipes.tse_preview --out /tmp/preview --num 8 output_dir=... [key=value ...]
"""

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from fastmss.online import build_tse_dataset, collate_tse


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=Path(__file__).parent / "tse/merl.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num", type=int, default=8, help="examples to write")
    parser.add_argument("--bench", type=int, default=0, help="batches of 16 to time")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("overrides", nargs="*", help="config overrides, key=value")
    args = parser.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides)
    )
    cfg.pop("hydra", None)
    dataset = build_tse_dataset(cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "examples.jsonl", "w") as f:
        for i in range(args.num):
            example = dataset[i]
            for key in ("mixture", "target", "enrollment"):
                audio = example.pop(key).numpy()
                sf.write(args.out / f"{i:03d}_{key}.wav", audio, cfg.samplerate)
            f.write(json.dumps({"index": i, **example}) + "\n")
    print(f"Wrote {args.num} examples to {args.out}")

    if args.bench:
        loader = DataLoader(
            dataset, batch_size=16, num_workers=args.workers, collate_fn=collate_tse
        )
        batches = iter(loader)
        next(batches)  # leaves worker start-up out of the timing
        start = time.perf_counter()
        for _ in range(args.bench):
            next(batches)
        rate = args.bench * 16 / (time.perf_counter() - start)
        print(
            f"{rate:.1f} examples/s with {args.workers} workers, "
            f"{rate * cfg.crop_dur:.0f}x real time"
        )


if __name__ == "__main__":
    main()

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
U = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
FILES = {
    "yoloe-26l-seg.pt": U + "yoloe-26l-seg.pt",
    "yoloe-26x-seg.pt": U + "yoloe-26x-seg.pt",
    "clip_b32_datacomp.ts": U + "clip_b32_datacomp.ts",
    "mobileclip2_b.ts": U + "mobileclip2_b.ts",
    "midas_v21_small_256.pt": "https://github.com/isl-org/MiDaS/releases/download/v2_1/midas_v21_small_256.pt",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    (ROOT / "weights").mkdir(exist_ok=True)
    for name, url in FILES.items():
        if a.cpu and name == "yoloe-26x-seg.pt":
            continue
        dst = ROOT / "weights" / name
        if dst.exists():
            print(f"ok       {name}")
            continue
        print(f"download {name} ...", end=" ", flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
        print(f"{dst.stat().st_size / 1e6:.0f} MB")
    sys.exit(0)

if __name__ == "__main__":
    main()

"""Measure how long one prediction takes and how much memory the app needs.

Usage:
    python benchmark.py path/to/photo.jpg
Run it on the same kind of machine you deploy on, and report the numbers in your user guide.
"""
import argparse
import statistics
import sys
import time

from PIL import Image

from classifier import load_bundle, run_prediction
from embed import ClipEmbedder


def peak_memory_mb():
    try:
        import resource
    except ImportError:   # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--model", default="model.joblib")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    start = time.perf_counter()
    bundle = load_bundle(args.model)
    embedder = ClipEmbedder(bundle["clip_model"])
    print(f"Startup (loading model files): {time.perf_counter() - start:.1f} s")

    image = Image.open(args.image)
    run_prediction(image, embedder, bundle)   # warm-up run, not timed
    times = []
    for _ in range(args.runs):
        t = time.perf_counter()
        run_prediction(image, embedder, bundle)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    print(f"Per prediction over {args.runs} runs: median {statistics.median(times):.0f} ms, "
          f"95th percentile {times[int(0.95 * (len(times) - 1))]:.0f} ms")
    memory = peak_memory_mb()
    print(f"Peak memory: {memory:.0f} MB" if memory else "Peak memory: not available on this system")


if __name__ == "__main__":
    main()

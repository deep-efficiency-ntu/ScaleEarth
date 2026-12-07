"""Run ScaleEarth on the four demo images of assets/demo.

    python examples/demo.py --base_model ckpt --adapter ckpt/adapter

Every question is asked twice: without metadata (SSE-U estimates the scale) and with the
ground sampling distance of the sensor. Results are printed and written to --out as JSON.
"""
import argparse
import json
import os

from scaleearth.infer import answer, load

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHORT = "\nAnswer the question using a single word or phrase."
DEMO = [  # image, GSD of the sensor in metres, questions
    ("residential_0.15m.png", 0.15, ["Is there a residential building?" + SHORT,
                                     "How many residential buildings are visible?" + SHORT,
                                     "Describe this image in one sentence."]),
    ("parking_0.15m.png", 0.15, ["Is a parking lot present?" + SHORT,
                                 "What is next to the parking lot?"]),
    ("coast_10m.png", 10.0, ["Is there a water area?" + SHORT,
                             "Is it a rural or an urban area?" + SHORT]),
    ("farmland_10m.png", 10.0, ["Describe this image in one sentence."]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--images", default=os.path.join(HERE, "assets", "demo"))
    ap.add_argument("--out", default="demo_results.json")
    args = ap.parse_args()
    model, processor = load(args.base_model, args.adapter)
    results = []
    for name, gsd, questions in DEMO:
        path = os.path.join(args.images, name)
        for q in questions:
            free = answer(model, processor, [path], q, max_new_tokens=96)
            given = answer(model, processor, [path], q, gsd=gsd, max_new_tokens=96)
            results.append({"image": name, "sensor_gsd": gsd, "question": q.replace(SHORT, ""),
                            "no_metadata": free, "gsd_given": given})
            print(f"[{name}] {q.replace(SHORT, '')}\n    no metadata: {free['answer']}   "
                  f"(SSE-U estimate {free.get('sse_gsd', float('nan')):.2f} m, sigma {free.get('sse_sigma', float('nan')):.2f})\n"
                  f"    GSD {gsd} m:  {given['answer']}", flush=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()

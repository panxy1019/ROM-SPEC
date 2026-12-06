"""Dispatch a matched student intervention only after a measured teacher-path gain."""

import argparse
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase5.shared_data_index import checked


MIN_GAIN = 0.25


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("calibration", type=Path)
    args = cli.parse_args()
    filename = "shared_context_calibration.json"
    data = checked(args.calibration, filename)
    routes = {}
    for name in ("dspark", "eagle"):
        late = data["scopes"][name].get("late_512")
        if late is None:
            routes[name] = dict(promote=False, evidence="No paired development anchors after 512 output tokens")
            continue
        contrast = late["contrasts"]["joint512_minus_pod512"]
        routes[name] = dict(
            promote=bool(contrast["ci95"] and contrast["ci95"][0] > 0 and contrast["estimate"] >= MIN_GAIN),
            new_A=late["A"]["joint512"], control_A=late["A"]["pod512"],
            contrast=contrast,
        )
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "context_promotion.json", dict(
        minimum_development_effect=MIN_GAIN, contrast="shared response vs ordinary rank512 POD at output >=512",
        calibration_sha256=file_digest(args.calibration / filename), routes=routes,
    ))
    print(routes, flush=True)


if __name__ == "__main__":
    main()

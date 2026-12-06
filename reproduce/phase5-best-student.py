"""Select a real trained checkpoint using the frozen early and late development acceptance score."""

from hashlib import sha256
import json
from pathlib import Path
import sys


def choices(directory):
    summary=json.loads((directory/"student_fit.json").read_text(encoding="utf-8"))
    if (directory/"status").read_text().strip()!="passed":
        raise ValueError("The split or optimization budget has not completed")
    for name,arm in summary["arms"].items():
        curves=arm["curves"]
        values=next(row["eval"] for row in curves if row["step"]==arm["best_step"])
        score=.4*values["all"]["A"]+.6*values.get("late_128",values["all"])["A"]
        checkpoint=directory/f"{name}-best.pt"
        yield score, checkpoint, arm["weights_sha256"]


if __name__=="__main__":
    options=[candidate for name in sys.argv[1:] for candidate in choices(Path(name))]
    _, checkpoint, expected = max(options, key=lambda option: option[0])
    digest = sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Selected checkpoint bytes differ from the training receipt: {checkpoint}")
    print(checkpoint)

"""Assemble and audit the ICML manuscript's editable source archive."""
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1] / "results/paper_artifacts/icml_latex"


def source_files():
    todo = ["main.tex"]
    names = {"README.md", "references.bib", "icml2027.bst", "icml2027.sty",
             "algorithm.sty", "algorithmic.sty", "fancyhdr.sty", "build_icml.sh"}
    labels = []
    refs = set()
    cites = set()
    while todo:
        name = todo.pop()
        if name in names:
            continue
        names.add(name)
        text = (ROOT / name).read_text()
        for child in re.findall(r"\\input\{([^}]+)\}", text):
            todo.append(child if child.endswith(".tex") else child + ".tex")
        names.update(re.findall(r"\\includegraphics(?:\[[^]]+\])?\{([^}]+)\}", text))
        labels.extend(re.findall(r"\\label\{([^}]+)\}", text))
        refs.update(re.findall(r"\\(?:eqref|ref)\{([^}]+)\}", text))
        for group in re.findall(r"\\cite[pt]?\{([^}]+)\}", text):
            cites.update(k.strip() for k in group.split(","))
    bib = (ROOT / "references.bib").read_text()
    keys = re.findall(r"@\w+\{([^,\s]+),", bib)
    if len(keys) != len(set(keys)) or cites != set(keys):
        raise ValueError(f"Citation mismatch {cites.symmetric_difference(keys)}")
    if len(labels) != len(set(labels)) or not refs.issubset(labels):
        raise ValueError(f"Label mismatch {refs.difference(labels)}")
    for n in names:
        dest = (ROOT / n).resolve()
        if ROOT not in dest.parents or not dest.is_file():
            raise ValueError(f"Missing or external dependency: {n}")
    return names, keys, labels


def main():
    names, keys, labels = source_files()
    dest = ROOT / "rom_spec_icml_source.zip"
    temp = dest.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
        for f in sorted(names):
            archive.write(ROOT / f, arcname=f)
    with ZipFile(temp) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != names:
            raise ValueError("Archive integrity check failed")
        for n in names:
            if archive.read(n) != (ROOT / n).read_bytes():
                raise ValueError(f"Archive drift at {n}")
    temp.replace(dest)
    print(f"{len(names)} source files; {len(keys)} references; {len(labels)} unique labels")


if __name__ == "__main__":
    main()

"""Compare the same cache alternatives on independent local Python source tasks."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
from sysconfig import get_path

import torch

from aux_target_bank import ROOT, digest
from eagle_cache_far_4090 import LENGTHS, generate, measure


OUT = ROOT / "eagle_cache_source_4090"
MODULES = (
    "argparse", "ast", "configparser", "dataclasses", "datetime", "difflib", "doctest",
    "enum", "inspect", "locale", "mailbox", "optparse", "pathlib", "pydoc",
    "shutil", "tarfile", "threading", "turtle", "typing", "zipfile",
)
QUESTIONS = (
    "Begin by quoting its parameters in declaration order, and explain how defaults affect one example call.",
    "Write a short usage note with a call signature, the required arguments and the optional arguments.",
    "Distinguish positional and keyword parameters. Give a direct example call and explain the binding.",
    "List the parameters as an ordered JSON array, then explain the role of the first two parameters.",
)
SLOT = "AUX_STDLIB_SOURCE_93302"


def source_inputs(tokenizer, limit):
    folder = Path(get_path("stdlib"))
    selected = 0
    for name in sorted(MODULES, key=lambda n: sha256(f"source-kv-v1/{n}".encode()).digest()):
        path = folder / f"{name}.py"
        body = path.read_text(encoding="utf-8")
        lines = body.splitlines(keepends=True)
        for node in ast.walk(ast.parse(body)):
            if (not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    or node.name.startswith("_") or node.body[0].lineno > node.lineno + 20
                    or len(lines) - node.lineno < 360):
                continue
            args = tuple(p.arg for p in
                         (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs))
            if not 2 <= len(args) <= 9 or node.args.vararg or node.args.kwarg:
                continue
            question = QUESTIONS[selected % len(QUESTIONS)]
            text = (f"Here is an excerpt of Python's {name} module beginning at a declaration.\n{SLOT}\n"
                    f"Use only the declaration of {node.name} at the very start of the excerpt. "
                    f"{question}")
            rendered = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                                     enable_thinking=False, add_generation_prompt=True)
            prefix, suffix = (tokenizer.encode(part, add_special_tokens=False)
                              for part in rendered.split(SLOT))
            requested = [n-len(prefix)-len(suffix) for n in LENGTHS]
            raw = tokenizer.encode("".join(lines[node.lineno-1:]), add_special_tokens=False)
            header = tokenizer.encode("".join(lines[node.lineno-1:node.body[0].lineno-1]),
                                      add_special_tokens=False)
            if len(raw) < max(requested) or len(header) > min(requested):
                continue
            meta = dict(module=name, function=node.name, declaration=node.lineno,
                        source_sha256=digest(path), reference=args, question=question)
            order = list(zip(LENGTHS, requested, strict=True))
            if selected % 2:
                order.reverse()
            for size, take in order:
                yield name, size, prefix + raw[:take] + suffix, meta
            selected += 1
            break
        if selected == limit:
            return
    raise ValueError(f"Only {selected} independent local source modules meet the long-context contract")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "measure", "all"))
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.examples < 2 or args.trials < 1:
        parser.error("Need independent paired sources and positive trials")
    if args.action in ("all", "generate"):
        generate(args.examples, OUT, source_inputs,
                 "Independent local Python standard-library source files. Exact-length prefixes share the opening declaration.")
        torch.cuda.empty_cache()
    if args.action in ("all", "measure"):
        measure(args.trials, OUT)


if __name__ == "__main__":
    main()

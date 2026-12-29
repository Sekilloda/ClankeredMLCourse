"""Build and test one lesson.

    python tools/build_lesson.py lessons/01_fit_predict_check

Reads lesson.src and writes two notebooks next to it:
    lesson.ipynb          to work through (tasks left blank, no outputs)
    lesson_solved.ipynb   tasks filled in, executed from a clean start

Then it checks that every deliberate mistake in tests.py is caught by a check cell, that the
blank notebook stops at the first unfinished task, and that the text's claims hold for several seeds.

lesson.src: '%%% md' and '%%% code' start cells. In code cells, '#@blank', '#@solution' (or
'#@solution nohint') and '#@end' mark the two versions of a task. '#@setup' (or '#@setup torch')
expands to the shared imports and plot style. A cell starting with '#@slow' is skipped when testing
deliberate mistakes. tests.py may set SEEDS (default: ten).
"""
import contextlib, importlib.util, io, os, sys, textwrap, time
from pathlib import Path

import nbformat as nbf

SETUP = """import numpy as np
import matplotlib.pyplot as plt

SEED = 0
rng = np.random.default_rng(SEED)

BLUE, ORANGE, AQUA, PURPLE, GREY, INK = "#257de0", "#f47230", "#00b894", "#8e5bd0", "#666666", "#191919"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.titlelocation": "left", "axes.titlesize": 11, "text.color": INK, "axes.axisbelow": True,
    "grid.color": "#eeeeee", "legend.frameon": False, "lines.linewidth": 2,
})"""
SETUP_TORCH = """
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(SEED)"""


def parse(text):
    cells, kind, buf = [], None, []
    for line in text.splitlines() + ["%%% end"]:
        if line.startswith("%%% "):
            if kind:
                cells.append((kind, "\n".join(buf).strip("\n")))
            kind, buf = line[4:].strip(), []
        else:
            buf.append(line)
    return cells


def split_task(code):
    """Return (blank version, solved version, hint to show or None)."""
    code = code.replace("#@setup torch", SETUP + SETUP_TORCH).replace("#@setup", SETUP)
    blank, solved, hint, mode, show = [], [], [], "both", False
    for line in code.splitlines():
        tag = line.strip()
        if tag == "#@blank": mode = "blank"
        elif tag.startswith("#@solution"): mode, show = "solution", "nohint" not in tag
        elif tag == "#@end": mode = "both"
        else:
            if mode in ("both", "blank"): blank.append(line)
            if mode in ("both", "solution"): solved.append(line)
            if mode == "solution": hint.append(line)
    return "\n".join(blank), "\n".join(solved), (textwrap.dedent("\n".join(hint)) if show else None)


def notebook(cells, solved):
    nb = nbf.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, (kind, body) in enumerate(cells):
        if kind == "md":
            new = [nbf.v4.new_markdown_cell(body)]
        else:
            blank, full, hint = split_task(body)
            blank, full = blank.replace("#@slow\n", ""), full.replace("#@slow\n", "")
            new = [nbf.v4.new_code_cell(full if solved else blank)]
            if hint and not solved:
                new.append(nbf.v4.new_markdown_cell(
                    f"<details><summary>Solution (try first)</summary>\n\n```python\n{hint}\n```\n\n</details>"))
        for c in new:
            c["id"] = f"cell-{i}-{len(nb.cells)}"
            nb.cells.append(c)
    return nb


def run(codes):
    """Run code cells in one namespace. Returns (namespace, index of failing cell or None, error)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = {"__name__": "__main__"}
    for i, code in enumerate(codes):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code, f"cell {i}", "exec"), ns)
        except Exception as e:
            return ns, i, e
        finally:
            plt.close("all")
    return ns, None, None


def main(folder):
    folder, ok = Path(folder).resolve(), True
    os.chdir(folder); sys.path.insert(0, str(folder))      # lessons read ../data
    cells = parse((folder / "lesson.src").read_text())
    spec = importlib.util.spec_from_file_location("lesson_tests", folder / "tests.py")
    tests = importlib.util.module_from_spec(spec); spec.loader.exec_module(tests)
    blanks = [split_task(b)[0] for k, b in cells if k == "code"]
    fulls = [split_task(b)[1] for k, b in cells if k == "code"]

    nbf.write(notebook(cells, False), folder / "lesson.ipynb")
    from nbclient import NotebookClient
    solved, t = notebook(cells, True), time.time()
    NotebookClient(solved, timeout=3600, kernel_name="python3").execute()
    nbf.write(solved, folder / "lesson_solved.ipynb")
    print(f"solved notebook: ran from a clean start in {time.time() - t:.0f} s")

    _, i, e = run(blanks)
    good = i is not None and isinstance(e, AssertionError) and "write task" in str(e).lower()
    ok &= good
    print(f"blank notebook stops at the first task: {'yes' if good else 'NO'} ({e})")

    for name, old, new in tests.MUTANTS:
        assert sum(old in c for c in fulls) == 1, f"mutant '{name}' does not match exactly one cell"
        _, i, e = run(["" if c.startswith("#@slow") else c.replace(old, new) for c in fulls])
        caught = isinstance(e, (AssertionError, IndexError, ValueError, RuntimeError)) and i is not None and "# Check" in fulls[i]
        ok &= caught
        print(f"  mistake caught: {'yes' if caught else 'NO '}  {name}" + ("" if caught else f"  -> cell {i}: {e!r}"))

    failed, SEEDS = {}, getattr(tests, "SEEDS", range(10))
    for seed in SEEDS:
        ns, i, e = run([c.replace("SEED = 0", f"SEED = {seed}") for c in fulls])
        assert i is None, f"seed {seed}: cell {i} failed: {e!r}"
        for name, holds in tests.claims(ns):
            failed.setdefault(name, [])
            if not holds: failed[name].append(seed)
    for name, seeds in failed.items():
        ok &= not seeds
        print(f"  claim holds for {len(SEEDS) - len(seeds)}/{len(SEEDS)} seeds: {name}" + (f"  FAILS for {seeds}" if seeds else ""))
    print("ALL PASSED" if ok else "SOMETHING FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

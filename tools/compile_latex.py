#!/usr/bin/env python3
"""
LaTeX Compilation & Auxiliary Cleanup Pipeline for Course Materials.

Discovers all .tex files across course_materials/, compiles them to PDF using
the best available engine (tectonic, latexmk, pdflatex, or xelatex), verifies
that every document produces a valid non-empty PDF, and deletes all auxiliary
intermediate files (.aux, .log, .out, .toc, .fls, etc.), preserving strictly
the source .tex and generated .pdf files.

Usage:
    python tools/compile_latex.py [--stage stage_00] [--file path/to/file.tex] [--clean-only] [--force] [--verbose]
"""

import os
import sys
import shutil
import argparse
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional

# File extensions considered temporary/auxiliary
TEMP_EXTENSIONS = {
    ".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk",
    ".synctex.gz", ".synctex", ".bbl", ".blg", ".nav", ".snm",
    ".vrb", ".xdv", ".dvi", ".brf", ".idx", ".ilg", ".ind",
    ".lof", ".lot", ".run.xml", "-blx.bib"
}


def find_latex_compiler() -> Tuple[str, str]:
    """
    Locates the best available LaTeX compiler on the system.
    Returns a tuple (compiler_type, executable_path).
    """
    # 1. Check tectonic (preferred modern self-contained compiler)
    tectonic_paths = [
        shutil.which("tectonic"),
        "/opt/homebrew/bin/tectonic",
        "/usr/local/bin/tectonic",
        os.path.expanduser("~/.cargo/bin/tectonic"),
    ]
    for p in tectonic_paths:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return "tectonic", p

    # 2. Check latexmk
    latexmk_paths = [
        shutil.which("latexmk"),
        "/Library/TeX/texbin/latexmk",
        "/opt/homebrew/bin/latexmk",
        "/usr/local/bin/latexmk",
    ]
    for p in latexmk_paths:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return "latexmk", p

    # 3. Check pdflatex
    pdflatex_paths = [
        shutil.which("pdflatex"),
        "/Library/TeX/texbin/pdflatex",
        "/opt/homebrew/bin/pdflatex",
        "/usr/local/bin/pdflatex",
    ]
    for p in pdflatex_paths:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return "pdflatex", p

    # 4. Check xelatex
    xelatex_paths = [
        shutil.which("xelatex"),
        "/Library/TeX/texbin/xelatex",
        "/opt/homebrew/bin/xelatex",
        "/usr/local/bin/xelatex",
    ]
    for p in xelatex_paths:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return "xelatex", p

    raise RuntimeError(
        "No LaTeX compiler found (checked tectonic, latexmk, pdflatex, xelatex).\n"
        "Please ensure a compiler is installed and in PATH."
    )


def clean_temp_files(root_dir: Path) -> List[Path]:
    """
    Removes all auxiliary compilation files under root_dir,
    leaving only .tex, .pdf, and other core files intact.
    """
    removed_files = []
    for path in root_dir.rglob("*"):
        if path.is_file():
            # Check if extension is temporary
            if path.suffix.lower() in TEMP_EXTENSIONS:
                try:
                    path.unlink()
                    removed_files.append(path)
                except Exception as e:
                    print(f"  [WARN] Failed to delete {path}: {e}", file=sys.stderr)
            # Check for hidden/temp files like .synctex.gz
            elif path.name.endswith(".synctex.gz"):
                try:
                    path.unlink()
                    removed_files.append(path)
                except Exception as e:
                    print(f"  [WARN] Failed to delete {path}: {e}", file=sys.stderr)
    return removed_files


def compile_tex_file(
    tex_path: Path,
    compiler_type: str,
    compiler_bin: str,
    force: bool = False,
    verbose: bool = False
) -> Tuple[bool, str, Optional[Path]]:
    """
    Compiles a single .tex file to PDF.
    Returns (success, message, pdf_path).
    """
    tex_dir = tex_path.parent
    pdf_path = tex_dir / f"{tex_path.stem}.pdf"

    # Skip if already compiled and newer than .tex (unless force=True)
    if not force and pdf_path.exists() and pdf_path.stat().st_size > 0:
        if pdf_path.stat().st_mtime >= tex_path.stat().st_mtime:
            size_kb = pdf_path.stat().st_size / 1024
            return True, f"Up to date ({size_kb:.1f} KB)", pdf_path

    # Construct compilation command based on compiler
    if compiler_type == "tectonic":
        # Tectonic outputs directly into output-dir and handles passes automatically
        cmd = [
            compiler_bin,
            "-o", str(tex_dir),
            str(tex_path)
        ]
    elif compiler_type == "latexmk":
        cmd = [
            compiler_bin,
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={tex_dir}",
            str(tex_path)
        ]
    elif compiler_type in ("pdflatex", "xelatex"):
        cmd = [
            compiler_bin,
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={tex_dir}",
            str(tex_path)
        ]
    else:
        return False, f"Unsupported compiler type: {compiler_type}", None

    try:
        # Run first pass
        res = subprocess.run(
            cmd,
            cwd=str(tex_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180
        )

        # For pdflatex/xelatex, run a second pass if cross-references or TOC exist
        if res.returncode == 0 and compiler_type in ("pdflatex", "xelatex"):
            res = subprocess.run(
                cmd,
                cwd=str(tex_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180
            )

        if res.returncode != 0:
            error_preview = "\n".join(
                [line for line in res.stdout.splitlines() if "!" in line or "error" in line.lower()][-10:]
            )
            if verbose:
                print(f"\n--- Output for {tex_path.name} ---\n{res.stdout}\n--- End Output ---")
            return False, f"Compiler exited with code {res.returncode}. Log snippet:\n{error_preview}", None

        # Verify that output PDF exists and is non-empty
        if not pdf_path.exists():
            return False, f"Compilation finished but output PDF was not found at {pdf_path}", None
        
        pdf_size = pdf_path.stat().st_size
        if pdf_size == 0:
            return False, "Output PDF is 0 bytes (empty file)", None

        size_kb = pdf_size / 1024
        return True, f"Compiled successfully ({size_kb:.1f} KB)", pdf_path

    except subprocess.TimeoutExpired:
        return False, "Compilation timed out after 180 seconds", None
    except Exception as e:
        return False, f"Unexpected exception: {e}", None


def main():
    parser = argparse.ArgumentParser(
        description="Compile LaTeX course materials to PDF and clean temporary auxiliary files."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        help="Specific stage to compile (e.g. stage_00, stage_01). If omitted, processes all stages."
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Compile a single specific .tex file."
    )
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help="Only clean intermediate auxiliary files without running compilation."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recompilation even if PDF exists and is up to date."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed compiler output and error traces."
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    materials_dir = project_root / "course_materials"

    if not materials_dir.exists():
        print(f"[ERROR] Course materials directory not found at {materials_dir}", file=sys.stderr)
        sys.exit(1)

    # 1. Clean-only mode
    if args.clean_only:
        target_dir = materials_dir
        if args.stage:
            matched = [d for d in materials_dir.iterdir() if d.is_dir() and (d.name == args.stage or d.name.startswith(args.stage) or args.stage in d.name)]
            if matched:
                target_dir = matched[0]
            else:
                print(f"[ERROR] Stage directory matching '{args.stage}' not found in {materials_dir}", file=sys.stderr)
                sys.exit(1)
        print(f"[CLEAN] Scanning and cleaning auxiliary files under {target_dir}...")
        removed = clean_temp_files(target_dir)
        print(f"[DONE] Removed {len(removed)} temporary files.")
        sys.exit(0)

    # 2. Identify compiler
    try:
        compiler_type, compiler_bin = find_latex_compiler()
        print(f"[SETUP] Using LaTeX compiler: {compiler_type} ({compiler_bin})")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    # 3. Discover .tex files
    if args.file:
        candidate = Path(args.file).resolve()
        if not candidate.exists():
            print(f"[ERROR] Specified file does not exist: {candidate}", file=sys.stderr)
            sys.exit(1)
        tex_files = [candidate]
    else:
        search_root = materials_dir
        if args.stage:
            matched = [d for d in materials_dir.iterdir() if d.is_dir() and (d.name == args.stage or d.name.startswith(args.stage) or args.stage in d.name)]
            if matched:
                search_root = matched[0]
            else:
                print(f"[ERROR] Stage directory matching '{args.stage}' not found in {materials_dir}", file=sys.stderr)
                sys.exit(1)
        # Find all .tex files recursively, excluding any backup/hidden files
        tex_files = sorted([
            p for p in search_root.rglob("*.tex")
            if not p.name.startswith(".") and not p.name.startswith("#")
        ])

    if not tex_files:
        print(f"[INFO] No .tex files found to compile.")
        sys.exit(0)

    print(f"[START] Discovered {len(tex_files)} LaTeX document(s) to compile.")
    print("=" * 80)

    success_count = 0
    fail_count = 0
    compiled_pdfs = []

    for idx, tex_path in enumerate(tex_files, 1):
        rel_path = tex_path.relative_to(project_root)
        print(f"[{idx:02d}/{len(tex_files):02d}] Compiling: {rel_path} ...", end=" ", flush=True)

        success, msg, pdf_path = compile_tex_file(
            tex_path=tex_path,
            compiler_type=compiler_type,
            compiler_bin=compiler_bin,
            force=args.force,
            verbose=args.verbose
        )

        if success:
            print(f"[PASS] {msg}")
            success_count += 1
            if pdf_path:
                compiled_pdfs.append(pdf_path)
        else:
            print(f"[FAIL]")
            print(f"       Reason: {msg}")
            fail_count += 1

    print("=" * 80)

    # 4. Cleanup auxiliary files
    print("[CLEAN] Purging intermediate auxiliary files (.aux, .log, .out, .toc, etc.) ...")
    search_root = materials_dir if not args.stage else materials_dir / args.stage
    removed = clean_temp_files(search_root)
    print(f"[CLEAN] Deleted {len(removed)} temporary files. Preserved only .tex and .pdf files.")

    # 5. Final summary
    print("=" * 80)
    print(f"[SUMMARY] Total: {len(tex_files)} | Passed: {success_count} | Failed: {fail_count} | Temp Cleaned: {len(removed)}")

    if fail_count > 0:
        print(f"[ALERT] {fail_count} file(s) failed compilation. Inspect logs above.", file=sys.stderr)
        sys.exit(1)
    else:
        print("[SUCCESS] All LaTeX course materials compiled to PDF with clean directories!")
        sys.exit(0)


if __name__ == "__main__":
    main()

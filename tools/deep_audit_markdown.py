import re
from pathlib import Path

tex_files = sorted(list(Path("course_materials").rglob("*.tex")))

patterns = {
    "markdown_heading": re.compile(r"^(#{1,6}\s+.*)"),
    "markdown_bullet": re.compile(r"^(\s*[-*+]\s+[A-Za-z].*)"),
    "markdown_num_list": re.compile(r"^(\s*\d+\.\s+[A-Za-z].*)"),
    "markdown_link": re.compile(r"(\[[^\]]+\]\([^)]+\))"),
    "markdown_code_fence": re.compile(r"(```.*)"),
    "markdown_inline_code": re.compile(r"(`[^`\n]+`)"),
    "markdown_blockquote": re.compile(r"^(\s*>\s+.*)"),
    "markdown_bold": re.compile(r"(\*\*[^*]+\*\*)"),
    "markdown_italic": re.compile(r"(^|[\s(])\*([a-zA-Z0-9 ,.()_/-]+)\*([)\s,.:;!?]|$)"),
    "markdown_table": re.compile(r"^(\s*\|.*\|.*)"),
}

found_any = False
for tf in tex_files:
    text = tf.read_text(encoding="utf-8")
    lines = text.splitlines()
    file_issues = []
    
    in_verbatim = False
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if "\\begin{verbatim}" in line or "\\begin{lstlisting}" in line:
            in_verbatim = True
            continue
        if "\\end{verbatim}" in line or "\\end{lstlisting}" in line:
            in_verbatim = False
            continue
        if in_verbatim or stripped.startswith("%"):
            continue
            
        line_clean = line.replace(r"\$", "__DOLLAR__")
        parts = line_clean.split("$")
        text_segments = parts[0::2]
        non_math_line = " ".join(text_segments)
        
        for name, pat in patterns.items():
            if name in ["markdown_heading", "markdown_bullet", "markdown_num_list", "markdown_blockquote", "markdown_table"]:
                m = pat.search(line)
                if m and not stripped.startswith("\\"):
                    file_issues.append((i, name, m.group(0).strip()))
            elif name in ["markdown_bold", "markdown_italic", "markdown_inline_code", "markdown_link", "markdown_code_fence"]:
                for m in pat.finditer(non_math_line):
                    if name == "markdown_inline_code":
                        val = m.group(1)
                        # LaTeX quotation `word'
                        if val.endswith("'") or val.endswith("''"):
                            continue
                    file_issues.append((i, name, m.group(0).strip()))
                    
    if file_issues:
        found_any = True
        print(f"=== {tf} ===")
        for line_no, name, match in file_issues:
            print(f"  Line {line_no:4d} [{name}]: {match[:80]}")
        print()

if not found_any:
    print("NO markdown artifacts found across any .tex files!")

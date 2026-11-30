#!/usr/bin/env python3
"""Render a manuscript into the one-column .docx used for journal submission.

The IEEE/Elsevier source is LaTeX with two custom macros and vector figures,
so a plain pandoc run leaves ``\\code{...}`` markers and cannot embed PDF
graphics.  This script flattens the macros, swaps the vector figures for the
300 DPI PNGs that sit next to them, and then converts with pandoc using the
previous .docx as the reference document, which keeps the styles, the running
header and the page footer of the existing submission file.

Usage::

    python scripts/make_submission_docx.py \
        --tex drafts/haga_causal_scopus_v3.tex \
        --output drafts/haga_causal_scopus_v3_1col.docx
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

MACROS = {
    "code": r"\texttt{%s}",
    "pending": "[PENDING: %s]",
}


def expand_macro(text: str, name: str, template: str) -> str:
    """Replace every ``\\name{...}`` with its expansion, honouring nesting."""
    marker = f"\\{name}{{"
    out: list[str] = []
    index = 0
    while True:
        start = text.find(marker, index)
        if start < 0:
            out.append(text[index:])
            break
        out.append(text[index:start])
        cursor = start + len(marker)
        depth = 1
        while cursor < len(text) and depth:
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
            cursor += 1
        if depth:
            raise SystemExit(f"unbalanced \\{name}{{...}} at offset {start}")
        out.append(template % text[start + len(marker):cursor - 1])
        index = cursor
    return "".join(out)


def flatten(source: str) -> str:
    """Expand the custom macros and point the figures at the PNG variants."""
    for name, template in MACROS.items():
        source = expand_macro(source, name, template)
    source = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\.pdf\}",
                    r"\\includegraphics{\1.png}", source)
    return source


def find_pandoc(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = shutil.which("pandoc")
    if found:
        return found
    try:
        import pypandoc
        return str(pypandoc.get_pandoc_path())
    except Exception:
        pass
    raise SystemExit("pandoc not found: install pypandoc_binary or pass --pandoc")


def strip_media(reference: Path, target: Path) -> None:
    """Copy a reference .docx without its images (pandoc adds its own)."""
    import re
    import zipfile

    with zipfile.ZipFile(reference) as source:
        names = source.namelist()
        rels_name = "word/_rels/document.xml.rels"
        rels = source.read(rels_name).decode("utf-8") if rels_name in names else ""
        dropped = set(re.findall(r'Id="([^"]+)"[^>]*Target="media/[^"]+"', rels))
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as sink:
            for item in source.infolist():
                if item.filename.startswith("word/media/"):
                    continue
                data = source.read(item.filename)
                if item.filename == rels_name and dropped:
                    for identifier in dropped:
                        data = re.sub(rf'<Relationship[^>]*Id="{identifier}"[^>]*/>', "", data.decode("utf-8")).encode("utf-8")
                sink.writestr(item, data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tex", type=Path, required=True, help="LaTeX source")
    parser.add_argument("--output", type=Path, required=True, help="Target .docx")
    parser.add_argument("--reference-doc", type=Path,
                        help="Reference .docx for styles/header/footer (default: the output file)")
    parser.add_argument("--pandoc", help="pandoc binary")
    parser.add_argument("--csl", type=Path, help="Citation style (default: refs.csl next to the source)")
    parser.add_argument("--bibliography", type=Path,
                        help="BibTeX file (default: refs.bib next to the source)")
    parser.add_argument("--keep-tex", action="store_true", help="Keep the flattened LaTeX next to the output")
    arguments = parser.parse_args(argv)

    tex_path = arguments.tex.resolve()
    output = arguments.output.resolve()
    if not tex_path.is_file():
        raise SystemExit(f"missing source: {tex_path}")

    pandoc = find_pandoc(arguments.pandoc)
    reference = (arguments.reference_doc or output).resolve()

    flattened = flatten(tex_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as work:
        flat_tex = Path(work) / f"{tex_path.stem}_flat.tex"
        flat_tex.write_text(flattened, encoding="utf-8")
        command = [pandoc, str(flat_tex), "--from=latex", "--to=docx",
                   "--resource-path", f"{tex_path.parent}:{tex_path.parent / 'figures_v3'}",
                   "-o", str(output)]
        bibliography = (arguments.bibliography or tex_path.parent / "refs.bib").resolve()
        csl = (arguments.csl or tex_path.parent / "refs.csl").resolve()
        if bibliography.is_file() and csl.is_file():
            command += ["--citeproc", "--bibliography", str(bibliography), "--csl", str(csl),
                        "--metadata", "reference-section-title=References"]
        elif not (arguments.bibliography or arguments.csl):
            print("note: no bibliography/citation style found; citations will be dropped",
                  file=sys.stderr)
        if reference.is_file():
            reference_copy = Path(work) / "reference.docx"
            strip_media(reference, reference_copy)
            command += ["--reference-doc", str(reference_copy)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            print(result.stdout)
            print(result.stderr, file=sys.stderr)
            raise SystemExit(f"pandoc failed with code {result.returncode}")
        if arguments.keep_tex:
            shutil.copy2(flat_tex, output.with_suffix(".flat.tex"))

    print(f"wrote {output} ({output.stat().st_size / 1e6:.2f} MB) with pandoc {pandoc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Build a clean, arXiv AutoTeX-compliant source tarball:
  dist/unraveling-quantum-mpemba-arxiv.tar.gz

Includes ONLY:
  - main.tex (verified to contain \\pdfoutput=1 in the first 5 lines and zero email leaks)
  - main.bbl (precompiled BibTeX output required by arXiv AutoTeX for REVTeX 4.2)
  - figures/fig1_schematic_and_invariance.pdf ... fig5_experimental_circuit_qed.pdf

Excludes main.pdf, .bib, .log, .aux, and hidden macOS metadata files.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
DIST_DIR = ROOT / "dist"


def build_bundle() -> Path:
    main_tex = PAPER_DIR / "main.tex"
    main_bbl = PAPER_DIR / "main.bbl"
    fig_dir = PAPER_DIR / "figures"

    if not main_tex.exists():
        raise FileNotFoundError("paper/main.tex not found")
    if not main_bbl.exists():
        raise FileNotFoundError(
            "paper/main.bbl not found; compile with `tectonic -X compile main.tex --keep-intermediates --reruns 3` first."
        )

    tex_head = "\n".join(main_tex.read_text(encoding="utf-8").splitlines()[:5])
    if r"\pdfoutput=1" not in tex_head:
        raise ValueError("main.tex must declare \\pdfoutput=1 in the first 5 lines for arXiv AutoTeX.")

    tex_full = main_tex.read_text(encoding="utf-8")
    if "@" in tex_full and "gmail.com" in tex_full.lower():
        raise ValueError("Email address detected in main.tex; omit personal email per submission settings.")

    figs = sorted(fig_dir.glob("fig*.pdf"))
    if len(figs) != 5:
        raise ValueError(f"Expected 5 figure PDFs in {fig_dir}, found {len(figs)}")

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_tar = DIST_DIR / "unraveling-quantum-mpemba-arxiv.tar.gz"

    def clean_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = "root"
        ti.gname = "root"
        return ti

    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(main_tex, arcname="main.tex", filter=clean_tarinfo)
        tf.add(main_bbl, arcname="main.bbl", filter=clean_tarinfo)
        for fp in figs:
            tf.add(fp, arcname=f"figures/{fp.name}", filter=clean_tarinfo)
        # Include official arXiv 00README.json to explicitly select pdflatex and toplevel main.tex
        readme_json = (
            '{\n  "sources": [{"filename": "main.tex", "usage": "toplevel"}],\n'
            '  "process": {"compiler": "pdflatex"}\n}\n'
        ).encode("utf-8")
        import io
        ti = tarfile.TarInfo(name="00README.json")
        ti.size = len(readme_json)
        ti.mode = 0o644
        tf.addfile(clean_tarinfo(ti), io.BytesIO(readme_json))

    print(f"Created arXiv bundle: {out_tar} ({out_tar.stat().st_size / 1024:.1f} KiB)")
    with tarfile.open(out_tar, "r:gz") as tf:
        for member in tf.getmembers():
            print(f"  - {member.name} ({member.size} bytes)")
    return out_tar


if __name__ == "__main__":
    build_bundle()

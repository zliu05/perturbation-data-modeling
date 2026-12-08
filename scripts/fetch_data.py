#!/usr/bin/env python
"""Download the public GDSC / CCLE (DepMap) files used here, pinned to a git commit and verified by SHA-256.

Source: github.com/kimmo1019/DeepCDR (MIT licence), which redistributes
  * GDSC ln(IC50) for 266 drugs x 969 cell lines (GDSC_IC50.csv, rows = GDSC drug ids)
  * CCLE / DepMap RNA expression (log2 TPM+1) for 561 cell lines x 697 cancer-related genes
  * CCLE cell-line annotations (lineage) and the GDSC drug list (names, targets, pathways)
Pathway gene sets: MSigDB v7.1 Hallmark and Reactome (CC BY 4.0) from github.com/numpde/genesets.
The original portals (depmap.org, cancerrxgene.org) are the primary sources and should be cited.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.parse
import urllib.request
from pathlib import Path

COMMIT = "4dc5a901d580511335b9a54ffce9fb188f9f068d"
BASE = f"https://raw.githubusercontent.com/kimmo1019/DeepCDR/{COMMIT}/data/"
FILES = {
    "gdsc_ic50.csv": ("CCLE/GDSC_IC50.csv", "9dad3b047e20b59b88d88ba00f64ef53e7dcfc11e7cceab19d9e79ae746105bb"),
    "ccle_expression.csv": ("CCLE/genomic_expression_561celllines_697genes_demap_features.csv",
                            "1df591a6847daffadefde8b58d7c1ab718c477bed4a2284514078158ade45b13"),
    "ccle_annotations.txt": ("CCLE/Cell_lines_annotations_20181226.txt",
                             "77648d1cada2f325ba2c049a5fb5408434f73b963c8e1148fb82ba2653e469e1"),
    "gdsc_drug_list.csv": ("GDSC/1.Drug_listMon Jun 24 09_00_55 2019.csv",
                           "b88757dd7aa7979251832b4866ff605f716854705d49ea4cb256f794e262a74e"),
}


GENESETS_COMMIT = "f3654eeb2338b41f6cf41f8d45ca645a8c226574"
GENESETS_URL = (f"https://raw.githubusercontent.com/numpde/genesets/{GENESETS_COMMIT}/genesets/msigdb/originals/v7.1/symbols.zip")
GENESETS_SHA = "6acab817b768ffd0398421045b8e537d3d20bd2a9b24b130feeff55463161a8f"


def fetch_genesets(out: Path) -> None:
    """MSigDB v7.1 (CC BY 4.0) via numpde/genesets. Only the Hallmark and Reactome sets are kept; KEGG and BioCarta
    sets in the same file carry different licence terms and are dropped."""
    import zipfile

    dest = out / "msigdb_hallmark_reactome.gmt"
    if dest.exists():
        print("ok", dest.name)
        return
    with urllib.request.urlopen(GENESETS_URL, timeout=300) as r:
        blob = r.read()
    if hashlib.sha256(blob).hexdigest() != GENESETS_SHA:
        raise RuntimeError("checksum mismatch for MSigDB symbols.zip")
    import io

    text = zipfile.ZipFile(io.BytesIO(blob)).read("data").decode()
    keep = [l for l in text.splitlines() if l.startswith(("HALLMARK_", "REACTOME_"))]
    dest.write_text("\n".join(keep) + "\n")
    print("ok", dest.name, len(keep), "gene sets")


def fetch(root: Path) -> None:
    out = root / "data" / "public"
    out.mkdir(parents=True, exist_ok=True)
    for name, (rel, sha) in FILES.items():
        dest = out / name
        if not dest.exists():
            url = BASE + urllib.parse.quote(rel)
            with urllib.request.urlopen(url, timeout=120) as r:
                dest.write_bytes(r.read())
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        if got != sha:
            dest.unlink()
            raise RuntimeError(f"checksum mismatch for {name}: {got}")
        print("ok", name, dest.stat().st_size)
    fetch_genesets(out)


if __name__ == "__main__":
    fetch(Path(__file__).resolve().parents[1])

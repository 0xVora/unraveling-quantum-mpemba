"""
Verify every BibTeX entry in paper/references.bib against official Crossref (DOI)
or arXiv endpoints, including normalized title cross-checking so that zero
fabricated, mismatched, or malformed citations can enter the manuscript.
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

USER_AGENT = "UnravelingQME-Verifier/1.1 (https://github.com/0xVora/unraveling-quantum-mpemba)"


def parse_bib_entries(bib_text: str) -> list[dict[str, str]]:
    entries = []
    raw_blocks = re.split(r"(?=@\w+\s*\{)", bib_text)
    for blk in raw_blocks:
        blk = blk.strip()
        if not blk.startswith("@"):
            continue
        m_key = re.match(r"@\w+\s*\{\s*([^,\s]+)", blk)
        if not m_key:
            continue
        key = m_key.group(1)
        fields = {"key": key}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", blk):
            fields[fm.group(1).lower()] = fm.group(2).strip()
        entries.append(fields)
    return entries


def normalize_title(title: str) -> str:
    cleaned = html.unescape(re.sub(r"[{}]", "", title))
    return re.sub(r"[^a-z0-9]+", "", cleaned.lower())


def titles_match(local_title: str, remote_title: str) -> bool:
    nl = normalize_title(local_title)
    nr = normalize_title(remote_title)
    if not nl or not nr:
        return False
    probe = min(24, len(nl), len(nr))
    return nl[:probe] in nr or nr[:probe] in nl


def verify_doi(doi: str) -> str:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())
    msg = data["message"]
    titles = msg.get("title", ["(untitled)"])
    return html.unescape(titles[0]) if titles else "(untitled)"


def verify_arxiv(arxiv_id: str) -> str:
    # Primary: arXiv Atom API; Fallback: official arxiv.org/abs page if API returns 403/429
    api_url = "https://export.arxiv.org/api/query?id_list=" + urllib.parse.quote(arxiv_id)
    req = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            root = ET.fromstring(resp.read())
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entry = root.find("a:entry", ns)
        if entry is not None and entry.find("a:title", ns) is not None:
            title = " ".join(entry.find("a:title", ns).text.split())
            if title.lower() != "error":
                return title
    except urllib.error.HTTPError:
        pass

    abs_url = "https://arxiv.org/abs/" + urllib.parse.quote(arxiv_id)
    req_abs = urllib.request.Request(abs_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req_abs, timeout=15) as resp:
        page = resp.read().decode("utf-8", errors="ignore")
    m = re.search(r'<h1 class="title[^"]*"><span[^>]*>Title:</span>(.*?)</h1>', page, re.S)
    if not m:
        raise ValueError(f"arXiv ID {arxiv_id} could not be parsed from {abs_url}")
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", m.group(1))).strip())


def main() -> int:
    bib_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper/references.bib")
    entries = parse_bib_entries(bib_path.read_text(encoding="utf-8"))
    if not entries:
        print("ERROR: No BibTeX entries found.")
        return 1

    print(f"Verifying {len(entries)} BibTeX entries against Crossref and arXiv...")
    failures = 0
    for ent in entries:
        key = ent["key"]
        local_title = ent.get("title", "")
        if "doi" in ent:
            remote_title = verify_doi(ent["doi"])
            if not titles_match(local_title, remote_title):
                print(f"  [MISMATCH DOI] {key:20s} | local='{local_title}' vs remote='{remote_title}'")
                failures += 1
            else:
                print(f"  [OK DOI]   {key:20s} -> {ent['doi']} | {remote_title[:68]}")
        elif "eprint" in ent:
            remote_title = verify_arxiv(ent["eprint"])
            if not titles_match(local_title, remote_title):
                print(f"  [MISMATCH arXiv] {key:20s} | local='{local_title}' vs remote='{remote_title}'")
                failures += 1
            else:
                print(f"  [OK arXiv] {key:20s} -> arXiv:{ent['eprint']} | {remote_title[:68]}")
            time.sleep(0.3)
        else:
            print(f"  [FAIL] {key} has neither doi nor eprint!")
            failures += 1

    if failures:
        print(f"FAILED: {failures} citation(s) failed verification.")
        return 1

    print(f"All {len(entries)} BibTeX citations verified successfully (existence + title match).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

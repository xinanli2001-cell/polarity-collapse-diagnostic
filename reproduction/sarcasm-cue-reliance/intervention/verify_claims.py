#!/usr/bin/env python3
"""Claim verifier: two-way integrity between the claim registry and every
delivered text, including tables.

History of this file's own failures, kept because each one shaped a rule here:

  Round 15 keyed coverage on the numeric STRING of a p value, so a legitimate
  ``0.625`` elsewhere in the paper signed off for a wrong ``0.625`` in the
  abstract.

  Round 16's first attempt fixed that but left four ways through, all found by
  the main reviewer and independently reproduced here:
    1. a loose anchor absorbed a brand-new fabricated sentence, because the
       number of matches a rule was allowed to make was never constrained;
    2. a text error in an UNVERIFIED claim reported MISMATCH but did not block,
       because "we cannot recompute this number" had been allowed to mean
       "we do not care what the text says about it";
    3. a blanket regex excluded every ``p<0.05`` anywhere, so a real result
       written in that form was never registered;
    4. bare p cells inside LaTeX tables were outside the scanner entirely.

The rules that follow are therefore:

  forward  -- every registered occurrence must match EXACTLY its declared
              number of times. Zero matches, or more matches than declared, is
              a failure: a new position never inherits an existing claim.
  backward -- every statistical expression the scanner finds, in prose AND in
              table cells, must fall inside a registered occurrence's span.
  two axes -- text consistency and numeric recomputability are separate
              statuses. A claim may be UNVERIFIED (no surviving input) and
              still FAIL on what the text says about it.
  exclusions bind to a specific method sentence, never to a numeric form.

Verification vs diagnosis: a claim's numeric status is PASS only when the test
the manuscript SAYS it ran reproduces the quoted value. Other candidate tests
are computed to diagnose a mislabelling and never constitute a pass.

Usage
-----
    python3 intervention/verify_claims.py [--root DIR] [--profile NAME]
                                          [--json OUT.json]

Exit status is the real process status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims as R  # noqa: E402
from claims import InputContractError  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    """Write one complete, standards-compliant run artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()

# ---------------------------------------------------------------------------
# Scanner. Deliberately broader than the registry: it must find statistical
# expressions the registry does NOT know about, or the backward check is
# vacuous.
# ---------------------------------------------------------------------------
_LATEX_P_SUBSCRIPT = r"(?:_\{(?:[^{}]|\\[A-Za-z]+\{[^{}]*\})*\})?"
_LATEX_RELATION = r"(?:\{\s*(?:=|<|>|\\leq?|\\geq?)\s*\}|(?:=|<|>|\\leq?|\\geq?))"
_PVALUE_NUMBER = r"(?:[01](?:\.[0-9]+)?|\.[0-9]+)(?:[eE][-+]?\d+)?"
SCAN_PATTERNS = [
    # LaTeX: $p{=}0.002$, $p\le0.01$, $p_{\mathrm{adj}}{=}0.012$.
    (rf"\$\s*p{_LATEX_P_SUBSCRIPT}\s*{_LATEX_RELATION}\s*{_PVALUE_NUMBER}\s*\$", "p"),
    # Plain text (including Chinese): p=.002, p≤0.01, p-value=0.012,
    # p值为0.012.  The optional suffix is lexical, not a licence to skip it.
    (rf"(?<![A-Za-z_\\])[pP](?:-value|值)?\s*(?:=|<|>|≤|≥|为)\s*{_PVALUE_NUMBER}", "p"),
    # confidence intervals in either language
    (r"(?:90|95|99)\\?%\s*(?:cluster-bootstrap\s+)?CI\s*\$?\[[^\]]{0,40}\]\$?", "ci"),
    (r"(?:90|95|99)%置信区间为\[[^\]]{0,40}\]", "ci"),
]

# Method sentences that legitimately state a decision threshold rather than a
# result. Exclusion is licensed by the SENTENCE, matched literally, never by the
# numeric form: an actual finding written as "p<0.05" must still be registered.
# Each entry is (file, literal text, why).
# Each optional exclusion must capture the exact statistical expression in a
# named group ``stat``.  A nearby method sentence never licenses another p
# value: proximity-based +/- character windows caused a demonstrated bypass.
METHOD_STATEMENTS: list[tuple[str, str, str]] = []


def _table_regions(text: str) -> list[tuple[int, int, list[int]]]:
    """Locate every tabular block and the indices of its p columns.

    Table cells were invisible to the round-16 scanner, so a p value in a table
    was exactly as unchecked as a prose p value had been in round 15. This finds
    them generically -- by reading each table's own header row -- rather than by
    hard-coding one table's row names.
    """
    out = []
    for m in re.finditer(r"\\begin\{tabular\}.*?\\end\{tabular\}", text, re.S):
        block = m.group(0)
        body = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", block)
        rows = [r for r in body.split("\\\\") if r.strip()]
        pcols: list[int] = []
        for row in rows[:3]:                       # header is within the first rows
            cells = [c.strip() for c in row.split("&")]
            cand = [i for i, c in enumerate(cells)
                    if re.fullmatch(
                        rf"\$?\s*p{_LATEX_P_SUBSCRIPT}\s*\$?",
                        c.replace("\\midrule", "").replace("\\toprule", "").strip(),
                        re.I)]
            if cand:
                pcols = cand
                break
        if pcols:
            out.append((m.start(), m.end(), pcols))
    return out


def scan_tables(text: str) -> list[dict]:
    """Every numeric cell sitting in a p column of a LaTeX or Markdown table."""
    found = []
    for start, end, pcols in _table_regions(text):
        block = text[start:end]
        offset = start
        body_off = 0
        for row in block.split("\\\\"):
            cells = row.split("&")
            cell_off = body_off
            for i, cell in enumerate(cells):
                if i in pcols:
                    for nm in re.finditer(r"[0-9]*\.[0-9]+", cell):
                        s = offset + cell_off + nm.start()
                        found.append({"span": (s, s + len(nm.group(0))), "kind": "p_table",
                                      "text": nm.group(0),
                                      "line": text.count("\n", 0, s) + 1,
                                      "excluded_reason": None})
                cell_off += len(cell) + 1
            body_off += len(row) + 2
    # Markdown tables (the Chinese comparison manuscript). Identify p columns
    # from the header rather than hard-coding Table VII's row labels.
    lines = list(re.finditer(r"^.*$", text, re.M))
    i = 0
    while i + 1 < len(lines):
        header = lines[i].group(0)
        divider = lines[i + 1].group(0)
        if (header.lstrip().startswith("|") and divider.lstrip().startswith("|")
                and re.fullmatch(r"\s*\|(?:\s*:?-+:?\s*\|)+\s*", divider)):
            headers = [c.strip() for c in header.strip().strip("|").split("|")]
            pcols = [j for j, cell in enumerate(headers)
                     if re.search(r"(?:^|[^A-Za-z])p(?:值)?(?:$|[^A-Za-z])", cell, re.I)]
            j = i + 2
            while pcols and j < len(lines) and lines[j].group(0).lstrip().startswith("|"):
                row = lines[j]
                raw = row.group(0)
                # Locate each pipe-delimited cell relative to the source text.
                pipes = [m.start() for m in re.finditer(r"\|", raw)]
                for col in pcols:
                    if col + 1 >= len(pipes):
                        continue
                    lo, hi = pipes[col] + 1, pipes[col + 1]
                    cell = raw[lo:hi]
                    for nm in re.finditer(r"[0-9]*\.[0-9]+", cell):
                        s = row.start() + lo + nm.start()
                        found.append({"span": (s, s + len(nm.group(0))),
                                      "kind": "p_table", "text": nm.group(0),
                                      "line": text.count("\n", 0, s) + 1,
                                      "excluded_reason": None})
                j += 1
            i = max(i + 1, j)
            continue
        i += 1
    return found


def scan_file(rel: str, text: str) -> list[dict]:
    """Every statistical expression in one file, prose and tables, with spans."""
    licensed: list[tuple[int, int, str]] = []
    for f, pat, why in METHOD_STATEMENTS:
        if f == rel:
            for m in re.finditer(pat, text):
                if "stat" not in m.groupdict():
                    raise ValueError(f"method exclusion lacks named group 'stat': {pat}")
                licensed.append((*m.span("stat"), why))

    found: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for pat, kind in SCAN_PATTERNS:
        for m in re.finditer(pat, text):
            span = (m.start(), m.end())
            if any(s <= span[0] and span[1] <= e for s, e in seen if (s, e) != span):
                continue
            seen.add(span)
            why = next((w for a, b, w in licensed if span == (a, b)), None)
            found.append({"span": span, "kind": kind, "text": m.group(0),
                          "line": text.count("\n", 0, m.start()) + 1,
                          "excluded_reason": why})
    found += scan_tables(text)
    found.sort(key=lambda f: f["span"])
    return found


def _round_to(value: float, quoted: str) -> float:
    """Compare at the precision the manuscript actually prints, so 0.0195 and a
    quoted 0.020 agree while 0.020 and 0.027 do not."""
    q = quoted.lstrip(".")
    dec = len(quoted.split(".")[1]) if "." in quoted else 0
    return round(value, dec)


def matches_precision(value: float, target: float, precision: int) -> bool:
    """Compare using the precision declared by the claim, not ``str(float)``.

    ``str(0.020)`` is ``'0.02'`` and previously reduced a three-decimal claim to
    two-decimal checking, allowing 0.0234375 to masquerade as 0.020.
    """
    return round(value, precision) == round(target, precision)


def verify(root: Path, profile: str, data_root: Path | None = None) -> dict:
    R.configure_repo(data_root or root)
    texts: dict[str, str] = {}
    file_errors: list[str] = []
    delivered_texts = {"docs/manuscript.tex", "docs/manuscript_zh.md",
                       "docs/cover_letter.md"}
    declared_texts = {occ[0] for c in R.CLAIMS for occ in c["occurrences"]}
    for rel in delivered_texts | declared_texts:
        p = root / rel
        if not p.exists():
            file_errors.append(f"declared file missing: {rel}")
            continue
        texts[rel] = p.read_text(encoding="utf-8")

    ids = [c["claim_id"] for c in R.CLAIMS]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        file_errors.append(f"duplicate claim_id(s) in the registry: {dupes}")

    from semantic_contracts import verify_semantics
    semantic = verify_semantics(texts, R.CLAIMS)
    scanned = {rel: scan_file(rel, t) for rel, t in texts.items()}
    # Numeric/CI capture spans, not whole regex anchors.  Whole-anchor coverage
    # let an unrelated p value elsewhere in the same sentence or table row hide
    # inside a registered claim.  Backward coverage below also requires exactly
    # one owner for every scanned expression.
    covered: dict[str, list[dict]] = {rel: [] for rel in texts}
    results: list[dict] = []

    for c in R.CLAIMS:
        entry = {
            "claim_id": c["claim_id"], "kind": c["kind"], "semantics": c["semantics"],
            "stated_test": c["stated_test"], "sidedness": c.get("sidedness"),
            "adjustment": c["adjustment"], "family_id": c["family_id"],
            "quoted_value": c["value"], "occurrences": [],
            "text_consistency": "OK", "numeric_verification": None,
            "detail": "", "exemption": c["exemption"],
        }
        semantic_hits = [f for f in semantic['failures'] if c['claim_id'] in f.get('claim_ids', [])]
        entry['semantic_failures'] = semantic_hits
        text_problems: list[str] = [f['id'] + ': ' + f['detail'] for f in semantic_hits]

        # ---- registry self-checks: a registry can drift too -----------------
        if not c["occurrences"] and not c.get("restated_by"):
            text_problems.append("claim has no registered occurrence and does not declare "
                                 "which claim restates it")
        if c["recompute"] is None and (not c["exemption"] or len(c["exemption"]) < 40):
            text_problems.append("unrecomputable claim without a substantive exemption reason")

        # ---- forward: each rule must match EXACTLY its declared count -------
        for occ in c["occurrences"]:
            rel, pattern, where = occ[0], occ[1], occ[2]
            expect = occ[3] if len(occ) > 3 else 1
            if rel not in texts:
                entry["occurrences"].append({"file": rel, "where": where,
                                             "status": "FILE_MISSING"})
                text_problems.append(f"{rel} missing")
                continue
            ms = list(re.finditer(pattern, texts[rel]))
            if len(ms) != expect:
                status = "MISSING" if not ms else "UNEXPECTED_MATCH_COUNT"
                entry["occurrences"].append({
                    "file": rel, "where": where, "status": status,
                    "expected_matches": expect, "actual_matches": len(ms),
                    "note": ("registered occurrence no longer matches; the claim is "
                             "unverified here" if not ms else
                             "this rule now matches more places than declared -- a new "
                             "position must not inherit an existing claim")})
                text_problems.append(f"{where}: expected {expect} match(es), found {len(ms)}")
                for m in ms:                       # still record exact captures, so the
                    gd = m.groupdict()              # backward check can diagnose overlap
                    if c["kind"] == "p" and gd.get("v") is not None:
                        covered[rel].append({"span": m.span("v"), "claim_id": c["claim_id"]})
                    elif c["kind"] == "ci" and gd.get("lo") is not None and gd.get("hi") is not None:
                        covered[rel].append({"span": (m.start("lo"), m.end("hi")),
                                             "claim_id": c["claim_id"]})
                continue
            for m in ms:
                gd = m.groupdict()
                if c["kind"] == "p":
                    val = gd.get("v")
                    if val is not None:
                        covered[rel].append({"span": m.span("v"), "claim_id": c["claim_id"]})
                    ok = val is not None and abs(float(val) - float(c["value"])) < 1e-12
                else:
                    val = (gd.get("lo"), gd.get("hi"))
                    if val[0] is not None and val[1] is not None:
                        covered[rel].append({"span": (m.start("lo"), m.end("hi")),
                                             "claim_id": c["claim_id"]})
                    lo, hi = c["value"]
                    ok = (val[0] is not None
                          and abs(abs(float(val[0])) - abs(lo)) < 1e-12
                          and abs(abs(float(val[1])) - abs(hi)) < 1e-12)
                entry["occurrences"].append({
                    "file": rel, "where": where,
                    "line": texts[rel].count("\n", 0, m.start()) + 1,
                    "found": val, "status": "OK" if ok else "VALUE_DIFFERS"})
                if not ok:
                    text_problems.append(f"{where}: text says {val}, registry says {c['value']}")

        # ---- numeric axis: recompute the STATED test ------------------------
        if c["recompute"] is None:
            entry["numeric_verification"] = "UNVERIFIED"
            entry["detail"] = c["exemption"] or "no recompute path declared"
        else:
            fn, args = c["recompute"]
            try:
                got = getattr(R, fn)(*args)
            except InputContractError as e:
                entry["numeric_verification"] = "ERROR"
                entry["detail"] = f"input contract: {e}"
                got = None
            except Exception as e:  # noqa: BLE001
                entry["numeric_verification"] = "ERROR"
                entry["detail"] = f"{type(e).__name__}: {e}"
                got = None
            if got is not None:
                entry["n"] = got.get("n")
                if c["kind"] == "ci":
                    lo, hi = got["ci90"]
                    entry["recomputed"] = [lo, hi]
                    q_lo, q_hi = c["value"]
                    d = max(abs(lo - q_lo), abs(hi - q_hi))
                    entry["numeric_verification"] = "PASS" if d <= 0.001 else "MISMATCH"
                    entry["detail"] = (f"recomputed [{lo:+.6f},{hi:+.6f}] vs quoted "
                                       f"[{q_lo:+.3f},{q_hi:+.3f}] (level {c['level']}, "
                                       f"{c['method']}, unit: {c['resampling_unit']})")
                else:
                    cands = got["candidates"]
                    if c["stated_test"] not in cands:
                        entry["numeric_verification"] = "ERROR"
                        entry["detail"] = (f"stated_test {c['stated_test']!r} is not among the "
                                           f"tests this recompute produces "
                                           f"({sorted(cands)}) -- the registry is inconsistent")
                    else:
                        exp = cands[c["stated_test"]]
                        entry["recomputed"] = exp
                        entry["candidates"] = cands
                        if "per_architecture" in got:
                            entry["per_architecture"] = got["per_architecture"]
                        precision = c.get("precision", 3)
                        if matches_precision(exp, float(c["value"]), precision):
                            entry["numeric_verification"] = "PASS"
                            entry["detail"] = f"stated {c['stated_test']} = {exp:.6f}"
                        else:
                            other = next((k for k, v in cands.items()
                                          if k != c["stated_test"]
                                          and matches_precision(v, float(c["value"]),
                                                                precision)), None)
                            entry["numeric_verification"] = "MISMATCH"
                            entry["detail"] = (
                                f"quoted {c['value']} does not reproduce under the stated "
                                f"{c['stated_test']} (= {exp:.6f})"
                                + (f"; DIAGNOSIS: it matches {other} (= {cands[other]:.6f}), so "
                                   f"the test label is wrong" if other else
                                   "; no other candidate test matches either"))

        # Diagnose the value the TEXT quotes, not only the registry's: the
        # round-14 failure mode is a manuscript that drifted while the registry
        # stayed correct.
        cands = entry.get("candidates") or {}
        for o in entry["occurrences"]:
            if o["status"] != "VALUE_DIFFERS" or c["kind"] != "p" or not cands:
                continue
            q = str(o["found"])
            hit = next((k for k, v in cands.items() if _round_to(v, q) == float(q)), None)
            o["diagnosis"] = (
                f"the quoted {q} is the {hit} result ({cands[hit]:.6f}), not the stated "
                f"{c['stated_test']}" if hit else f"the quoted {q} matches no candidate test")

        if text_problems:
            entry["text_consistency"] = "FAIL"
            diags = sorted({o["diagnosis"] for o in entry["occurrences"] if "diagnosis" in o})
            entry["text_detail"] = "; ".join(text_problems)
            if diags:
                entry["text_detail"] += " | DIAGNOSIS: " + "; ".join(diags)
        results.append(entry)

    # ---- backward: nothing unregistered ------------------------------------
    unregistered, excluded, multiply_registered = [], [], []
    for rel, items in scanned.items():
        for f in items:
            s, e = f["span"]
            owners = sorted({o["claim_id"] for o in covered[rel]
                             if s <= o["span"][0] and o["span"][1] <= e})
            if len(owners) == 1:
                continue
            if len(owners) > 1:
                multiply_registered.append({"file": rel, "line": f["line"],
                                             "text": f["text"], "kind": f["kind"],
                                             "owners": owners})
                continue
            if f["excluded_reason"]:
                excluded.append({"file": rel, "line": f["line"], "text": f["text"],
                                 "reason": f["excluded_reason"]})
                continue
            unregistered.append({"file": rel, "line": f["line"], "text": f["text"],
                                 "kind": f["kind"]})

    counts = {
        "text_consistency": {k: sum(1 for r in results if r["text_consistency"] == k)
                             for k in ("OK", "FAIL")},
        "numeric_verification": {k: sum(1 for r in results if r["numeric_verification"] == k)
                                 for k in ("PASS", "MISMATCH", "UNVERIFIED", "ERROR")},
    }
    prof = PROFILES[profile]
    required = prof["required_claims"]
    allowed_unverified = prof["allowed_unverified"]

    blocking = [{'claim_id': f['id'], 'axis': f['kind'], 'detail': f['detail']}
                for f in semantic['failures']]
    for r in results:
        # Text consistency is required for EVERY claim, including exempt ones.
        # "We cannot recompute this number" never licenses the text being wrong
        # about it -- that conflation was a real bypass in the first attempt.
        if r["text_consistency"] != "OK":
            blocking.append({"claim_id": r["claim_id"], "axis": "text_consistency",
                             "detail": r.get("text_detail", "")})
        nv = r["numeric_verification"]
        if nv in ("MISMATCH", "ERROR"):
            blocking.append({"claim_id": r["claim_id"], "axis": "numeric_verification",
                             "detail": r["detail"]})
        elif nv == "UNVERIFIED" and r["claim_id"] not in allowed_unverified:
            blocking.append({"claim_id": r["claim_id"], "axis": "numeric_verification",
                             "detail": "UNVERIFIED but not on this profile's declared "
                                       "allowed_unverified list"})
        elif nv == "PASS" and r["claim_id"] not in required:
            pass

    missing_required = sorted(required - {r["claim_id"] for r in results})
    if missing_required:
        file_errors.append(f"profile requires claims that are not in the registry: "
                           f"{missing_required}")

    return {
        "profile": profile,
        "profile_required_claims": sorted(required),
        "profile_allowed_unverified": sorted(allowed_unverified),
        "registry": {"claims": len(R.CLAIMS),
                     "occurrence_rules": sum(len(c["occurrences"]) for c in R.CLAIMS),
                     "expected_positions": sum(
                         (occ[3] if len(occ) > 3 else 1)
                         for c in R.CLAIMS for occ in c["occurrences"]),
                     "matched_positions": sum(len(v) for v in covered.values())},
        "verification": {
            "counts": counts, "claims": results, "semantic_contract": semantic,
            "scanned_expressions": {rel: len(v) for rel, v in scanned.items()},
            "scanned_by_kind": {
                rel: {kind: sum(1 for item in vals if item["kind"] == kind)
                      for kind in sorted({item["kind"] for item in vals})}
                for rel, vals in scanned.items()
            },
            "unregistered": unregistered, "excluded_with_reason": excluded,
            "multiply_registered": multiply_registered,
            "file_errors": file_errors,
        },
        "replication": {"status": "NOT_ASSESSED",
                        "note": "cross-environment replication is reported separately in "
                                "analysis/replication_comparison.csv and is never derived "
                                "from the verification status above"},
        "author_external_gates": {"status": "NOT_ASSESSED",
                                  "note": "tracked in AUTHOR_AND_EXTERNAL_GATES.md"},
        "manuscript_readiness": {"status": "NOT_READY",
                                 "note": "never derived from a pytest or verifier exit code"},
        "blocking": blocking,
        "unregistered_count": len(unregistered),
        "multiply_registered_count": len(multiply_registered),
    }


# Profiles are fixed BEFORE a run. Narrowing required_claims or widening
# allowed_unverified after seeing a failure in order to go green is forbidden.
PROFILES = {
    "full": {
        "required_claims": {c["claim_id"] for c in R.CLAIMS if c["recompute"] is not None},
        # Exactly the three claims whose inputs do not survive. Listed by id, so
        # a fourth claim quietly becoming unrecomputable BLOCKS instead of
        # joining a category.
        "allowed_unverified": {"S2.flipRate_vs_vader", "S6.historical_roberta_TOST",
                               "CI.vader_fr95"},
        "note": "text consistency is required for every claim including the exempt ones; "
                "the three allowed_unverified claims stay visible and are excluded from "
                "any 'reproduced' count.",
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--data-root", default=None,
                    help="root containing frozen data/outputs; defaults to --root")
    ap.add_argument("--profile", default="full", choices=sorted(PROFILES))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    root = Path(a.root).resolve() if a.root else R.REPO
    data_root = Path(a.data_root).resolve() if a.data_root else root

    out = verify(root, a.profile, data_root)
    v = out["verification"]
    failed = bool(out["blocking"] or v["unregistered"] or v["multiply_registered"]
                  or v["file_errors"])
    delivered = ("docs/manuscript.tex", "docs/manuscript_zh.md", "docs/cover_letter.md")
    out.update({
        "schema_version": "round16.claim-verification.v2",
        "status": "FAIL" if failed else "PASS",
        "run_id": str(uuid.uuid4()),
        "root": str(root),
        "data_root": str(data_root),
        "text_sha256": {
            rel: _sha256(root / rel) for rel in delivered if (root / rel).is_file()
        },
        "verifier_sha256": _sha256(Path(__file__).resolve()),
        "registry_sha256": _sha256(Path(R.__file__).resolve()),
    })

    print(f"=== claim verification: {root} (profile={a.profile}) ===\n")
    for r in v["claims"]:
        print(f"  text={r['text_consistency']:4s} num={r['numeric_verification']:10s} "
              f"{r['claim_id']:34s} {r['detail']}")
        if r["text_consistency"] != "OK":
            print(f"        TEXT: {r.get('text_detail','')}")
        for o in r["occurrences"]:
            if o["status"] != "OK":
                print(f"        {o['status']:22s} {o['file']} ({o['where']})"
                      + (f"  expected {o['expected_matches']}, found {o['actual_matches']}"
                         if "expected_matches" in o else "")
                      + (f"  found={o['found']}" if o["status"] == "VALUE_DIFFERS" else ""))

    reg = out["registry"]
    print(f"\n  registry: {reg['claims']} claims, {reg['occurrence_rules']} occurrence rules, "
          f"{reg['matched_positions']} matched positions")
    for rel, n in sorted(v["scanned_expressions"].items()):
        print(f"    scanned {rel}: {n} statistical expressions")
    if v["excluded_with_reason"]:
        print(f"  excluded, each licensed by a specific method sentence: "
              f"{len(v['excluded_with_reason'])}")
    if v["unregistered"]:
        print(f"\n  UNREGISTERED ({len(v['unregistered'])}):")
        for u in v["unregistered"]:
            print(f"    {u['file']}:{u['line']}  [{u['kind']}] {u['text']}")
    if v["multiply_registered"]:
        print(f"\n  MULTIPLY REGISTERED ({len(v['multiply_registered'])}):")
        for u in v["multiply_registered"]:
            print(f"    {u['file']}:{u['line']}  [{u['kind']}] {u['text']} owners={u['owners']}")
    for fe in v["file_errors"]:
        print(f"  FILE ERROR: {fe}")
    print(f"\n  counts: {v['counts']}")

    if a.json:
        _atomic_json(Path(a.json), out)
        print(f"  wrote {a.json}")

    print(f"\n=== {'FAIL' if failed else 'PASS'} (profile {a.profile}) ===")
    for b in out["blocking"]:
        print(f"  ! [{b['axis']}] {b['claim_id']}: {b['detail']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

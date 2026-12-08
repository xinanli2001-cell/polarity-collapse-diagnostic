"""Fail-closed numerical and structural checks for the manuscript tables.

The checker reads the English LaTeX and Chinese Markdown tables and independently
recomputes the values for which frozen inputs survive. It keeps the cross-hardware CUDA
rerun separate from the original Apple-MPS Table VII: the original mitigation
table is checked from its original per-seed JSON records, while CUDA
predictions are reported only as replication evidence.

All project paths resolve from ``R16_REPO_OVERRIDE`` (when set) or from this
file's project root. The caller's working directory is never used.

Exit codes: 0 means all checks passed; 1 means a manuscript/data mismatch;
2 or greater means the checker itself or an input contract failed.

``check_pvalue`` and ``_tost_p`` remain public because historical regression
tests import them directly. Claim-level prose verification otherwise lives in
``verify_claims.py``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import traceback
import uuid
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
_fallback_root = SCRIPT_DIR.parent
_override = os.environ.get("R16_REPO_OVERRIDE")
if _override:
    _candidate_root = Path(_override).expanduser()
    ROOT = (_candidate_root if _candidate_root.is_absolute()
            else _fallback_root / _candidate_root).resolve()
else:
    ROOT = _fallback_root.resolve()

sys.path.insert(0, str(SCRIPT_DIR))
from stratified_cce import load_items, scores  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

DATA = ROOT / "data/intervention.csv"
PREDS = ROOT / "outputs/intervention/preds"
MITIG_PREDS = ROOT / "outputs/intervention/mitigation_preds"
MITIG_RECORD = ROOT / "outputs/intervention"
DEFAULT_TEX = ROOT / "docs/manuscript.tex"
DEFAULT_ZH = ROOT / "docs/manuscript_zh.md"

FT_SEEDS = [42, 1, 7, 2024, 123]
MITIG_SEEDS = [42, 1, 7, 2024, 123, 2, 3, 5, 10, 50]
VALID_LABELS = {"positive", "negative", "neutral"}
EXPECTED_VARIANTS = {
    "none", "positive:great", "positive:amazing", "positive:perfect",
    "negative:terrible", "negative:awful", "negative:horrible",
}

# Exact empty-stratum contracts. Any new cell, or the unexplained disappearance
# of one of these cells, is a verification failure.
EXPECTED_STRAT_DEGENERATE = {
    ("extended", "finetuned", 2024, "negative"),
}
EXPECTED_CUDA_DEGENERATE = {
    ("bert", "baseline", 2, "negative"),
    ("bert", "baseline", 5, "negative"),
    ("bert", "augmented", 42, "negative"),
}

PVAL_TOL = 0.0005
PVAL_TOL_LOOSE = 0.005
DELTA_TOST = 0.05
TOL = 0.003  # retained for the public legacy ``check`` helper


class InputContractError(RuntimeError):
    """A required source artifact is absent, malformed, or invalid."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically and reject NaN/Infinity evidence."""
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


def _failure(failures: list[dict[str, Any]], ident: str, detail: str,
             *, kind: str = "mismatch", **evidence: Any) -> None:
    rec: dict[str, Any] = {"id": ident, "kind": kind, "detail": detail}
    if evidence:
        rec["evidence"] = evidence
    failures.append(rec)
    print(f"  [FAIL] {ident}: {detail}")


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputContractError(f"{where}: expected a number, found {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise InputContractError(f"{where}: expected a finite number, found {value!r}")
    return value


# ---------------------------------------------------------------------------
# Strict source loaders
# ---------------------------------------------------------------------------

def _design() -> tuple[list[dict[str, str]], dict[str, str], list[dict[str, str]],
                       set[tuple[str, str]]]:
    rows, ctx, conflicting = load_items(str(DATA))
    keys = [(r["fact_id"], r["variant"]) for r in rows]
    if len(rows) != 553 or len(keys) != 553 or len(set(keys)) != 553:
        raise InputContractError(
            f"{DATA}: expected exactly 553 unique (fact_id, variant) keys")
    if {r["variant"] for r in rows} != EXPECTED_VARIANTS:
        raise InputContractError(f"{DATA}: variant vocabulary differs from the frozen design")
    return rows, ctx, conflicting, set(keys)


def load_preds_csv(path: Path,
                   expected_keys: set[tuple[str, str]] | None = None) -> dict[tuple[str, str], str]:
    """Load predictions under the complete 553-key and legal-label contract."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise InputContractError(f"required prediction file is missing: {path}")
    if expected_keys is None:
        _, _, _, expected_keys = _design()
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            required = {"fact_id", "variant", "pred"}
            fields = set(reader.fieldnames or ())
            if not required.issubset(fields):
                raise InputContractError(
                    f"{path}: missing required column(s) {sorted(required - fields)}")
            records = list(reader)
    except UnicodeDecodeError as exc:
        raise InputContractError(f"{path}: not valid UTF-8 ({exc})") from exc

    if len(records) != 553:
        raise InputContractError(f"{path}: expected 553 rows, found {len(records)}")
    out: dict[tuple[str, str], str] = {}
    for line_no, row in enumerate(records, start=2):
        key = (row["fact_id"], row["variant"])
        if key in out:
            raise InputContractError(f"{path}:{line_no}: duplicate key {key!r}")
        if row["variant"] not in EXPECTED_VARIANTS:
            raise InputContractError(f"{path}:{line_no}: invalid variant {row['variant']!r}")
        if row["pred"] not in VALID_LABELS:
            raise InputContractError(f"{path}:{line_no}: invalid pred label {row['pred']!r}")
        out[key] = row["pred"]
    observed = set(out)
    if observed != expected_keys:
        missing = sorted(expected_keys - observed)[:5]
        extra = sorted(observed - expected_keys)[:5]
        raise InputContractError(
            f"{path}: key set differs from the 553-row design; missing={missing}, extra={extra}")
    return out


def _load_mitigation_record(arch: str) -> dict[str, list[dict[str, float]]]:
    path = MITIG_RECORD / f"mitigation_stratified_{arch}.json"
    if not path.is_file():
        raise InputContractError(f"required original-hardware record is missing: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputContractError(f"{path}: unreadable JSON ({exc})") from exc
    if data.get("arch") != arch:
        raise InputContractError(f"{path}: arch={data.get('arch')!r}, expected {arch!r}")
    if data.get("seeds") != MITIG_SEEDS:
        raise InputContractError(
            f"{path}: seeds must be exactly {MITIG_SEEDS}, found {data.get('seeds')!r}")
    per = data.get("per_seed")
    if not isinstance(per, dict) or set(per) != {"baseline", "augmented"}:
        raise InputContractError(f"{path}: per_seed must contain baseline and augmented only")
    required = {
        "pooled_cce", "macro_cce", "cond_macro_cce", "macro_cr",
        "cce_neg", "cce_pos", "test_macro_f1",
    }
    cleaned: dict[str, list[dict[str, float]]] = {}
    for cond in ("baseline", "augmented"):
        values = per[cond]
        if not isinstance(values, list) or len(values) != len(MITIG_SEEDS):
            raise InputContractError(
                f"{path}: per_seed.{cond} must contain {len(MITIG_SEEDS)} records")
        cleaned[cond] = []
        for i, row in enumerate(values):
            if not isinstance(row, dict) or not required.issubset(row):
                missing = sorted(required - set(row if isinstance(row, dict) else ()))
                raise InputContractError(
                    f"{path}: per_seed.{cond}[{i}] missing keys {missing}")
            cleaned[cond].append({
                key: _finite(row[key], f"{path}: per_seed.{cond}[{i}].{key}")
                for key in required
            })
    return cleaned


# ---------------------------------------------------------------------------
# LaTeX table parsing
# ---------------------------------------------------------------------------

_WRAPPER = re.compile(r"\\(?:textbf|mathbf|emph|texttt|textsf|text)\{([^{}]*)\}")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"


def clean_cell(cell: str) -> str:
    cell = re.sub(r"(?<!\\)%.*", "", cell)
    cell = cell.replace("\\!", "").replace("\\,", "")
    previous = None
    while cell != previous:
        previous = cell
        cell = _WRAPPER.sub(r"\1", cell)
    return cell.replace("$", "").strip()


def _norm(cell: str) -> str:
    cell = clean_cell(cell)
    cell = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]+\}", "", cell)
    cell = cell.replace("\\ ", " ").replace("\\to", "->")
    cell = cell.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", cell).strip()


def _is_dash(cell: str) -> bool:
    return _norm(cell) in {"---", "-"}


def parse_number_pm(cell: str) -> tuple[float, float] | None:
    r"""Parse a point estimate with optional ``\pm``; return None otherwise."""
    raw = clean_cell(cell).replace("\\pm", "±")
    match = re.fullmatch(fr"\s*({_NUMBER})(?:\s*±\s*({_NUMBER}))?\s*", raw)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2)) if match.group(2) else 0.0


def _parse_pm_tokens(cell: str) -> tuple[str, str | None] | None:
    raw = clean_cell(cell).replace("\\pm", "±")
    match = re.fullmatch(fr"\s*({_NUMBER})(?:\s*±\s*({_NUMBER}))?\s*", raw)
    return (match.group(1), match.group(2)) if match else None


def parse_number_arrow(cell: str) -> tuple[float, float] | None:
    raw = clean_cell(cell).replace("\\to", "→")
    match = re.fullmatch(fr"\s*({_NUMBER})\s*→\s*({_NUMBER})\s*", raw)
    return (float(match.group(1)), float(match.group(2))) if match else None


def _parse_arrow_tokens(cell: str) -> tuple[str, str] | None:
    raw = clean_cell(cell).replace("\\to", "→")
    match = re.fullmatch(fr"\s*({_NUMBER})\s*→\s*({_NUMBER})\s*", raw)
    return (match.group(1), match.group(2)) if match else None


def _parse_scalar_token(cell: str) -> str | None:
    match = re.fullmatch(fr"\s*({_NUMBER})\s*", clean_cell(cell))
    return match.group(1) if match else None


def _matches_display(token: str, computed: float) -> bool:
    if not math.isfinite(computed):
        return False
    digits = len(token.split(".", 1)[1]) if "." in token else 0
    return abs(float(token) - computed) <= 0.5 * 10 ** -digits + 1e-12


def extract_tabular_for_label(tex: str, label: str) -> str:
    """Return the unique tabular containing ``label`` or raise ValueError."""
    needle = f"\\label{{{label}}}"
    positions = [m.start() for m in re.finditer(re.escape(needle), tex)]
    if len(positions) != 1:
        raise ValueError(f"expected exactly one {needle}, found {len(positions)}")
    lab_idx = positions[0]
    env_start = tex.rfind("\\begin{table", 0, lab_idx)
    env_end = tex.find("\\end{table", lab_idx)
    if env_start < 0 or env_end < 0:
        raise ValueError(f"{needle} is not enclosed by a table environment")
    begin_idx = tex.find("\\begin{tabular}", env_start, env_end)
    if begin_idx < 0:
        raise ValueError(f"{needle}: no tabular begins in the enclosing table")
    end_idx = tex.find("\\end{tabular}", begin_idx, env_end)
    if end_idx < 0:
        raise ValueError(f"{needle}: tabular has no closing tag")
    return tex[begin_idx:end_idx + len("\\end{tabular}")]


def parse_table_rows(tabular_block: str) -> list[list[str]]:
    body = re.sub(r"\\(toprule|midrule|bottomrule)", "", tabular_block)
    body = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", body)
    body = body.replace("\\end{tabular}", "")
    lines = [line.strip() for line in body.split("\\\\") if line.strip()]
    return [[cell.strip() for cell in line.split("&")] for line in lines]


def _required_table(tex: str, label: str, expected_header: list[str],
                    expected_rows: set[str], failures: list[dict[str, Any]]) -> dict[str, list[str]]:
    try:
        rows = parse_table_rows(extract_tabular_for_label(tex, label))
    except ValueError as exc:
        _failure(failures, f"TABLE_STRUCTURE.{label}", str(exc), kind="structure")
        return {}
    header_matches = [i for i, row in enumerate(rows)
                      if row and _norm(row[0]) == expected_header[0]]
    if len(header_matches) != 1:
        _failure(failures, f"TABLE_HEADER.{label}",
                 f"expected one header beginning {expected_header[0]!r}, found {len(header_matches)}",
                 kind="structure")
        return {}
    header_index = header_matches[0]
    header = [_norm(cell) for cell in rows[header_index]]
    if header != expected_header:
        _failure(failures, f"TABLE_COLUMNS.{label}",
                 f"header={header!r}; expected={expected_header!r}", kind="structure")
    by_name: dict[str, list[str]] = {}
    unexpected: list[str] = []
    for row in rows[header_index + 1:]:
        if not row or not _norm(row[0]):
            continue
        name = _norm(row[0])
        if len(row) != len(expected_header):
            _failure(failures, f"TABLE_COLUMN_COUNT.{label}.{name}",
                     f"row has {len(row)} cells; expected {len(expected_header)}", kind="structure")
            continue
        if name in by_name:
            _failure(failures, f"TABLE_DUPLICATE_ROW.{label}.{name}",
                     "row appears more than once", kind="structure")
            continue
        by_name[name] = row
        if name not in expected_rows:
            unexpected.append(name)
    for name in sorted(expected_rows - set(by_name)):
        _failure(failures, f"TABLE_MISSING_ROW.{label}.{name}",
                 "required row is absent or renamed", kind="structure")
    for name in unexpected:
        _failure(failures, f"TABLE_UNEXPECTED_ROW.{label}.{name}",
                 "unexpected data row", kind="structure")
    return by_name


def _markdown_cell(cell: str) -> str:
    """Remove Markdown-only presentation markup before numeric validation."""
    cell = cell.strip()
    while len(cell) >= 4 and cell.startswith("**") and cell.endswith("**"):
        cell = cell[2:-2].strip()
    return "---" if cell == "—" else cell


def _markdown_norm(cell: str) -> str:
    return re.sub(r"\s+", " ", _markdown_cell(cell)).strip()


def _required_markdown_table(md: str, expected_header: list[str],
                             expected_rows: set[str],
                             failures: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return the unique Chinese mitigation table under an exact column contract."""
    parsed: list[tuple[int, list[str]]] = []
    for line_no, line in enumerate(md.splitlines(), start=1):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        parsed.append((line_no, [cell.strip() for cell in stripped[1:-1].split("|")]))

    header_matches = [
        (index, line_no, row) for index, (line_no, row) in enumerate(parsed)
        if row and _markdown_norm(row[0]) == expected_header[0]
    ]
    if len(header_matches) != 1:
        _failure(failures, "TABLE_HEADER.zh.tab:mitig",
                 f"expected one Chinese mitigation header, found {len(header_matches)}",
                 kind="structure")
        return {}
    header_index, header_line, header = header_matches[0]
    normalized_header = [_markdown_norm(cell) for cell in header]
    if normalized_header != expected_header:
        _failure(failures, "TABLE_COLUMNS.zh.tab:mitig",
                 f"line {header_line}: header={normalized_header!r}; expected={expected_header!r}",
                 kind="structure")

    separator_ok = False
    if header_index + 1 < len(parsed):
        separator_line, separator = parsed[header_index + 1]
        separator_ok = (
            separator_line == header_line + 1
            and len(separator) == len(expected_header)
            and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in separator)
        )
    if not separator_ok:
        _failure(failures, "TABLE_SEPARATOR.zh.tab:mitig",
                 "the header must be followed immediately by an eight-cell Markdown separator",
                 kind="structure")

    by_name: dict[str, list[str]] = {}
    unexpected: list[str] = []
    previous_line = header_line
    for line_no, row in parsed[header_index + 1:]:
        # Markdown table lines are contiguous; do not borrow rows from a later table.
        if line_no != previous_line + 1:
            break
        previous_line = line_no
        if row and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in row):
            continue
        if len(row) != len(expected_header):
            _failure(failures, f"TABLE_COLUMN_COUNT.zh.tab:mitig.line{line_no}",
                     f"row has {len(row)} cells; expected {len(expected_header)}",
                     kind="structure")
            continue
        name = _markdown_norm(row[0])
        if name in by_name:
            _failure(failures, f"TABLE_DUPLICATE_ROW.zh.tab:mitig.{name}",
                     "row appears more than once", kind="structure")
            continue
        by_name[name] = row
        if name not in expected_rows:
            unexpected.append(name)
    for name in sorted(expected_rows - set(by_name)):
        _failure(failures, f"TABLE_MISSING_ROW.zh.tab:mitig.{name}",
                 "required row is absent or renamed", kind="structure")
    for name in unexpected:
        _failure(failures, f"TABLE_UNEXPECTED_ROW.zh.tab:mitig.{name}",
                 "unexpected data row", kind="structure")
    return by_name


def _check_scalar(ident: str, cell: str, expected: float,
                  failures: list[dict[str, Any]]) -> bool:
    token = _parse_scalar_token(cell)
    if token is None:
        _failure(failures, ident, f"expected a numeric cell, found {cell!r}", kind="parse")
        return False
    if not math.isfinite(expected):
        _failure(failures, ident, "recomputed value is non-finite", kind="computation")
        return False
    if not _matches_display(token, expected):
        _failure(failures, ident, f"manuscript={token}; recomputed={expected:.12g}",
                 manuscript=float(token), recomputed=expected)
        return False
    print(f"  [OK] {ident}: manuscript={token}, recomputed={expected:.6f}")
    return True


def _check_pm(ident: str, cell: str, expected: tuple[float, float] | None,
              failures: list[dict[str, Any]], *, require_sd: bool = True) -> bool:
    if expected is None:
        if not _is_dash(cell):
            _failure(failures, ident,
                     f"EXPECTED_NOT_ASSESSABLE: strict macro is undefined; cell must be '---', found {cell!r}",
                     kind="not_assessable_contract")
            return False
        print(f"  [EXPECTED_NOT_ASSESSABLE] {ident}: manuscript cell is ---")
        return True
    tokens = _parse_pm_tokens(cell)
    if tokens is None:
        _failure(failures, ident, f"expected a numeric point/SD cell, found {cell!r}", kind="parse")
        return False
    point, sd = tokens
    if require_sd and sd is None:
        _failure(failures, ident, "required mean±SD cell has no SD", kind="structure")
        return False
    if not all(math.isfinite(x) for x in expected):
        _failure(failures, ident, "recomputed mean or SD is non-finite", kind="computation")
        return False
    if not (_matches_display(point, expected[0]) and
            (sd is None or _matches_display(sd, expected[1]))):
        _failure(failures, ident,
                 f"manuscript={point}{'±' + sd if sd else ''}; "
                 f"recomputed={expected[0]:.12g}±{expected[1]:.12g}",
                 manuscript={"point": float(point), "sd": float(sd) if sd else None},
                 recomputed={"point": expected[0], "sd": expected[1]})
        return False
    print(f"  [OK] {ident}: manuscript={point}{'±' + sd if sd else ''}")
    return True


def _check_arrow(ident: str, cell: str, expected: tuple[float, float] | None,
                 failures: list[dict[str, Any]]) -> bool:
    if expected is None:
        if not _is_dash(cell):
            _failure(failures, ident, f"expected '---', found {cell!r}", kind="structure")
            return False
        print(f"  [OK] {ident}: manuscript cell is ---")
        return True
    tokens = _parse_arrow_tokens(cell)
    if tokens is None:
        _failure(failures, ident, f"expected a numeric base-to-augmented cell, found {cell!r}", kind="parse")
        return False
    if not all(math.isfinite(x) for x in expected):
        _failure(failures, ident, "recomputed arrow value is non-finite", kind="computation")
        return False
    if not (_matches_display(tokens[0], expected[0]) and
            _matches_display(tokens[1], expected[1])):
        _failure(failures, ident,
                 f"manuscript={tokens[0]}->{tokens[1]}; "
                 f"recomputed={expected[0]:.12g}->{expected[1]:.12g}",
                 manuscript=[float(tokens[0]), float(tokens[1])], recomputed=list(expected))
        return False
    print(f"  [OK] {ident}: manuscript={tokens[0]}->{tokens[1]}")
    return True


def _check_dash(ident: str, cell: str, failures: list[dict[str, Any]]) -> bool:
    if not _is_dash(cell):
        _failure(failures, ident, f"expected '---', found {cell!r}", kind="structure")
        return False
    print(f"  [OK] {ident}: ---")
    return True


# ---------------------------------------------------------------------------
# Recomputations
# ---------------------------------------------------------------------------

def bfa(preds: dict[tuple[str, str], str], ctx: dict[str, str]) -> float:
    values = [int(preds[(fid, "none")] == polarity)
              for fid, polarity in ctx.items() if polarity in {"positive", "negative"}]
    if len(values) != 52:
        raise InputContractError(f"bare-fact accuracy expected 52 polar facts, found {len(values)}")
    return mean(values)


def conflict_neg_rate(conflicting: list[dict[str, str]],
                      preds: dict[tuple[str, str], str]) -> float:
    values = [int(preds[(row["fact_id"], row["variant"])] == "negative")
              for row in conflicting]
    if len(values) != 156:
        raise InputContractError(f"conflict set expected 156 items, found {len(values)}")
    return mean(values)


def _mean_sd(values: Iterable[float], where: str) -> tuple[float, float]:
    vals = list(values)
    if not vals or any(not math.isfinite(value) for value in vals):
        raise InputContractError(f"{where}: cannot aggregate an empty/non-finite series")
    return mean(vals), pstdev(vals)


def recompute_finetuned(rows: list[dict[str, str]], ctx: dict[str, str],
                        conflicting: list[dict[str, str]], arch: str,
                        expected_keys: set[tuple[str, str]] | None = None) -> dict[str, Any]:
    if expected_keys is None:
        expected_keys = {(row["fact_id"], row["variant"]) for row in rows}
    collected = {key: [] for key in (
        "pooled_cce", "macro_cce", "neg_fact_cce", "pos_fact_cce",
        "cond_macro_cce", "bfa")}
    degeneracies: list[dict[str, Any]] = []
    for seed in FT_SEEDS:
        preds = load_preds_csv(PREDS / f"{arch}_seed{seed}.csv", expected_keys)
        predictor = lambda row, pr=preds: pr[(row["fact_id"], row["variant"])]
        sc = scores(conflicting, ctx, predictor)
        if sc["macro_is_degenerate"]:
            raise InputContractError(f"{arch} seed {seed}: unconditional macro unexpectedly degenerate")
        per = sc["per_polarity"]
        collected["pooled_cce"].append(_finite(sc["pooled_cce"], f"{arch}/{seed}/pooled_cce"))
        collected["macro_cce"].append(_finite(sc["macro_cce"], f"{arch}/{seed}/macro_cce"))
        collected["neg_fact_cce"].append(_finite(per["negative"]["cce"], f"{arch}/{seed}/negative"))
        collected["pos_fact_cce"].append(_finite(per["positive"]["cce"], f"{arch}/{seed}/positive"))
        bare_correct = {fid for fid, polarity in ctx.items()
                        if polarity in {"positive", "negative"}
                        and preds[(fid, "none")] == polarity}
        cond = scores(conflicting, ctx, predictor, bare_correct)
        if cond["macro_is_degenerate"]:
            for polarity in sorted({"negative", "positive"} - set(cond["strata_present"])):
                degeneracies.append({
                    "arch": arch, "condition": "finetuned", "seed": seed,
                    "missing_stratum": polarity,
                    "strata_present": list(cond["strata_present"]),
                    "n_bare_correct": len(bare_correct),
                    "status": "EXPECTED_NOT_ASSESSABLE",
                })
        else:
            collected["cond_macro_cce"].append(
                _finite(cond["macro_cce"], f"{arch}/{seed}/cond_macro_cce"))
        collected["bfa"].append(bfa(preds, ctx))
    out: dict[str, Any] = {
        key: _mean_sd(vals, f"{arch}/{key}")
        for key, vals in collected.items() if key != "cond_macro_cce"
    }
    out["cond_macro_cce"] = (
        None if degeneracies else _mean_sd(collected["cond_macro_cce"], f"{arch}/cond_macro_cce")
    )
    out["degeneracies"] = degeneracies
    return out


def recompute_deterministic(rows: list[dict[str, str]], ctx: dict[str, str],
                            conflicting: list[dict[str, str]], csv_path: Path,
                            expected_keys: set[tuple[str, str]] | None = None) -> dict[str, tuple[float, float]]:
    if expected_keys is None:
        expected_keys = {(row["fact_id"], row["variant"]) for row in rows}
    preds = load_preds_csv(csv_path, expected_keys)
    predictor = lambda row: preds[(row["fact_id"], row["variant"])]
    sc = scores(conflicting, ctx, predictor)
    if sc["macro_is_degenerate"]:
        raise InputContractError(f"{csv_path}: unconditional macro is degenerate")
    bare_correct = {fid for fid, polarity in ctx.items()
                    if polarity in {"positive", "negative"}
                    and preds[(fid, "none")] == polarity}
    cond = scores(conflicting, ctx, predictor, bare_correct)
    if cond["macro_is_degenerate"]:
        raise InputContractError(f"{csv_path}: conditional macro is degenerate")
    per = sc["per_polarity"]
    return {
        "pooled_cce": (sc["pooled_cce"], 0.0), "macro_cce": (sc["macro_cce"], 0.0),
        "neg_fact_cce": (per["negative"]["cce"], 0.0),
        "pos_fact_cce": (per["positive"]["cce"], 0.0),
        "cond_macro_cce": (cond["macro_cce"], 0.0),
        "conflict_neg_rate": (conflict_neg_rate(conflicting, preds), 0.0),
        "bfa": (bfa(preds, ctx), 0.0),
    }


def _holm(raw: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    for key, p_value in raw.items():
        if not math.isfinite(p_value) or not 0 <= p_value <= 1:
            raise InputContractError(f"Holm family member {key!r} has invalid p={p_value!r}")
    ordered = sorted(raw, key=lambda key: (raw[key], key))
    adjusted: dict[tuple[str, str], float] = {}
    running = 0.0
    for rank, key in enumerate(ordered):
        running = max(running, (len(ordered) - rank) * raw[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def _original_mitigation() -> tuple[dict[str, dict[str, Any]],
                                     dict[tuple[str, str], float],
                                     dict[tuple[str, str], float]]:
    """Recompute every Table VII value from original per-seed JSON records."""
    records = {arch: _load_mitigation_record(arch) for arch in ("bert", "roberta")}
    metrics = {
        "pooled CCE": "pooled_cce", "macro-CCE": "macro_cce",
        "cond. macro-CCE": "cond_macro_cce", "macro-CR": "macro_cr",
        "neg-fact CCE": "cce_neg", "pos-fact CCE": "cce_pos",
        "in-domain macro-F1": "test_macro_f1",
    }
    result: dict[str, dict[str, Any]] = {}
    raw: dict[tuple[str, str], float] = {}
    tost_raw: dict[tuple[str, str], float] = {}
    for arch, per in records.items():
        result[arch] = {}
        for label, key in metrics.items():
            baseline = [row[key] for row in per["baseline"]]
            augmented = [row[key] for row in per["augmented"]]
            p_value = _finite(float(wilcoxon(baseline, augmented).pvalue),
                              f"original/{arch}/{key}/p")
            result[arch][label] = {
                "arrow": (mean(baseline), mean(augmented)), "raw_p": p_value,
            }
            raw[(arch, label)] = p_value
        f1_b = [row["test_macro_f1"] for row in per["baseline"]]
        f1_a = [row["test_macro_f1"] for row in per["augmented"]]
        p_tost = _finite(_tost_p([b - a for b, a in zip(f1_b, f1_a)]),
                         f"original/{arch}/TOST")
        result[arch]["TOST equivalence"] = {"arrow": None, "raw_p": p_tost}
        tost_raw[(arch, "TOST equivalence")] = p_tost
    raw.update(tost_raw)
    family_r = {key: raw[key] for key in raw
                if key[1] in {"macro-CCE", "cond. macro-CCE", "macro-CR"}}
    if len(family_r) != 6:
        raise InputContractError(f"R family must contain six tests, found {len(family_r)}")
    family_a = {(arch, "in-domain macro-F1"): raw[(arch, "in-domain macro-F1")]
                for arch in ("bert", "roberta")}
    family_a.update(tost_raw)
    if len(family_a) != 4:
        raise InputContractError(f"A family must contain four tests, found {len(family_a)}")
    adjusted = _holm(family_r)
    adjusted.update(_holm(family_a))
    return result, raw, adjusted


def recompute_mitigation(arch: str, rows: list[dict[str, str]], ctx: dict[str, str],
                         conflicting: list[dict[str, str]],
                         expected_keys: set[tuple[str, str]] | None = None) -> dict[str, dict[str, Any]]:
    """Recompute CUDA evidence; undefined strict macros are not assessed."""
    if expected_keys is None:
        expected_keys = {(row["fact_id"], row["variant"]) for row in rows}
    keys = ("pooled_cce", "macro_cce", "cond_macro_cce", "macro_cr",
            "neg_fact_cce", "pos_fact_cce")
    per_seed = {condition: {key: [] for key in keys}
                for condition in ("baseline", "augmented")}
    degeneracies: list[dict[str, Any]] = []
    for condition in ("baseline", "augmented"):
        for seed in MITIG_SEEDS:
            path = MITIG_PREDS / f"{arch}_{condition}_seed{seed}.csv"
            preds = load_preds_csv(path, expected_keys)
            predictor = lambda row, pr=preds: pr[(row["fact_id"], row["variant"])]
            sc = scores(conflicting, ctx, predictor)
            if sc["macro_is_degenerate"]:
                raise InputContractError(
                    f"CUDA {arch}/{condition}/{seed}: unconditional macro degenerate")
            bare_correct = {fid for fid, polarity in ctx.items()
                            if polarity in {"positive", "negative"}
                            and preds[(fid, "none")] == polarity}
            conditional = scores(conflicting, ctx, predictor, bare_correct)
            if conditional["macro_is_degenerate"]:
                for polarity in sorted({"negative", "positive"} - set(conditional["strata_present"])):
                    degeneracies.append({
                        "arch": arch, "condition": condition, "seed": seed,
                        "missing_stratum": polarity,
                        "strata_present": list(conditional["strata_present"]),
                        "n_bare_correct": len(bare_correct), "status": "NOT_ASSESSABLE",
                    })
                per_seed[condition]["cond_macro_cce"].append(None)
            else:
                per_seed[condition]["cond_macro_cce"].append(
                    _finite(conditional["macro_cce"],
                            f"CUDA/{arch}/{condition}/{seed}/cond_macro_cce"))
            per = sc["per_polarity"]
            per_seed[condition]["pooled_cce"].append(sc["pooled_cce"])
            per_seed[condition]["macro_cce"].append(sc["macro_cce"])
            per_seed[condition]["macro_cr"].append(sc["macro_cr"])
            per_seed[condition]["neg_fact_cce"].append(per["negative"]["cce"])
            per_seed[condition]["pos_fact_cce"].append(per["positive"]["cce"])
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        baseline = per_seed["baseline"][key]
        augmented = per_seed["augmented"][key]
        if any(value is None or not math.isfinite(float(value))
               for value in baseline + augmented):
            out[key] = {
                "status": "NOT_ASSESSABLE", "base": None, "aug": None, "p": None,
                "n_seeds": len(MITIG_SEEDS),
                "reason": "at least one strict macro cell has an empty polarity stratum",
            }
            continue
        b_values = [float(value) for value in baseline]
        a_values = [float(value) for value in augmented]
        p_value = _finite(float(wilcoxon(b_values, a_values).pvalue),
                          f"CUDA/{arch}/{key}/p")
        out[key] = {
            "status": "ASSESSED", "base": mean(b_values), "aug": mean(a_values),
            "p": p_value, "n_seeds": len(MITIG_SEEDS),
        }
    out["_degeneracies"] = {"records": degeneracies}
    return out


# ---------------------------------------------------------------------------
# Public legacy p-value helpers
# ---------------------------------------------------------------------------

def _tost_p(diffs: list[float], delta: float = DELTA_TOST) -> float:
    """Two one-sided paired t tests; return the larger one-sided p value."""
    from scipy.stats import t as tdist
    if len(diffs) < 2 or any(not math.isfinite(float(value)) for value in diffs):
        return float("nan")
    n = len(diffs)
    avg = mean(diffs)
    sd = (sum((value - avg) ** 2 for value in diffs) / (n - 1)) ** 0.5
    se = sd / math.sqrt(n)
    if se == 0:
        return float("nan")
    p_lo = 1 - tdist.cdf((avg + delta) / se, n - 1)
    p_hi = tdist.cdf((avg - delta) / se, n - 1)
    return float(max(p_lo, p_hi))


def _candidates_one_sample(vals: list[float], mu: float) -> dict[str, float]:
    from scipy.stats import ttest_1samp
    diffs = [value - mu for value in vals]
    out: dict[str, float] = {}
    for name, alternative in (("wilcoxon_two_sided", "two-sided"),
                              ("wilcoxon_one_sided_greater", "greater"),
                              ("wilcoxon_one_sided_less", "less")):
        try:
            out[name] = float(wilcoxon(diffs, alternative=alternative).pvalue)
        except Exception:
            out[name] = float("nan")
    try:
        out["ttest_one_sample"] = float(ttest_1samp(vals, mu).pvalue)
    except Exception:
        out["ttest_one_sample"] = float("nan")
    return out


def _candidates_paired(a: list[float], b: list[float]) -> dict[str, float]:
    from scipy.stats import ttest_rel
    out: dict[str, float] = {}
    for name, alternative in (("wilcoxon_two_sided", "two-sided"),
                              ("wilcoxon_one_sided_greater", "greater"),
                              ("wilcoxon_one_sided_less", "less")):
        try:
            out[name] = float(wilcoxon(a, b, alternative=alternative).pvalue)
        except Exception:
            out[name] = float("nan")
    try:
        out["ttest_paired"] = float(ttest_rel(a, b).pvalue)
    except Exception:
        out["ttest_paired"] = float("nan")
    return out


def check_pvalue(name: str, tex: str, anchor: str, stated_test: str,
                 computed: dict[str, float], failures: list[Any], seen: set[str],
                 tol: float = PVAL_TOL) -> None:
    """Check every regex-anchored occurrence and name any test mislabelling."""
    matches = list(re.finditer(anchor, tex))
    if not matches:
        failures.append(f"{name}: anchor did not match the manuscript -- the claim was "
                        "reworded or removed, so it is no longer verified")
        return
    expected = computed.get(stated_test, float("nan"))
    for index, match in enumerate(matches):
        stated_p = float(match.group(1))
        seen.add(match.group(1))
        where = f" (occurrence {index + 1}/{len(matches)})" if len(matches) > 1 else ""
        if math.isfinite(expected) and abs(stated_p - expected) <= tol:
            continue
        mislabel = next((other for other, value in computed.items()
                         if other != stated_test and math.isfinite(value)
                         and abs(stated_p - value) <= tol), None)
        if mislabel:
            failures.append(
                f"{name}{where}: manuscript labels p={stated_p} as {stated_test}, but "
                f"that value is the {mislabel} result ({computed[mislabel]:.6f}); the "
                f"true {stated_test} value is {expected:.6f}")
        else:
            failures.append(
                f"{name}{where}: stated {stated_test} p={stated_p}, recomputed "
                f"{expected:.6f}; no other candidate test matches either")


def check(name: str, tex_val: tuple[float, float] | None,
          computed_val: tuple[float, float] | None, failures: list[Any]) -> None:
    """Legacy comparison helper, now fail-closed for absent/non-finite values."""
    if tex_val is None or computed_val is None:
        failures.append({"id": name, "kind": "parse",
                         "detail": "manuscript or recomputed value is absent"})
        return
    tp, ts = tex_val
    cp, cs = computed_val
    if not all(math.isfinite(value) for value in (tp, ts, cp, cs)):
        failures.append({"id": name, "kind": "computation",
                         "detail": "manuscript or recomputed value is non-finite"})
        return
    if abs(tp - cp) > TOL or (ts != 0 and cs != 0 and abs(ts - cs) > TOL * 3):
        failures.append({"id": name, "kind": "mismatch",
                         "detail": f"tex={tp}±{ts}; recomputed={cp:.3f}±{cs:.3f}"})


# ---------------------------------------------------------------------------
# Table-specific validation
# ---------------------------------------------------------------------------

def _validate_stratified(tex: str, rows: list[dict[str, str]], ctx: dict[str, str],
                         conflicting: list[dict[str, str]], expected_keys: set[tuple[str, str]],
                         failures: list[dict[str, Any]], replication: dict[str, Any]) -> dict[str, Any]:
    print("\n--- Table tab:strat ---")
    expected_rows = {
        "constant ``positive'' (degenerate)", "constant ``negative'' (degenerate)",
        "VADER", "BERT", "Aspect-BERT", "RoBERTa", "GPT-4o (2024)",
        "GPT-4o-mini (2024)", "DeepSeek V4 Flash (2026)", "GPT-5.5 (2026)",
    }
    table = _required_table(
        tex, "tab:strat",
        ["system", "pooled CCE", "macro-CCE", "neg-fact CCE", "pos-fact CCE",
         "cond. macro-CCE", "conflict-neg rate"], expected_rows, failures)
    ft_map = {"BERT": "bert", "Aspect-BERT": "extended", "RoBERTa": "roberta"}
    metric_cols = {"pooled_cce": 1, "macro_cce": 2, "neg_fact_cce": 3,
                   "pos_fact_cce": 4, "cond_macro_cce": 5}
    observed_degenerate: set[tuple[str, str, int, str]] = set()
    degenerate_records: list[dict[str, Any]] = []
    computed_ft: dict[str, dict[str, Any]] = {}
    for label, arch in ft_map.items():
        comp = recompute_finetuned(rows, ctx, conflicting, arch, expected_keys)
        computed_ft[arch] = comp
        for rec in comp["degeneracies"]:
            key = (rec["arch"], rec["condition"], rec["seed"], rec["missing_stratum"])
            observed_degenerate.add(key)
            degenerate_records.append(rec)
        if label in table:
            for metric, col in metric_cols.items():
                _check_pm(f"tab:strat.{label}.{metric}", table[label][col],
                          comp[metric], failures)
    if observed_degenerate != EXPECTED_STRAT_DEGENERATE:
        _failure(failures, "STRAT_DEGENERACY_SET",
                 f"observed={sorted(observed_degenerate)!r}; "
                 f"expected={sorted(EXPECTED_STRAT_DEGENERATE)!r}",
                 kind="not_assessable_contract")

    deterministic = {
        "GPT-4o (2024)": "llm_gpt-4o.csv",
        "GPT-4o-mini (2024)": "llm_gpt-4o-mini.csv",
        "DeepSeek V4 Flash (2026)": "llm_deepseek-v4-flash.csv",
    }
    det_cols = {"pooled_cce": 1, "macro_cce": 2, "neg_fact_cce": 3,
                "pos_fact_cce": 4, "cond_macro_cce": 5, "conflict_neg_rate": 6}
    for label, filename in deterministic.items():
        comp = recompute_deterministic(rows, ctx, conflicting, PREDS / filename, expected_keys)
        if label in table:
            for metric, col in det_cols.items():
                _check_pm(f"tab:strat.{label}.{metric}", table[label][col],
                          comp[metric], failures, require_sd=False)

    constants = {
        "constant ``positive'' (degenerate)": [108 / 156, .5, 1., 0., None, 0.],
        "constant ``negative'' (degenerate)": [48 / 156, .5, 0., 1., None, 1.],
    }
    for label, expected in constants.items():
        if label not in table:
            continue
        for col, value in enumerate(expected, start=1):
            ident = f"tab:strat.{label}.column{col}"
            if value is None:
                _check_dash(ident, table[label][col], failures)
            else:
                _check_scalar(ident, table[label][col], value, failures)
    replication["stratified"] = {
        "status": "COMPLETE_WITH_EXPECTED_NOT_ASSESSABLE",
        "expected_not_assessable": degenerate_records,
        "expected_degenerate_set": [list(item) for item in sorted(EXPECTED_STRAT_DEGENERATE)],
        "not_recomputed_from_surviving_predictions": ["VADER", "GPT-5.5 (2026)"],
    }
    return computed_ft


def _validate_rq1(tex: str, computed_ft: dict[str, dict[str, Any]],
                  failures: list[dict[str, Any]], known: list[dict[str, Any]]) -> None:
    print("\n--- Table tab:rq1 (BFA row) ---")
    table = _required_table(
        tex, "tab:rq1",
        ["metric", "VADER", "BERT", "Asp.-BERT", "RoBERTa", "GPT-4o", "GPT-mini"],
        {"flip rate", "CCE", "context retention", "bare-fact acc."}, failures)
    row = table.get("bare-fact acc.")
    if row is None:
        return
    _check_pm("BFA Asp.-BERT", row[3], computed_ft["extended"]["bfa"], failures)
    locks = {
        "BERT": {"cell": 2, "arch": "bert", "manuscript": (0.319, 0.151),
                 "recomputed": (0.323, 0.158),
                 "tolerance": {"point": 0.003, "sd": 0.009}},
        "RoBERTa": {"cell": 4, "arch": "roberta", "manuscript": (0.527, 0.177),
                    "recomputed": (0.581, 0.200),
                    "tolerance": {"point": 0.003, "sd": 0.009}},
    }
    for label, spec in locks.items():
        tokens = _parse_pm_tokens(row[spec["cell"]])
        got = computed_ft[spec["arch"]]["bfa"]
        manuscript_ok = bool(tokens and tokens[1] is not None
                             and _matches_display(tokens[0], spec["manuscript"][0])
                             and _matches_display(tokens[1], spec["manuscript"][1]))
        recomputed_ok = (_matches_display(f"{spec['recomputed'][0]:.3f}", got[0])
                         and _matches_display(f"{spec['recomputed'][1]:.3f}", got[1]))
        if not manuscript_ok or not recomputed_ok:
            observed_manuscript = None
            if tokens and tokens[1] is not None:
                observed_manuscript = [float(tokens[0]), float(tokens[1])]
            _failure(
                failures, f"KNOWN_BFA_LOCK_DRIFT.{label}",
                "the exact disclosed BFA discrepancy is missing or changed",
                kind="known_discrepancy_contract",
                observed_manuscript=observed_manuscript,
                expected_manuscript=list(spec["manuscript"]),
                observed_recomputed=list(got), expected_recomputed=list(spec["recomputed"]),
            )
            continue
        known.append({
            "id": f"BFA {label}", "status": "KNOWN_REPLICATION_DISCREPANCY",
            "classification": "disclosed original-versus-retrain discrepancy",
            "manuscript": {"point": spec["manuscript"][0], "sd": spec["manuscript"][1]},
            "recomputed": {"point": spec["recomputed"][0], "sd": spec["recomputed"][1]},
            "observed_delta": {"point": got[0] - spec["manuscript"][0],
                               "sd": got[1] - spec["manuscript"][1]},
            "comparison_tolerance": spec["tolerance"], "lock_tolerance": 0.0005,
        })
        print(f"  [KNOWN_REPLICATION_DISCREPANCY] BFA {label}: "
              f"manuscript={spec['manuscript']}, recomputed={spec['recomputed']}")


def _validate_mitigation(tex: str, failures: list[dict[str, Any]],
                         replication: dict[str, Any], zh: str) -> dict[str, Any]:
    print("\n--- Table tab:mitig (original Apple-MPS record) ---")
    expected_rows = {"pooled CCE", "macro-CCE", "cond. macro-CCE", "macro-CR",
                     "neg-fact CCE", "pos-fact CCE", "in-domain macro-F1",
                     "TOST equivalence"}
    table = _required_table(
        tex, "tab:mitig",
        ["endpoint", "base->aug.", "p_raw", "p_adj", "base->aug.", "p_raw", "p_adj", "fam."],
        expected_rows, failures)
    computed, raw, adjusted = _original_mitigation()
    families = {"pooled CCE": "d", "macro-CCE": "R", "cond. macro-CCE": "R",
                "macro-CR": "R", "neg-fact CCE": "d", "pos-fact CCE": "d",
                "in-domain macro-F1": "A", "TOST equivalence": "A"}
    adjusted_rows = {"macro-CCE", "cond. macro-CCE", "macro-CR",
                     "in-domain macro-F1", "TOST equivalence"}
    en_counts = {"numeric_arrow_cells": 0, "tost_dash_cells": 0,
                 "numeric_p_cells": 0, "diagnostic_p_dash_cells": 0}
    for label in sorted(expected_rows):
        row = table.get(label)
        if row is None:
            continue
        if _norm(row[7]) != families[label]:
            _failure(failures, f"tab:mitig.{label}.family",
                     f"manuscript={_norm(row[7])!r}; expected={families[label]!r}", kind="structure")
        for arch, arrow_col, raw_col, adjusted_col in (
            ("bert", 1, 2, 3), ("roberta", 4, 5, 6),
        ):
            record = computed[arch][label]
            prefix = f"tab:mitig.{arch}.{label}"
            if _check_arrow(f"{prefix}.arrow", row[arrow_col], record["arrow"], failures):
                en_counts["tost_dash_cells" if record["arrow"] is None
                          else "numeric_arrow_cells"] += 1
            if _check_scalar(f"{prefix}.p_raw", row[raw_col], raw[(arch, label)], failures):
                en_counts["numeric_p_cells"] += 1
            if label in adjusted_rows:
                if _check_scalar(f"{prefix}.p_adj", row[adjusted_col],
                                 adjusted[(arch, label)], failures):
                    en_counts["numeric_p_cells"] += 1
            else:
                if _check_dash(f"{prefix}.p_adj", row[adjusted_col], failures):
                    en_counts["diagnostic_p_dash_cells"] += 1

    print("\n--- Chinese Table VII (same original Apple-MPS record) ---")
    zh_to_canonical = {
        "合并 CCE": "pooled CCE",
        "宏平均 CCE": "macro-CCE",
        "条件宏平均 CCE（裸事实判对）": "cond. macro-CCE",
        "宏平均 CR": "macro-CR",
        "负面事实 CCE": "neg-fact CCE",
        "正面事实 CCE": "pos-fact CCE",
        "域内宏平均F₁": "in-domain macro-F1",
        "TOST等价性": "TOST equivalence",
    }
    zh_table = _required_markdown_table(
        zh,
        ["端点", "BERT 基线→增强", "原始p", "调整p",
         "RoBERTa 基线→增强", "原始p", "调整p", "族"],
        set(zh_to_canonical), failures,
    )
    zh_counts = {"numeric_arrow_cells": 0, "tost_dash_cells": 0,
                 "numeric_p_cells": 0, "diagnostic_p_dash_cells": 0}
    for zh_label, label in zh_to_canonical.items():
        row = zh_table.get(zh_label)
        if row is None:
            continue
        if _markdown_norm(row[7]) != families[label]:
            _failure(failures, f"zh.tab:mitig.{label}.family",
                     f"manuscript={_markdown_norm(row[7])!r}; expected={families[label]!r}",
                     kind="structure")
        for arch, arrow_col, raw_col, adjusted_col in (
            ("bert", 1, 2, 3), ("roberta", 4, 5, 6),
        ):
            record = computed[arch][label]
            prefix = f"zh.tab:mitig.{arch}.{label}"
            if _check_arrow(f"{prefix}.arrow", _markdown_cell(row[arrow_col]),
                            record["arrow"], failures):
                zh_counts["tost_dash_cells" if record["arrow"] is None
                          else "numeric_arrow_cells"] += 1
            if _check_scalar(f"{prefix}.p_raw", _markdown_cell(row[raw_col]),
                             raw[(arch, label)], failures):
                zh_counts["numeric_p_cells"] += 1
            if label in adjusted_rows:
                if _check_scalar(f"{prefix}.p_adj", _markdown_cell(row[adjusted_col]),
                                 adjusted[(arch, label)], failures):
                    zh_counts["numeric_p_cells"] += 1
            elif _check_dash(f"{prefix}.p_adj", _markdown_cell(row[adjusted_col]), failures):
                zh_counts["diagnostic_p_dash_cells"] += 1
    replication["original_mitigation"] = {
        "status": "RECOMPUTED_FROM_ORIGINAL_PER_SEED_RECORDS", "hardware": "Apple MPS",
        "table_authorized_by_cuda": False,
        "family_R": {"definition": "three cue-reliance macro endpoints across two architectures",
                     "n_tests": 6},
        "family_A": {"definition": "two macro-F1 difference tests plus two TOST tests",
                     "n_tests": 4},
        "conditional_endpoint_provenance": (
            "The original aggregate JSON does not retain per-polarity conditional counts; "
            "its displayed values are reproducible from that record but strict two-stratum "
            "membership cannot be reconstructed from the surviving original artifact."),
    }
    return {"english": en_counts, "chinese": zh_counts}


def _validate_cuda_replication(rows: list[dict[str, str]], ctx: dict[str, str],
                               conflicting: list[dict[str, str]],
                               expected_keys: set[tuple[str, str]],
                               failures: list[dict[str, Any]],
                               replication: dict[str, Any]) -> None:
    print("\n--- CUDA mitigation replication (reporting only) ---")
    by_arch: dict[str, Any] = {}
    observed: set[tuple[str, str, int, str]] = set()
    all_degeneracies: list[dict[str, Any]] = []
    for arch in ("bert", "roberta"):
        result = recompute_mitigation(arch, rows, ctx, conflicting, expected_keys)
        records = result.pop("_degeneracies")["records"]
        for rec in records:
            observed.add((rec["arch"], rec["condition"], rec["seed"], rec["missing_stratum"]))
            all_degeneracies.append(rec)
        by_arch[arch] = result
    if observed != EXPECTED_CUDA_DEGENERATE:
        _failure(failures, "CUDA_DEGENERACY_SET",
                 f"observed={sorted(observed)!r}; expected={sorted(EXPECTED_CUDA_DEGENERATE)!r}",
                 kind="not_assessable_contract")
    else:
        print("  [EXPECTED_NOT_ASSESSABLE] conditional macro-CCE has exactly the "
              "three locked empty-stratum cells")
    replication["cuda_mitigation"] = {
        "status": "COMPLETE_WITH_NOT_ASSESSABLE_ENDPOINT",
        "role": "cross-hardware replication finding; does not authorize original table values",
        "hardware": "CUDA T4", "authorizes_original_table": False,
        "expected_degenerate_set": [list(item) for item in sorted(EXPECTED_CUDA_DEGENERATE)],
        "observed_degenerate_cells": all_degeneracies, "endpoints": by_arch,
    }


def _run(tex_path: Path, zh_path: Path) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    known: list[dict[str, Any]] = []
    replication: dict[str, Any] = {}
    tex = tex_path.read_text(encoding="utf-8")
    zh = zh_path.read_text(encoding="utf-8")
    from semantic_contracts import table_structure, method_failures, load_contracts
    failures.extend(table_structure(tex))
    failures.extend(method_failures({'docs/manuscript.tex': tex, 'docs/manuscript_zh.md': zh},
                                    load_contracts(), table_only=True))
    rows, ctx, conflicting, expected_keys = _design()
    computed_ft = _validate_stratified(
        tex, rows, ctx, conflicting, expected_keys, failures, replication)
    _validate_rq1(tex, computed_ft, failures, known)
    bilingual_table_contract = _validate_mitigation(tex, failures, replication, zh)
    _validate_cuda_replication(rows, ctx, conflicting, expected_keys, failures, replication)
    return {
        "schema_version": "round16.metric-table-verification.v2",
        "status": "PASS" if not failures else "FAIL", "run_id": str(uuid.uuid4()),
        "manuscript_sha256": _sha256(tex_path),
        "manuscript_zh_sha256": _sha256(zh_path),
        "checker_sha256": _sha256(Path(__file__).resolve()),
        "root": str(ROOT), "manuscript": str(tex_path),
        "manuscript_zh": str(zh_path), "failures": failures,
        "known_discrepancies": known, "replication": replication,
        "bilingual_table_contract": bilingual_table_contract,
    }


def _args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", nargs="?", help="root-relative or absolute LaTeX manuscript")
    parser.add_argument("--zh-manuscript", help="root-relative or absolute Chinese Markdown manuscript")
    parser.add_argument("--json", dest="json_path", help="atomic JSON output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _args(argv)
    tex_path = Path(args.manuscript) if args.manuscript else DEFAULT_TEX
    if not tex_path.is_absolute():
        tex_path = ROOT / tex_path
    zh_path = Path(args.zh_manuscript) if args.zh_manuscript else DEFAULT_ZH
    if not zh_path.is_absolute():
        zh_path = ROOT / zh_path
    out_path = Path(args.json_path) if args.json_path else None
    if out_path is not None and not out_path.is_absolute():
        out_path = ROOT / out_path
    run_id = str(uuid.uuid4())
    try:
        if not tex_path.is_file():
            raise InputContractError(f"manuscript is missing: {tex_path}")
        if not zh_path.is_file():
            raise InputContractError(f"Chinese manuscript is missing: {zh_path}")
        print(f"=== Verifying {tex_path} and {zh_path} ===")
        payload = _run(tex_path, zh_path)
    except Exception as exc:
        payload = {
            "schema_version": "round16.metric-table-verification.v2", "status": "ERROR",
            "run_id": run_id,
            "manuscript_sha256": _sha256(tex_path) if tex_path.is_file() else None,
            "manuscript_zh_sha256": _sha256(zh_path) if zh_path.is_file() else None,
            "checker_sha256": _sha256(Path(__file__).resolve()),
            "root": str(ROOT), "manuscript": str(tex_path),
            "manuscript_zh": str(zh_path),
            "failures": [{"id": "CHECKER_ERROR", "kind": "error",
                          "detail": f"{type(exc).__name__}: {exc}"}],
            "known_discrepancies": [], "replication": {},
            "bilingual_table_contract": {},
        }
        if out_path is not None:
            _atomic_json(out_path, payload)
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2
    if out_path is not None:
        _atomic_json(out_path, payload)
    print(f"\n=== {payload['status']}: {len(payload['failures'])} failure(s), "
          f"{len(payload['known_discrepancies'])} locked known discrepancy record(s) ===")
    for item in payload["failures"]:
        print(f"  ! {item['id']}: {item['detail']}")
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Format-repaired view of the v62 benchmark outputs (decided 2026-12-04; see benchmarking/v62-methods-decisions.md).

Why: every row run_v62.py sets aside (_row_issues.csv, "N fields, not 6") is a CSV quoting error on a field
that holds commas or quotation marks -- the content is there, the escaping is wrong. The MAIN scores count
those rows as missed (and report each model's malformation rate). This script builds a SECOND view in which
one deterministic repair is applied, identically, to every model's saved raw response, so that
  (a) the score loss due to formatting can be separated from annotation quality, and
  (b) the variance runs (runs 1-3) can be compared on complete tables.
No API calls; the main outputs are never changed.

The repair (per malformed record, from the model's own response text):
  1. Anchor on the Type of Source: find ',<Type>,' where <Type> is one of the six types or Unresolved
     (quoted or not, any case). Left of it is the Sourced Statement; right of it must parse as exactly
     4 fields (Name, Title, Source Descriptors, Source Justification). Anchors are tried left to right
     and the first that gives 4 fields wins.
  2. Clean each field: drop one pair of outer straight quotes (or a lone one at either end when the
     field has an odd number of straight quotes -- the other half was never written), un-double "" -> ", collapse any remaining
     run of straight quotes to one, trim.
  3. A record that spans several lines is first repaired line by line (a broken quote can swallow the
     next rows); only if that fails is it repaired as one record.
  Anything that still doesn't give 6 fields (e.g. an unquoted comma in Name/Title/SD/SJ, which is
  ambiguous) stays unrepaired and is listed in the log. Rows the main parser kept are kept unchanged.

Usage (repo root; base python3, which has requests for the run_v62 import):
    python3 v62_repair.py                 # all runs, all models -> llm_results/v62_benchmark/repaired/
    python3 v62_repair.py --selftest      # checks on the quoting-error examples found 2026-12-04
Outputs: repaired/run{R}/story{NN}_{model}_v62.csv (every story x model with a saved, non-truncated
response), repaired/repair_log.csv (one line per malformed record: repaired or not, raw text, result),
repaired/SUMMARY.txt (per model: rows, malformed, repaired, unrepaired). Re-run after any new responses.
"""
import argparse, collections, csv, glob, io, os, re, sys

import run_v62 as R

csv.field_size_limit(10**9)
OUT_ROOT = os.path.join("llm_results", "v62_benchmark")
TYPE_NAMES = ["Named Person", "Named Organization", "Document", "Anonymous Source", "Unnamed Person",
              "Unnamed Group of People", "Unresolved"]
# longest first so "Unnamed Group of People" wins over "Unnamed Person" never matching wrongly
TYPE_RE = re.compile(r',\s*"*\s*(?P<t>' + "|".join(sorted(map(re.escape, TYPE_NAMES), key=len, reverse=True))
                     + r')\s*"*\s*,', re.IGNORECASE)


def table_body(text: str):
    """The CSV table of a response, located exactly as run_v62.extract_csv_rows does.
    Returns (body, skip_first) or None when the parser found no table."""
    text = text.replace("\r\n", "\n")
    blocks = re.findall(r"```(?:csv)?\s*\n(.*?)\n?```", text, flags=re.DOTALL)
    for b in blocks:
        if "Sourced Statement" in b:
            text = b
            break
    else:
        text = blocks[0] if blocks else re.sub(r"```(?:csv)?", "", text)
    m = re.search(r'^\s*"?Sourced Statement"?\s*,', text, flags=re.MULTILINE)
    if m:
        return text[m.start():].strip(), True
    rows, _, _ = R.extract_csv_rows(text)
    return (text.strip(), False) if rows is not None else None


def records(body: str):
    """csv records of the body, each with the raw text it was read from."""
    lines = body.split("\n")
    consumed = []

    def feed():
        for ln in lines:
            consumed.append(ln)
            yield ln + "\n"
    reader = csv.reader(feed(), skipinitialspace=True)
    for fields in reader:
        raw = "\n".join(consumed)
        consumed.clear()
        yield fields, raw


def clean(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    elif s.count('"') % 2 == 1 and (s[:1] == '"') != (s[-1:] == '"'):
        s = s[1:] if s[:1] == '"' else s[:-1]  # half of a field-quote pair (the other half was never written)
    s = s.replace('""', '"')
    s = re.sub(r'"{2,}', '"', s)
    return s.strip()


def repair_text(raw: str):
    """One malformed record (or line) -> 6 fields, or None."""
    flat = raw.replace("\n", " ")
    for m in TYPE_RE.finditer(flat):
        ss, rest = flat[:m.start()], flat[m.end():]
        rf = next(csv.reader([rest], skipinitialspace=True), [])
        if len(rf) == 4 and clean(ss):
            t = next(x for x in TYPE_NAMES if x.lower() == m.group("t").lower())
            return [clean(ss), t] + [clean(x) for x in rf]
    return None


def repair_record(raw: str):
    """Returns (rows, unrepaired_texts)."""
    parts = [p for p in raw.split("\n") if p.strip()]
    if len(parts) > 1:
        rows, ok = [], True
        for p in parts:
            f = next(csv.reader([p], skipinitialspace=True), [])
            r = f if len(f) == len(R.HEADER) else repair_text(p)
            if r is None:
                ok = False
                break
            rows.append(r)
        if ok:
            return rows, []
    r = repair_text(raw)
    return ([r], []) if r else ([], [raw])


def repair_response(text: str):
    """Returns (rows, log) for one saved response; rows the main parser keeps are kept unchanged."""
    tb = table_body(text)
    if tb is None:
        return None, []
    body, skip_first = tb
    rows, log = [], []
    for i, (fields, raw) in enumerate(records(body)):
        if (skip_first and i == 0) or not any(f.strip() for f in fields):
            continue
        if len(fields) == len(R.HEADER):
            rows.append(fields)
            continue
        fixed, bad = repair_record(raw)
        rows.extend(fixed)
        log.append({"row_in_table": i, "n_fields": len(fields), "status": "repaired" if fixed else "unrepaired",
                    "rows_out": len(fixed), "raw": raw, "repaired": " || ".join(" | ".join(r) for r in fixed)})
    return rows, log


def main(out_root: str):
    dest = os.path.join(out_root, "repaired")
    stats = collections.defaultdict(collections.Counter)
    log_rows = []
    for raw_path in sorted(glob.glob(os.path.join(out_root, "run*", "story*_raw.txt"))):
        base = raw_path[:-len("_raw.txt")]
        if os.path.exists(base + "_TRUNCATED.csv") or not os.path.exists(base + ".csv"):
            continue
        run = os.path.basename(os.path.dirname(base))
        name = os.path.basename(base)
        model = re.search(r"story\d+_(.+)_v\d+", name).group(1)
        text = R.read(raw_path)
        rows, log = repair_response(text)
        main_rows, _, _ = R.extract_csv_rows(text)
        # the repaired view must contain every row the main parser kept, unchanged and in order
        kept = [r for r in (rows or []) if r in (main_rows or [])]
        if kept != (main_rows or []):
            stats[model]["MISMATCH with main parser"] += 1
        os.makedirs(os.path.join(dest, run), exist_ok=True)
        R.write_csv(os.path.join(dest, run, name + ".csv"), rows or [])
        s = stats[model]
        s["responses"] += 1
        s["rows (main)"] += len(main_rows or [])
        s["rows (repaired view)"] += len(rows or [])
        for e in log:
            s["malformed records"] += 1
            s[e["status"]] += 1
            log_rows.append({"model": model, "run": run[3:], "story": int(re.search(r"story(\d+)", name).group(1)), **e})
    with open(os.path.join(dest, "repair_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "run", "story", "row_in_table", "n_fields", "status", "rows_out",
                                          "raw", "repaired"], quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(log_rows)
    cols = ["responses", "rows (main)", "rows (repaired view)", "malformed records", "repaired", "unrepaired",
            "MISMATCH with main parser"]
    lines = [f"v62 format-repaired view (v62_repair.py) -- {out_root}", "",
             f"{'model':22}" + "".join(f"{c:>24}" for c in cols)]
    for m in sorted(stats):
        lines.append(f"{m:22}" + "".join(f"{stats[m][c]:>24}" for c in cols))
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(dest, "SUMMARY.txt"), "w") as f:
        f.write(report + "\n")


def selftest():
    hdr = '"Sourced Statement","Type of Source","Name of Source","Title of Source","Source Descriptors","Source Justification"\n'
    cases = [
        ("A curly opening quote, no field quote",
         '“In many ways, she said, conditions got worse.”","Named Person","Angela Villarreal","curator","null","null"',
         ["“In many ways, she said, conditions got worse.”", "Named Person", "Angela Villarreal", "curator", "null", "null"]),
        ("B outer quote missing",
         '""The pathway is credible, aggressive, and rapid,"" the document said.","Document","null","null","order","an order"',
         ['"The pathway is credible, aggressive, and rapid," the document said.', "Document", "null", "null", "order", "an order"]),
        ("C one quote too many (Nemotron)",
         '""""It\'s obvious, but not insurmountable,"" Matt Wolking said.","Named Person","Matt Wolking","strategist","null","null"',
         ['"It\'s obvious, but not insurmountable," Matt Wolking said.', "Named Person", "Matt Wolking", "strategist", "null", "null"]),
        ("C closing quote count off (DeepSeek)",
         '"""It\'s not a nice place to dive,"" Paasi said. ""The guy was strong."""","Named Person","Mikko Paasi","Lead rescue diver","diver","null"',
         ['"It\'s not a nice place to dive," Paasi said. "The guy was strong."', "Named Person", "Mikko Paasi", "Lead rescue diver", "diver", "null"]),
    ]
    fails = 0
    for label, line, want in cases:
        rows, log = repair_response(hdr + line + "\n")
        ok = rows == [want] and log and log[0]["status"] == "repaired"
        fails += not ok
        print(("PASS " if ok else "FAIL ") + label + ("" if ok else f"\n   got {rows}"))
    # D: unquoted comma in Title is ambiguous -> must stay unrepaired, not guessed
    rows, log = repair_response(hdr + '"A quote.",Named Person,Lorrain Taylor,founder of 1,000 Mothers,mother,"null"\n')
    ok = rows == [] and log[0]["status"] == "unrepaired"
    fails += not ok
    print(("PASS " if ok else "FAIL ") + "D unquoted comma in Title stays unrepaired")
    # two rows swallowed by a broken quote are split back into two rows
    two = ('""Broken, start."","Named Person","A","t","null","null"\n'
           '"Fine, row.","Document","null","null","report","a report"\n')
    rows, log = repair_response(hdr + two)
    ok = len(rows) == 2 and rows[1][1] == "Document"
    fails += not ok
    print(("PASS " if ok else "FAIL ") + f"swallowed next row is split back out (got {len(rows)} rows)")
    # a clean table passes through unchanged
    clean_tbl = hdr + '"Plain, fine.","Named Person","B","t","null","null"\n'
    ok = repair_response(clean_tbl)[0] == R.extract_csv_rows(clean_tbl)[0]
    fails += not ok
    print(("PASS " if ok else "FAIL ") + "clean table identical to the main parser")
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(a.out_root)

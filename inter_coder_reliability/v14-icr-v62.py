"""ICR for the v62 schema (6 fields) on aligned dual-coded pairs -- V1 (as coded) vs V2 (interpretive only).

Written 2026-12-03. Run from the repo root in the llm-news env (see inter_coder_reliability/CLAUDE.md):
    python inter_coder_reliability/align_pairs.py          # rebuild V1/V2 from the coder copies + adjudication log
    python inter_coder_reliability/v14-icr-v62.py           # score both; per-item distances go to icr_v62/*-items.txt
Input: inter_coder_reliability/2026/icr_v62/{V1,V2}-{sz,av}.csv (row-aligned by align_pairs.py; a row only one
coder has is an empty partner row). Method, unchanged from v13all-icrclaude.py (imported, not copied, so the
July/October numbers stay comparable): Krippendorff's alpha per field with the same distance functions
(semantic: SS, SJ, Title; fuzzy: Name; nominal on the canonical taxonomy: Type), the same missing-value
rules, and the same SS gate (a row one coder lacks counts against SS only). Gwet's AC1 for Type.
New in v14: Source Descriptors (distance = 1 - Jaccard overlap of descriptor sets, via v62_scoring), the V1/V2
comparison, and a plain-agreement table using the benchmark's own matching rules.
"""
import contextlib, importlib.util, io, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import v62_scoring as v62

spec = importlib.util.spec_from_file_location("v13", os.path.join(HERE, "v13all-icrclaude.py"))
v13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v13)

DIR = os.path.join(HERE, "2026", "icr_v62")
COLS = ["Sourced Statements", "Type of Source", "Name of Source", "Title of Source",
        "Source Descriptors", "Source Justification"]
GATED = set(COLS) - {"Sourced Statements"}
MISSING = v13.MISSING_SENTINEL


def load(version):
    dfs = []
    for side in ("sz", "av"):
        df = pd.read_csv(os.path.join(DIR, f"{version}-{side}.csv"), dtype=str, keep_default_na=False)
        for c in COLS:
            df[c] = [MISSING if not str(x).strip() or str(x).strip().lower() == "null" else x for x in df[c]]
        df["Type of Source"] = [v13.canonicalize_type_of_source(x, f"{version}-{side}", i + 1)
                                for i, x in enumerate(df["Type of Source"])]
        df["item_id"] = range(1, len(df) + 1)
        dfs.append(df)
    assert len(dfs[0]) == len(dfs[1]), "aligned files must have the same number of rows"
    return dfs


def sd_distance(a, b):
    if v13._is_missing(a) and v13._is_missing(b):
        return 0.0
    if v13._is_missing(a) or v13._is_missing(b):
        return 1.0
    x, y = v62.descriptor_set(a), v62.descriptor_set(b)
    return 0.0 if not x and not y else 1 - len(x & y) / len(x | y)


def alphas(df1, df2, model):
    gate = v13.compute_ss_gate_mask(df1, df2)
    sem = {c: v13.build_cached_semantic_distance_fn(model, list(df1[c]) + list(df2[c]))
           for c in ("Sourced Statements", "Source Justification", "Title of Source")}
    fns = {"Sourced Statements": sem["Sourced Statements"], "Type of Source": v13.nominal_distance_metric,
           "Name of Source": v13.fuzzy_distance_metric, "Title of Source": sem["Title of Source"],
           "Source Descriptors": sd_distance, "Source Justification": sem["Source Justification"]}
    out = {}
    for c in COLS:
        out[c] = v13.calculate_icr_for_column(df1, df2, c, fns[c], gate_mask=gate if c in GATED else None)
    out["AC1"] = v13.compute_gwet_ac1_for_type_of_source(df1, df2, gate)
    return out, gate


def plain(df1, df2, gate):
    """Share of comparable items on which the two coders agree, by the benchmark's matching rules."""
    blank = v13._is_missing
    def same(f, a, b):
        if blank(a) and blank(b):
            return True
        if blank(a) or blank(b):
            return False
        if f == "Sourced Statements":
            return v62.norm(a) == v62.norm(b)
        if f == "Type of Source":
            return a == b
        if f == "Name of Source":
            return v62.fuzz.ratio(v62.norm(a), v62.norm(b)) >= 90
        if f == "Title of Source":
            return v62.norm(a) == v62.norm(b)
        if f == "Source Descriptors":
            return v62.descriptor_set(a) == v62.descriptor_set(b)
        return v62.token_f1(a, b) >= 0.5          # Source Justification, as eval_v62
    res = {}
    for f in COLS:
        idx = range(len(df1)) if f == "Sourced Statements" else [i for i in range(len(df1)) if gate[i]]
        n = len(idx)
        k = sum(same(f, df1.iloc[i][f], df2.iloc[i][f]) for i in idx)
        res[f] = (k, n)
    return res


def main():
    model = v13.load_semantic_model()
    results = {}
    for version in ("V1", "V2"):
        df1, df2 = load(version)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):          # v13 prints every item's distance: keep it in a file
            a, gate = alphas(df1, df2, model)
        with open(os.path.join(DIR, f"{version}-items.txt"), "w") as fh:
            fh.write(buf.getvalue())
        one_sided = int((~gate).sum())
        results[version] = (a, plain(df1, df2, gate), len(df1), one_sided)

    lines = ["ICR, v62 schema: 13 adjudicated GT-II dual-coded pairs (SZ vs AV)", "",
             "V1 = interpretive + technical (copies as coded); V2 = interpretive only (technical misses and",
             "shared errors corrected from adjudication-log.csv). Items = aligned row pairs; a row only one coder",
             "has counts against Sourced Statements and is left out of the other fields (the SS gate).", ""]
    for version, (a, p, n, one) in results.items():
        lines.append(f"{version}: {n} items, {one} with a row from only one coder")
    lines += ["", "Krippendorff's alpha              V1        V2"]
    for c in COLS:
        cell = lambda r: "undef." if r[0] != r[0] else f"{r[0]:.4f}"
        lines.append(f"  {c:30} {cell(results['V1'][0][c]):>8}  {cell(results['V2'][0][c]):>8}")
    lines.append(f"  {'Type of Source: Gwet AC1':30} {results['V1'][0]['AC1']:8.4f}  {results['V2'][0]['AC1']:8.4f}")
    lines += ["", "Plain agreement (benchmark matching rules)   V1              V2",
              "  (SS: identical statement, over all items; other fields: over items both coded;",
              "   Name fuzzy >= 90; Title same wording; SD same descriptor set; SJ token F1 >= 0.5)"]
    for c in COLS:
        cell = lambda r: f"{r[0]}/{r[1]} = {100 * r[0] / r[1]:5.1f}%" if r[1] else "n/a"
        lines.append(f"  {c:30} {cell(results['V1'][1][c]):>16}  {cell(results['V2'][1][c]):>16}")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(DIR, "icr_v62_results.txt"), "w") as fh:
        fh.write(report + "\n")


if __name__ == "__main__":
    main()

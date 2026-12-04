"""Self-tests for the v62 ICR pipeline (align_pairs.py + v14-icr-v62.py). Written 2026-12-03.

Run from the repo root in the llm-news env:
    python inter_coder_reliability/test_icr_v62.py
Writes only to a temporary folder; the real icr_v62/ outputs are untouched.

1. Identity: every SZ original aligned against itself must pair every row ("paired"), and score
   alpha = 1.0 and 100% plain agreement on all six fields.
2. Planted differences, each on a copy of the identity data, one field at a time: the planted field
   must drop below 1.0 and every other field must stay at 1.0. Removing a row from one side must
   lower only Sourced Statements (the other fields are gated, as in v13).
"""
import copy, csv, importlib.util, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ap = load_module("align_pairs", "align_pairs.py")
v14 = load_module("v14", "v14-icr-v62.py")
FAIL = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def build(tmp, name, pairs):
    """pairs: {story: (sz_rows, av_rows)} -> aligned CSVs tmp/{name}-sz.csv / -av.csv; returns labels."""
    out_sz, out_av, labels, n = [], [], [], 0
    for story, (sz, av) in pairs.items():
        for s, a, label in ap.align(story, sz, av):
            n += 1
            blank = ["" for _ in ap.FIELDS]
            out_sz.append([n, story, label] + ([s[f] for f in ap.FIELDS] if s else blank))
            out_av.append([n, story, label] + ([a[f] for f in ap.FIELDS] if a else blank))
            labels.append(label)
    ap.write(os.path.join(tmp, f"{name}-sz.csv"), out_sz)
    ap.write(os.path.join(tmp, f"{name}-av.csv"), out_av)
    return labels


def score(tmp, name, model):
    v14.DIR = tmp
    df1, df2 = v14.load(name)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        a, gate = v14.alphas(df1, df2, model)
    return a, v14.plain(df1, df2, gate)


def is_one(x):
    return x == x and abs(x - 1.0) < 1e-5  # NaN (undefined) is not 1.0; semantic distance of identical texts is ~ -1e-7 (float), giving alpha 1.0000001


def main():
    model = v14.v13.load_semantic_model()
    base = {s: ap.rows_of(os.path.join(ap.D26, szf)) for s, (szf, _, _) in ap.PAIRS.items()}
    tmp = tempfile.mkdtemp(prefix="icr_selftest_")
    print(f"temp folder: {tmp}\n\n1. Identity (each SZ original against itself)")
    labels = build(tmp, "ID", {s: (r, copy.deepcopy(r)) for s, r in base.items()})
    n_rows = sum(len(r) for r in base.values())
    check(len(labels) == n_rows and all(l == "paired" for l in labels),
          f"alignment pairs all {n_rows} rows 1:1 (got {len(labels)} items, {labels.count('paired')} paired)")
    a, p = score(tmp, "ID", model)
    for c in v14.COLS:
        check(is_one(a[c][0]), f"alpha {c} = 1.0 (got {a[c][0]})")
        check(p[c][0] == p[c][1], f"plain {c} = 100% ({p[c][0]}/{p[c][1]})")
    check(abs(a["AC1"] - 1.0) < 1e-9, f"AC1 Type = 1.0 (got {a['AC1']})")

    # 2. planted differences: (label, field changed, mutate(av_rows_by_story) )
    def plant_field(field, value_fn, n=4):
        def mut(pairs):
            k = 0
            for s in pairs:
                for r in pairs[s][1]:
                    if k < n and (field != "Type" or r["Type"] != "Document"):
                        r[field] = value_fn(r[field])
                        k += 1
            return pairs
        return mut
    plants = [
        ("SJ", "Source Justification", plant_field("SJ", lambda x: "the reporter notes an entirely unrelated matter")),
        ("Type", "Type of Source", plant_field("Type", lambda x: "Document")),
        ("Name", "Name of Source", plant_field("Name", lambda x: "Zzyzx Qwertyuiop")),
        ("Title", "Title of Source", plant_field("Title", lambda x: "chief underwater basket weaver")),
        ("SD", "Source Descriptors", plant_field("SD", lambda x: "astronaut")),
    ]
    print("\n2. Planted differences (AV side of the identity data)")
    for tag, col, mut in plants:
        pairs = mut({s: (r, copy.deepcopy(r)) for s, r in base.items()})
        build(tmp, f"P{tag}", pairs)
        a, p = score(tmp, f"P{tag}", model)
        check(a[col][0] < 1.0, f"[{tag}] alpha {col} drops below 1.0 (got {a[col][0]:.4f})")
        others = [c for c in v14.COLS if c != col]
        check(all(is_one(a[c][0]) for c in others),
              f"[{tag}] every other field stays 1.0 ({', '.join(f'{c.split()[0]} {a[c][0]:.3f}' for c in others)})")
    # row removed from one side: only SS may drop
    pairs = {s: (r, copy.deepcopy(r)) for s, r in base.items()}
    removed = 0
    for s in (74, 61, 112):
        pairs[s][1].pop(0)
        removed += 1
    labels = build(tmp, "PROW", pairs)
    check(labels.count("only SZ") == removed, f"[row] {removed} removed rows show as 'only SZ' (got {labels.count('only SZ')})")
    a, p = score(tmp, "PROW", model)
    check(a["Sourced Statements"][0] < 1.0, f"[row] alpha SS drops below 1.0 (got {a['Sourced Statements'][0]:.4f})")
    check(all(is_one(a[c][0]) for c in v14.GATED), "[row] the gated fields stay 1.0 (one-sided rows are left out of them)")
    print(f"\n{'ALL PASSED' if not FAIL else f'{len(FAIL)} FAILED'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

"""Align the 13 adjudicated GT-II dual-coded pairs for ICR (v62 schema, 6 fields).

Written 2026-12-03. Usage (repo root):
    python inter_coder_reliability/align_pairs.py
Writes to inter_coder_reliability/2026/icr_v62/:
    V1-sz.csv, V1-av.csv   interpretive + technical: the coders' copies as submitted
    V2-sz.csv, V2-av.csv   interpretive only: every technical item and shared error in
                           adjudication-log.csv corrected on the side(s) at fault, using the
                           adjudicated GT-II copy's values. Rebuilt from the log on every run,
                           so a revised log (reclassified items) only needs a re-run.
    V2-corrections.csv     every correction applied (or skipped, with why)
Row alignment: rows are paired by sentence overlap with eval_v62's pairing (v62_scoring.pair),
names breaking ties (joint-credit rows). A row one coder has and the other doesn't gets an empty
partner row (counts as a Sourced Statement disagreement, as the blank rows did in the 2025
100-row files). Where one coder merged statements the other split, the merged row is repeated
against each partner, so the boundary difference shows in the SS score rather than as a miss.
"""
import csv, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import v62_scoring as v

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D26 = os.path.join(ROOT, "inter_coder_reliability", "2026")
GT = os.path.join(ROOT, "benchmarking", "GT data", "GT-II")
OUT = os.path.join(D26, "icr_v62")
# story: (SZ original in 2026/, AV copy in 2026/, adjudicated copy in GT-II)
PAIRS = {
    52: ("52-East_Bay_Voters.csv", "52-Swalwell_Allegations.csv", "52-East_Bay_Voters.csv"),
    55: ("55-Chicago_Pentagon.csv", "55-Pentagon_Lab.csv", "55-Chicago_Pentagon.csv"),
    61: ("61-Atlantic_Current.csv", "61-AV_Atlantic_Current.csv", "61-Atlantic_Current.csv"),
    70: ("70-South_Bay_Whales.csv", "67-California_Ships_Whales.csv", "70-South_Bay_Whales.csv"),
    74: ("74-San_Ramon_Pride.csv", "74-AV_San_Ramon_Pride.csv", "74-San_Ramon_Pride.csv"),
    76: ("76-Ghiradelli_Square.csv", "76-AV_Ghiradelli_Deal.csv", "76-Ghiradelli_Square.csv"),
    94: ("94-SZ_Met_Gala.csv", "94-Met_Gala.csv", "94-SZ_Met_Gala.csv"),
    98: ("98-Trump_China.csv", "98-AV_Trump_China.csv", "98-Trump_China.csv"),
    108: ("108-SZ_YVA.csv", "108-Youth_POC_Climate.csv", "108-SZ_YVA.csv"),
    109: ("109-SZ_Waymo.csv", "109-Waymo_West_Valley.csv", "109-SZ_Waymo.csv"),
    112: ("112-SZ_Hantavirus.csv", "112-Hantavirus_Ship.csv", "112-SZ_Hantavirus.csv"),
    122: ("122-SZ_SJ9_Climate_Policy.csv", "122-SJ_Climate.csv", "122-SZ_SJ9_Climate_Policy.csv"),
    125: ("125-SZ_Mount_Everest.csv", "125-Everest_Climbers_Record.csv", "125-SZ_Mount_Everest.csv"),
}
FIELDS = ["SS", "Type", "Name", "Title", "SD", "SJ"]
LOGFIELD = {"SS": ["SS"], "SJ": ["SJ"], "Title": ["Title"], "Name": ["Name"], "SD": ["SD"], "Type": ["Type"]}
OUTCOLS = ["No", "Story", "Pairing", "Sourced Statements", "Type of Source", "Name of Source",
           "Title of Source", "Source Descriptors", "Source Justification"]


def rows_of(path):
    return [{k: r[k] for k in ["No"] + FIELDS} for r in v.load(path, "gt")]


def sides_to_fix(cls):
    """Which coder copy a log item corrects in V2: [] = leave as coded (interpretive / rule gap)."""
    c = cls.lower()
    if c.startswith("interpretive") or c.startswith("rule gap"):
        return []
    # technical items and shared errors: both copies take the adjudicated value. The side at
    # fault changes; the other side usually already has it, except where the decision also
    # fixed the winning coder's wording (e.g. 55.1 verbatim span, 74.7 SD "policy").
    return ["sz", "av"]


def best_match(row, cands):
    """Index of the candidate row sharing the most sentences with row (name breaks ties), or None."""
    best, key = None, None
    for k, c in enumerate(cands):
        n = len(set(v.sentences(row["SS"])) & set(v.sentences(c["SS"])))
        if not n:
            n = 1 if v.norm(row["SS"]) and v.norm(row["SS"])[:80] in v.norm(c["SS"]) else 0
        if not n:
            continue
        k2 = (n, v.fuzz.ratio(v.norm(row["Name"]), v.norm(c["Name"])))
        if key is None or k2 > key:
            best, key = k, k2
    return best


def build_v2(story, sz, av, gt, items, report):
    """Apply the log's non-interpretive items for one story to copies of the coder rows."""
    sz2, av2 = [dict(r) for r in sz], [dict(r) for r in av]
    orig = {"sz": {int(float(r["No"])): k for k, r in enumerate(sz)},
            "av": {int(float(r["No"])): k for k, r in enumerate(av)}}
    cur = {"sz": sz2, "av": av2}
    interp = {}  # (side, original row no) -> fields that have an interpretive / rule-gap item
    for it in items:
        if sides_to_fix(it["class"]):
            continue
        flds = [f for part in re.split(r"[/,]", it["field"]) for f in LOGFIELD.get(part.strip(), [])] or FIELDS
        for s in ("sz", "av"):
            if it[s + "_row"].strip():
                interp.setdefault((s, int(it[s + "_row"])), set()).update(flds)
    for it in items:
        sides = sides_to_fix(it["class"])
        if not sides:
            continue
        num = {"sz": it["sz_row"], "av": it["av_row"]}
        have = {s: orig[s].get(int(num[s])) if num[s].strip() else None for s in ("sz", "av")}
        ref = next((cur[s][have[s]] for s in ("sz", "av") if have[s] is not None), None)
        g = best_match(ref, gt) if ref else None
        if it["kind"] in ("row",) or it["field"] == "row":
            for s in sides:
                if g is None and have[s] is not None:           # decision: leave the row out
                    cur[s][have[s]] = None
                    report.append([story, it["item"], s, "row removed", it["class"]])
                elif g is not None and have[s] is None:         # decision: the row belongs in GT
                    cur[s].append(dict(gt[g]))
                    report.append([story, it["item"], s, "row added from adjudicated GT", it["class"]])
                elif g is not None:                             # row kept, take GT's values except
                    keep = interp.get((s, int(num[s])), set())  # fields with their own interpretive item
                    changed = [f for f in FIELDS if f not in keep and v.norm(cur[s][have[s]][f]) != v.norm(gt[g][f])]
                    for f in changed:
                        cur[s][have[s]][f] = gt[g][f]
                    if changed:
                        report.append([story, it["item"], s, "row aligned to adjudicated GT: " + "/".join(changed), it["class"]])
            continue
        if g is None:
            report.append([story, it["item"], ",".join(sides), "SKIPPED: no matching adjudicated GT row", it["class"]])
            continue
        flds = [f for part in re.split(r"[/,]", it["field"]) for f in LOGFIELD.get(part.strip(), [])]
        for s in sides:
            if have[s] is None:
                cur[s].append(dict(gt[g]))
                report.append([story, it["item"], s, "row added from adjudicated GT (field item, side had no row)", it["class"]])
                continue
            keep = interp.get((s, int(num[s])), set())  # e.g. 108.7 (interpretive) and 108.10 (shared) on one SJ
            done = [f for f in flds if f not in keep]
            for f in done:
                cur[s][have[s]][f] = gt[g][f]
            if done:
                report.append([story, it["item"], s, "set " + "/".join(done) + " to adjudicated GT", it["class"]])
            if keep & set(flds):
                report.append([story, it["item"], s, "left as coded (field has an interpretive item): " + "/".join(sorted(keep & set(flds))), it["class"]])
    out = {"sz": [r for r in sz2 if r], "av": [r for r in av2 if r]}
    def covered(g, rows):
        return any(v.norm(r["SS"]) == v.norm(g["SS"]) and v.fuzz.ratio(v.norm(r["Name"]), v.norm(g["Name"])) >= 90
                   and v.norm(r["Type"]) == v.norm(g["Type"]) for r in rows)
    for g in gt:  # a row the adjudication created that neither coder had (e.g. 112.3's "US" row)
        if not covered(g, out["sz"]) and not covered(g, out["av"]):
            for s in ("sz", "av"):
                # a row with the same statement that covers no other GT row is this source, typed wrongly
                # (112.3: AV's "US officials" Unnamed Group row -> Named Organization "US"): align it
                same = [r for r in out[s] if v.norm(r["SS"]) == v.norm(g["SS"]) and not any(covered(h, [r]) for h in gt)]
                if same:
                    same[0].update({f: g[f] for f in FIELDS})
                    report.append([story, "(new row)", s, "row with this statement aligned to adjudicated GT: " + g["SS"][:60], "shared error / new row"])
                else:
                    out[s].append(dict(g))
                    report.append([story, "(new row)", s, "adjudicated GT row added (coder had none): " + g["SS"][:60], "shared error / new row"])
    return out["sz"], out["av"]


def align(story, sz, av):
    """Return aligned (sz_row or None, av_row or None, pairing label) triples."""
    S = [dict(r, i=k, Sents=v.sentences(r["SS"])) for k, r in enumerate(sz)]
    A = [dict(r, i=k, Sents=v.sentences(r["SS"])) for k, r in enumerate(av)]
    p = v.pair(S, A)
    out = []
    for k, s in enumerate(sz):
        j = p.model_for(k)
        if j is None:
            out.append((s, None, "only SZ"))
        else:
            out.append((s, av[j], "paired" if k in p.primary else "SZ split, AV merged"))
    for j, a in enumerate(av):
        if j in p.split:
            out.append((sz[p.split[j]], a, "AV split, SZ merged"))
        elif not p.model_paired(j):
            out.append((None, a, "only AV"))
    return out


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(OUTCOLS)
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(D26, "adjudication-log.csv"), newline="") as fh:
        log = list(csv.DictReader(fh))
    report, summary = [], []
    for version in ("V1", "V2"):
        out_sz, out_av, n = [], [], 0
        for story, (szf, avf, gtf) in PAIRS.items():
            sz, av = rows_of(os.path.join(D26, szf)), rows_of(os.path.join(D26, avf))
            if version == "V2":
                gt = rows_of(os.path.join(GT, gtf))
                sz, av = build_v2(story, sz, av, gt, [x for x in log if int(x["story"]) == story], report)
            for s, a, label in align(story, sz, av):
                n += 1
                blank = ["" for _ in FIELDS]
                out_sz.append([n, story, label] + ([s[f] for f in FIELDS] if s else blank))
                out_av.append([n, story, label] + ([a[f] for f in FIELDS] if a else blank))
        write(os.path.join(OUT, f"{version}-sz.csv"), out_sz)
        write(os.path.join(OUT, f"{version}-av.csv"), out_av)
        kinds = {}
        for r in out_sz:
            kinds[r[2]] = kinds.get(r[2], 0) + 1
        summary.append((version, n, kinds))
    with open(os.path.join(OUT, "V2-corrections.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["story", "item", "side", "correction", "class"])
        w.writerows(report)
    for version, n, kinds in summary:
        print(f"{version}: {n} aligned items -- {kinds}")
    print(f"V2 corrections applied: {sum(1 for r in report if not r[3].startswith('SKIPPED'))}, "
          f"skipped: {sum(1 for r in report if r[3].startswith('SKIPPED'))}")


if __name__ == "__main__":
    main()

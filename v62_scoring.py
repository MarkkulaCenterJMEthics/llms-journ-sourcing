"""
v62_scoring -- the v62 benchmark scores (development-of-v59.md items 78 and 80).

Used by eval_v62.py. Everything here follows the decisions of the 2026-12-02
eval review (item 78):

* Loading: GT CSVs (6 columns) and model CSVs (6 columns, the literal word
  null for empty fields) are read with the csv module, tolerant of short or
  long rows; "null"/"none"/"n/a" become empty.
* Type of Source (T1/T2): mapped to the six v62 types by exact name plus
  case/plural/underscore/spacing variants only. A model may also write
  Unresolved. A blank type is bucketed Missing, anything else Unmapped (kept
  as written). Nothing stops the run.
* Statement pairing (S1-S3, sentence overlap): both rows are split into
  sentences (never at commas); a GT row and a model row are candidates when
  they share at least one whole sentence (fuzzy >= SENT_MATCH after
  normalising quotes/case/space). Pairs are assigned one-to-one, most shared
  sentences first, then by name similarity (replicated joint-credit rows),
  then token F1. A GT row left over whose sentences sit in a model row that
  is already paired to a DIFFERENT statement counts as found (the model
  merged two statements); a left-over model row whose sentences sit in an
  already-paired GT row with a different statement counts as paired (the
  model split one). Identical-text GT rows (joint credit, Notes 12/12d) each
  need their own model row.
* Name (N1): scored on rows where GT has a Name (fuzzy > NAME_MATCH), plus
  how often the model adds a Name where GT has none.
* Title (Ti1/Ti2): lexical, two levels, no dependence on Name and no fallback
  to the SJ text -- see title_scores().
* Source Descriptors (D1): strict label-set equality and the soft per-label
  score, as in the v2 evaluator.
* Source Justification: sj_eval with token F1 (see sj_eval/common.py).
"""
import csv
import io
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from nltk.tokenize import sent_tokenize
from rapidfuzz import fuzz

SENT_MATCH = 90          # sentence-level fuzzy ratio for "same sentence"
NAME_MATCH = 80          # Name fuzzy ratio, as before
DESC_FUZZY = 80          # soft SD, as before
DESC_SEMANTIC = 0.65     # soft SD, as before
NULLISH = {"", "null", "`null`", "none", "n/a", "nan"}

GT_COLUMNS = {"Sourced Statements": "SS", "Sourced Statement": "SS", "Type of Source": "Type",
              "Name of Source": "Name", "Title of Source": "Title", "Source Descriptors": "SD",
              "Source Justification": "SJ"}
FIELDS = ["SS", "Type", "Name", "Title", "SD", "SJ"]

# ---------------------------------------------------------------- text helpers

QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "ʻ": "'", "ʼ": "'", "—": "-", "–": "-"})


def norm(text) -> str:
    """Lowercase, straight quotes and dashes, collapsed whitespace."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).translate(QUOTES).lower()).strip()


def tokens(text) -> list:
    return re.findall(r"[a-z0-9]+", norm(text).replace("'s ", " ").replace("'", ""))


def token_f1(a, b) -> float:
    """SQuAD-style token F1 between two extracted spans (0..1)."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if not common:
        return 0.0
    return 2 * common / (len(ta) + len(tb))


def sentences(text) -> list:
    """The statement's sentences, normalised; punctuation-only bits dropped."""
    out = []
    for s in sent_tokenize(str(text).translate(QUOTES)):
        s = norm(s).strip(" \"'")
        if re.search(r"[a-z0-9]", s):
            out.append(s)
    return out


# ---------------------------------------------------------------- loading

def _read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    keys = [GT_COLUMNS.get(h.strip(), h.strip()) for h in header]
    rows = []
    for raw in reader:
        if not any(c.strip() for c in raw):
            continue
        raw = (raw + [""] * len(keys))[:len(keys)]
        d = dict(zip(keys, raw))
        row = {k: ("" if str(d.get(k, "")).strip().lower() in NULLISH else str(d.get(k, "")).strip())
               for k in FIELDS}
        if row["SS"]:
            row["No"] = d.get("No", "")
            rows.append(row)
    return rows


def load(path, side):
    """Rows of a GT ("gt") or model ("model") CSV, with canonical types and sentences."""
    rows = _read_rows(path)
    for i, r in enumerate(rows):
        r["i"] = i
        r["Sents"] = sentences(r["SS"])
        r["TypeCanon"], r["TypeBucket"] = canon_type(r["Type"])
    return rows


def load_parked(path):
    """{story: [row]} from benchmarking/GT data/parked-not-defined-rows.csv. Parked rows
    take part in the pairing but are never scored (dev-doc item 75)."""
    import os
    out = defaultdict(list)
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig", newline="") as f:
        for d in csv.DictReader(f):
            m = re.match(r"(\d+)-", d.get("file", ""))
            if not m:
                continue
            row = {k: ("" if str(d.get(col, "")).strip().lower() in NULLISH else str(d.get(col, "")).strip())
                   for col, k in GT_COLUMNS.items() if col in d}
            row = {k: row.get(k, "") for k in FIELDS}
            row["No"] = d.get("original_row_no", "")
            row["parked"] = True
            out[int(m.group(1))].append(row)
    return out


# ---------------------------------------------------------------- Type of Source

CANON = ["Named Person", "Named Organization", "Document", "Anonymous Source",
         "Unnamed Person", "Unnamed Group of People", "Unresolved"]
_CANON_KEYS = {}
for _c in CANON:
    k = re.sub(r"[\s_]+", " ", _c.lower())
    _CANON_KEYS[k] = _c
# plural / "sources" variants only -- never a cross-type mapping
for _k, _c in list(_CANON_KEYS.items()):
    words = _k.split()
    plural = " ".join(words[:-1] + [words[-1] + ("" if words[-1].endswith("s") else "s")])
    _CANON_KEYS.setdefault(plural, _c)
    _CANON_KEYS.setdefault(_k + " source", _c)
    _CANON_KEYS.setdefault(_k + " sources", _c)
_CANON_KEYS["unnamed group of people"] = "Unnamed Group of People"
_CANON_KEYS["unnamed groups of people"] = "Unnamed Group of People"
_CANON_KEYS["named persons"] = "Named Person"
_CANON_KEYS["named people"] = "Named Person"
_CANON_KEYS["unnamed persons"] = "Unnamed Person"
_CANON_KEYS["documents"] = "Document"


def canon_type(raw):
    """(canonical type or '', bucket). Bucket: '' (one of the six), 'Unresolved',
    'Missing' (blank) or 'Unmapped' (anything else, kept as written)."""
    key = re.sub(r"[\s_\-]+", " ", norm(raw)).strip(" .`'\"")
    if not key:
        return "", "Missing"
    c = _CANON_KEYS.get(key)
    if c == "Unresolved":
        return c, "Unresolved"
    if c:
        return c, ""
    return raw.strip(), "Unmapped"


# ---------------------------------------------------------------- pairing

def _shared(gs, ms):
    """How many of gs's sentences have a partner in ms (one-to-one)."""
    used, n = set(), 0
    for s in gs:
        best, bj = 0, None
        for j, t in enumerate(ms):
            if j in used:
                continue
            r = fuzz.ratio(s, t)
            if r > best:
                best, bj = r, j
        if bj is not None and best >= SENT_MATCH:
            used.add(bj)
            n += 1
    return n


@dataclass
class Pairing:
    primary: dict = field(default_factory=dict)      # gt i -> model j
    merged: dict = field(default_factory=dict)       # gt i -> model j (model merged statements)
    split: dict = field(default_factory=dict)        # model j -> gt i (model split a statement)
    shared: dict = field(default_factory=dict)       # (i, j) -> shared sentence count

    def gt_found(self, i):
        return i in self.primary or i in self.merged

    def model_for(self, i):
        return self.primary.get(i, self.merged.get(i))

    def model_paired(self, j):
        return j in self.split or j in self.primary.values() or j in self.merged.values()


def pair(gt, model) -> Pairing:
    p = Pairing()
    cands = []
    for g in gt:
        for m in model:
            n = _shared(g["Sents"], m["Sents"])
            if n:
                p.shared[(g["i"], m["i"])] = n
                name_sim = fuzz.ratio(norm(g["Name"]), norm(m["Name"])) / 100
                cands.append((n, name_sim, token_f1(g["SS"], m["SS"]), g["i"], m["i"]))
    cands.sort(key=lambda c: (-c[0], -c[1], -c[2], c[3], c[4]))
    taken_m = set()
    for n, _, _, i, j in cands:
        if i in p.primary or j in taken_m:
            continue
        p.primary[i] = j
        taken_m.add(j)
    same_text = lambda a, b: fuzz.ratio(norm(a), norm(b)) >= 95
    by_model = {j: i for i, j in p.primary.items()}
    # left-over GT rows: found if the model merged them into a row paired to a different statement
    for n, _, _, i, j in cands:
        if p.gt_found(i) or j not in by_model:
            continue
        if not same_text(gt[i]["SS"], gt[by_model[j]]["SS"]):
            p.merged[i] = j
    # left-over model rows: paired if they are part of a GT statement the model split
    for n, _, _, i, j in cands:
        if p.model_paired(j) or i not in p.primary:
            continue
        if not same_text(model[j]["SS"], model[p.primary[i]]["SS"]):
            p.split[j] = i
    return p


def coverage(g, m):
    """(sentence recall, sentence precision) of one pair."""
    n_g = _shared(g["Sents"], m["Sents"])
    n_m = _shared(m["Sents"], g["Sents"])
    return (n_g / len(g["Sents"]) if g["Sents"] else 0.0,
            n_m / len(m["Sents"]) if m["Sents"] else 0.0)


# ---------------------------------------------------------------- Title of Source

ABBREV = {"ceo": "chief executive officer", "cfo": "chief financial officer", "coo": "chief operating officer",
          "cto": "chief technology officer", "rep": "representative", "reps": "representatives",
          "sen": "senator", "sens": "senators", "gov": "governor", "lt": "lieutenant", "asst": "assistant",
          "dir": "director", "dept": "department", "prof": "professor", "atty": "attorney", "gen": "general",
          "supt": "superintendent", "mgr": "manager", "exec": "executive", "vp": "vice president"}
STATUS = {"former", "retired", "then", "incoming", "interim", "acting", "outgoing", "emeritus", "late"}
STOP = {"the", "a", "an", "of", "at", "for", "in", "with", "on", "and", "to", "s"}
SYNONYMS = [{"attorney", "lawyer"}, {"spokesperson", "spokesman", "spokeswoman"},
            {"chief executive officer", "chief executive"}, {"lawmaker", "legislator"}]


def _title_words(t):
    words = []
    for w in tokens(t):
        words.extend(ABBREV.get(w, w).split())
    return words


def _title_key(t):
    words = _title_words(t)
    status = {w for w in words if w in STATUS}
    core = [w for w in words if w not in STATUS and w not in STOP]
    return core, status


def _title_pair(a, b):
    """(strict, soft) for one GT title vs one model title."""
    ca, sa = _title_key(a)
    cb, sb = _title_key(b)
    if sa != sb or not ca or not cb:
        return False, False
    strict = fuzz.token_sort_ratio(" ".join(ca), " ".join(cb)) >= 90
    if strict:
        return True, True
    A, B = set(ca), set(cb)
    soft = A <= B or B <= A or any(" ".join(ca) in s and " ".join(cb) in s for s in SYNONYMS)
    return False, bool(soft)


def split_titles(t):
    return [x.strip() for x in str(t).split(";") if x.strip() and norm(x) not in NULLISH]


def title_scores(gt_title, model_title):
    """(strict pass, soft score 0..1). Blank vs blank: (True, 1.0); one blank: (False, 0.0).
    Several titles (joined with '; ') are aligned one-to-one; strict needs every GT
    title matched strictly and no extra model titles; soft is the F1 of soft matches."""
    G, M = split_titles(gt_title), split_titles(model_title)
    if not G and not M:
        return True, 1.0
    if not G or not M:
        return False, 0.0
    pairs = sorted(((_title_pair(g, m), gi, mi) for gi, g in enumerate(G) for mi, m in enumerate(M)),
                   key=lambda x: (not x[0][0], not x[0][1], x[1], x[2]))
    ug, um, n_strict, n_soft = set(), set(), 0, 0
    for (st, so), gi, mi in pairs:
        if gi in ug or mi in um or not so:
            continue
        ug.add(gi)
        um.add(mi)
        n_soft += 1
        n_strict += st
    strict = n_strict == len(G) == len(M)
    soft = 2 * n_soft / (len(G) + len(M))
    return strict, soft


# ---------------------------------------------------------------- Source Descriptors

_semantic = None


def _semantic_match(a, b):
    global _semantic
    if _semantic is None:
        from sentence_transformers import SentenceTransformer, util
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        cache = {}

        def enc(t):
            if t not in cache:
                cache[t] = model.encode(t, convert_to_tensor=True)
            return cache[t]
        _semantic = lambda x, y: float(util.pytorch_cos_sim(enc(x), enc(y)).cpu()[0][0])
    return _semantic(a, b)


def descriptor_set(value):
    raw = norm(value)
    if raw in NULLISH:
        return set()
    return {p.strip() for p in raw.split(",") if p.strip() and p.strip() not in NULLISH}


def _desc_match(a, b):
    if a == b:
        return True
    ww = lambda x, y: re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", y) is not None
    if ww(a, b) or ww(b, a) or fuzz.ratio(a, b) >= DESC_FUZZY:
        return True
    return _semantic_match(a, b) >= DESC_SEMANTIC


def descriptor_soft(gt_value, model_value):
    """(recall, precision) of the soft per-label match, or None when both are empty."""
    G, M = sorted(descriptor_set(gt_value)), sorted(descriptor_set(model_value))
    if not G and not M:
        return None
    if not G:
        return (float("nan"), 0.0)
    if not M:
        return (0.0, float("nan"))
    order = sorted(((1.0 if g == m else fuzz.ratio(g, m) / 100, g, m) for g in G for m in M),
                   key=lambda t: (-t[0], t[1], t[2]))
    ug, um, n = set(), set(), 0
    for _, g, m in order:
        if g in ug or m in um:
            continue
        if _desc_match(g, m):
            ug.add(g)
            um.add(m)
            n += 1
    return (n / len(G), n / len(M))


# ---------------------------------------------------------------- per story

NAMED_INTERNAL = {"Named Person": "Named_Person", "Named Organization": "Named_Organization"}


def sj_frames(gt, model, p):
    """The frames sj_eval expects: gt_df / llm_df (SourceType, Name,
    Justification_Row, SourcedStatement) and result_df (GT_Row, LLM_Rows)."""
    import pandas as pd

    def frame(rows, typ):
        return pd.DataFrame({
            "SourceType": [NAMED_INTERNAL.get(r[typ], r[typ]) for r in rows],
            "Name": [r["Name"] for r in rows],
            "Justification_Row": [r["SJ"] for r in rows],
            "SourcedStatement": [r["SS"] for r in rows],
        })
    gt_df, llm_df = frame(gt, "Type"), frame(model, "TypeCanon")
    links = defaultdict(list)
    for i, j in list(p.primary.items()) + list(p.merged.items()):
        links[i].append(j)
    for j, i in p.split.items():
        links[i].append(j)
    result_df = pd.DataFrame({"GT_Row": [g["i"] for g in gt],
                              "LLM_Rows": [sorted(set(links.get(g["i"], []))) for g in gt]})
    unpaired = [m["i"] for m in model if not p.model_paired(m["i"])]
    result_df = pd.concat([result_df, pd.DataFrame({"GT_Row": [-1] * len(unpaired),
                                                    "LLM_Rows": [[j] for j in unpaired]})],
                          ignore_index=True)
    return gt_df, llm_df, result_df


def score_story(gt, model, parked=()):
    """Counts for one (story, model) and one detail record per GT row and per unpaired model row.
    `parked` rows (item 75) join the pairing as unscored GT rows: a model row paired to one
    is reported (found, and how it was typed) but counts toward no score."""
    n_gt = len(gt)
    extra = []
    for k, r in enumerate(parked):
        r = dict(r, i=n_gt + k, Sents=sentences(r["SS"]))
        r["TypeCanon"], r["TypeBucket"] = r["Type"], "Parked"
        extra.append(r)
    p = pair(gt + extra, model)
    c = Counter()
    parked_model = set()
    for r in extra:
        j = p.model_for(r["i"])
        c["parked_rows"] += 1
        if j is not None:
            parked_model.add(j)
            c["parked_found"] += 1
            m = model[j]
            c["parked_typed_" + (m["TypeBucket"] or m["TypeCanon"])] += 1
    for j, i in p.split.items():
        if i >= n_gt:
            parked_model.add(j)
    for i, j in list(p.primary.items()) + list(p.merged.items()):
        if i >= n_gt:
            parked_model.add(j)
    scored_model = [m for m in model if m["i"] not in parked_model]
    untyped_by_gt = Counter()
    detail = []
    c["gt_rows"], c["model_rows"] = len(gt), len(scored_model)
    c["gt_found"] = sum(p.gt_found(g["i"]) for g in gt)
    c["model_paired"] = sum(p.model_paired(m["i"]) for m in scored_model)
    c["gt_merged"] = sum(1 for i in p.merged if i < n_gt)
    c["model_split"] = sum(1 for j in p.split if j not in parked_model)
    for m in scored_model:
        if m["TypeBucket"]:
            c["bucket_" + m["TypeBucket"]] += 1
    for g in gt:
        j = p.model_for(g["i"])
        rec = {"gt_row": g.get("No") or g["i"] + 1, "gt_ss": g["SS"], "gt_type": g["Type"], "gt_name": g["Name"],
               "gt_title": g["Title"], "gt_sd": g["SD"], "gt_sj": g["SJ"]}
        if j is None:
            rec.update(found=False)
            detail.append(rec)
            continue
        m = model[j]
        rec.update(found=True, how="merged" if g["i"] in p.merged else "paired", model_row=j + 1,
                   model_ss=m["SS"], model_type=m["Type"], model_name=m["Name"], model_title=m["Title"],
                   model_sd=m["SD"], model_sj=m["SJ"])
        c["graded"] += 1
        if g["i"] in p.primary:
            r, pr = coverage(g, m)
            c["cov_pairs"] += 1
            c["cov_recall_sum"] += r
            c["cov_precision_sum"] += pr
            rec.update(cov_recall=round(r, 3), cov_precision=round(pr, 3))
        # Type
        ok = m["TypeCanon"] == g["Type"] and not m["TypeBucket"]
        c["type_ok"] += ok
        rec["type_ok"] = ok
        if m["TypeBucket"]:
            c["found_untyped"] += 1
            untyped_by_gt[g["Type"]] += 1
        # Name
        if g["Name"]:
            c["name_gt_n"] += 1
            n_ok = fuzz.ratio(norm(g["Name"]), norm(m["Name"])) > NAME_MATCH
            c["name_ok"] += n_ok
            rec["name_ok"] = n_ok
        else:
            c["name_absent_n"] += 1
            c["name_added"] += bool(m["Name"])
            rec["name_ok"] = not m["Name"]
        # Title
        st, so = title_scores(g["Title"], m["Title"])
        c["title_n"] += 1
        c["title_strict"] += st
        c["title_soft_sum"] += so
        if split_titles(g["Title"]):
            c["title_present_n"] += 1
            c["title_present_strict"] += st
            c["title_present_soft_sum"] += so
        else:
            c["title_absent_n"] += 1
            c["title_added"] += bool(split_titles(m["Title"]))
        rec.update(title_strict=st, title_soft=round(so, 3))
        # Source Descriptors
        G, M = descriptor_set(g["SD"]), descriptor_set(m["SD"])
        c["sd_n"] += 1
        c["sd_strict"] += G == M
        rec["sd_strict"] = G == M
        soft = descriptor_soft(g["SD"], m["SD"])
        if G:
            c["sd_present_n"] += 1
            c["sd_present_strict"] += G == M
            if soft:
                c["sd_present_soft_sum"] += soft[0]
        else:
            c["sd_absent_n"] += 1
            c["sd_added"] += bool(M)
        if M and soft:
            c["sd_model_n"] += 1
            c["sd_model_soft_prec_sum"] += soft[1]
        detail.append(rec)
    # SJ copies (v62 capture-once, Note 23): the same SJ part on 2+ rows of one named
    # source in the model output. Anonymous Source disclosures go on every row (Note 22a).
    parts_by_source = defaultdict(Counter)
    for m in model:
        if m["TypeCanon"] in NAMED_INTERNAL and m["Name"]:
            for part in {norm(x).strip(" .,") for x in m["SJ"].split("|") if norm(x) not in NULLISH}:
                parts_by_source[(m["TypeCanon"], norm(m["Name"]))][part] += 1
    c["sj_copies"] = sum(n - 1 for cnt in parts_by_source.values() for n in cnt.values() if n > 1)
    for r in extra:
        j = p.model_for(r["i"])
        rec = {"gt_row": r.get("No"), "gt_ss": r["SS"], "gt_type": r["Type"], "gt_sd": r["SD"], "how": "parked (not scored)",
               "found": j is not None}
        if j is not None:
            m = model[j]
            rec.update(model_row=j + 1, model_ss=m["SS"], model_type=m["Type"], model_name=m["Name"],
                       model_title=m["Title"], model_sd=m["SD"], model_sj=m["SJ"])
        detail.append(rec)
    for m in model:
        if not p.model_paired(m["i"]):
            detail.append({"found": None, "how": "model only", "model_row": m["i"] + 1, "model_ss": m["SS"],
                           "model_type": m["Type"], "model_name": m["Name"], "model_title": m["Title"],
                           "model_sd": m["SD"], "model_sj": m["SJ"]})
    return c, untyped_by_gt, detail, p


def rates(c):
    """The v62 headline rates from pooled counts (NaN when the denominator is 0)."""
    d = lambda a, b: c[a] / c[b] if c[b] else float("nan")
    return {
        "Stmt_Recall": d("gt_found", "gt_rows"),
        "Stmt_Precision": d("model_paired", "model_rows"),
        "Stmt_Coverage_Recall": d("cov_recall_sum", "cov_pairs"),
        "Stmt_Coverage_Precision": d("cov_precision_sum", "cov_pairs"),
        "Type": d("type_ok", "graded"),
        "Unresolved_Rows": c["bucket_Unresolved"],
        "Missing_Type_Rows": c["bucket_Missing"],
        "Unmapped_Type_Rows": c["bucket_Unmapped"],
        "Found_Untyped_Rows": c["found_untyped"],
        "Name_When_Named": d("name_ok", "name_gt_n"),
        "Name_Added_When_Absent": d("name_added", "name_absent_n"),
        "Title_Strict": d("title_strict", "title_n"),
        "Title_Soft": d("title_soft_sum", "title_n"),
        "Title_Strict_When_Present": d("title_present_strict", "title_present_n"),
        "Title_Soft_When_Present": d("title_present_soft_sum", "title_present_n"),
        "Title_Added_When_Absent": d("title_added", "title_absent_n"),
        "SD_Strict": d("sd_strict", "sd_n"),
        "SD_Strict_When_Present": d("sd_present_strict", "sd_present_n"),
        "SD_Soft_Recall_When_Present": d("sd_present_soft_sum", "sd_present_n"),
        "SD_Soft_Precision": d("sd_model_soft_prec_sum", "sd_model_n"),
        "SD_Added_When_Absent": d("sd_added", "sd_absent_n"),
        "SJ_Copies": c["sj_copies"],
        "Parked_Rows": c["parked_rows"],
        "Parked_Found": c["parked_found"],
        "Parked_Typed": "; ".join("%s %d" % (k[len("parked_typed_"):], v) for k, v in sorted(c.items())
                                  if k.startswith("parked_typed_")),
    }

# v62 prompt changelog (2026-12-02)

`system_prompt_v62.txt`/`.md` and `user_prompt_v62_csv.txt`/`.md` are v61 plus the
changes below, all approved by the user batch by batch on 2026-12-02. Item numbers
refer to `prompt-revision-list.md`, "Prospective (v62)"; that list (items 1-41) is
also the item 47 reconciliation for v62 (`development-of-v59.md` item 79). All
examples are invented (item 71). Built by `~/Documents/v62_build/build_v62_prompts.py`,
which applies each change as an exact replacement to both the .txt and the .md and
stops if any v61 anchor text is missing.

## Batch A -- Sourced Statement

| Change | Item | Where |
|---|---|---|
| A1 Note 11 rewritten: non-responses (kinds 1-6), a reason given as speech, joined to speech, "I don't have that information"; refusal/silence toward others is not SS; a withheld detail is SJ, kept from readers, not necessarily from the reporter | 16 | system Note 11 |
| A2 new Note 11a: mental-state verbs for a person are not SS without a quote or speech verb (row by row); for organizations, expert groups and polls they are | 21 (revised) | system |
| A3 Note 12a: test an unattributed sentence by content, not position | 9 | system Note 12a; user step 1 ("before, between or after") |
| A4 new Note 12b: interleaved sources | 26 | system |
| A5 new Note 12c: one row per pathway | 41d | system |
| A6 new Note 12d: two sources in one sentence -> replicate | 18 | system |
| A7 new Note 12e: primary attribution only; relayed speech (user's wording for the last two sentences) | 8, 1 | system |
| A8 new Note 12f: content vs the reporter's own analysis; lead sentences | 39 | system |
| A9 new Note 12g: laws, agreements, constitutions as Documents; petitions/referendums | 41a, 41c | system |
| A10 step 1 points to Notes 11, 11a, 12b-12g | -- | user step 1 |

## Batch B -- Type and Name of Source

| Change | Item | Where |
|---|---|---|
| B1 Note 13: place noun + institution word = Named Organization as written; place adjective = unnamed type with the institution word as Title; two typos fixed | 6 | system Note 13 |
| B2 an outlet credited by name for its own work, incl. the publishing outlet = Named Organization | 10 (outlet part) | system, Source definition |
| B3 an unnamed go-between for a named person is the source (user's wording) | 11 | system Note 8 |
| B4 a capital standing for a named country's government | 27 | system Note 8 |
| B5 full organization name only if written in full | 28 | system, Name of Source |
| B6 research by affiliated researchers = Document; journals are not sources | 22 | system, Name of Source |
| B7 a described-but-unnamed organization's document = Document; no connection to a name elsewhere unless the article makes it | 17 | system, Name of Source |
| B8 non-public documents: typed by how the reporter credits them | 20 | system, Document definition |
| B9 constitutions: Document, Name as the reporter gives it, one row each | 41b | system Note 14 |
| B10 Unresolved: keep the row, fill the other fields, never invent a type name | review 2026-12-02 | user step 2 |
| B11 Note 14 typo: "the organization is not the source" | -- | system Note 14 |
| B12 step 2 bullet pointing to these rules | -- | user step 2 |

## Batch C -- Title of Source and Source Descriptors

| Change | Item | Where |
|---|---|---|
| C1 new "Writing the Title of Source" (as written, word order, case, what stays/comes out, places, references to the organization, "; " between titles, "Dr.", "politician", "influencer"); comma-form example replaced | 29, 14, 34, 30, 24, 13, 41e | system, Title of Source |
| C2 authorship: the role only ("author," "co-author"), not the work | 31 | system Title definition; user step 7 |
| C3 Note 16 examples in the as-written form | 29 | system Note 16 |
| C4 SD rule 4 + new rule 4a: a "people who..." clause only for a lasting category | 23 | system SD rules |
| C5 SD rule 4: a region word that is part of a folk genre stays | 15 | system SD rules |
| C6 SD rule 4: more than two places -> base word | 25 | system SD rules |
| C7 step 7 points to "Writing the Title of Source" | -- | user step 7 |

## Batch D -- Source Justification

| Change | Item | Where |
|---|---|---|
| D1 Note 22 rewritten: whose channel it is; non-public document access | 33, 19 | system Note 22 |
| D2 capture once, by proximity (same paragraph, else nearest, tie -> after) | 32 | system Note 23; user step 9 |
| D3 new Note 23c: no self-justification; extract as written | 35 | system |
| D4 short phrases (stance/role, affected group) and work products | 36 | system Note 23b |
| D5 the organization's work for a person in a titled role; role for a principal; no-Title affiliation | 37 | system, SJ definition |
| D6 SJ parts joined with " \| " | 38 | user step 9 |
| D7 step 9 points to Notes 22-23c | -- | user step 9 |

## Other

- User step 12 CSV rules: "Write the word null (no quotes inside the field) for any field with no value." (user, 2026-12-02). The eval reads null as empty.
- The user prompt keeps its "downloadable CSV file" ending for chat use; `run_v61.py` swaps it for the code-block wording on every API call (checked on v62).

## Fixes after the sanity test (user, 2026-12-02)

Sanity test: Sonnet 5.5 on 78, 210, 113 (llm_results/v62_sanity/, $0.82); all finished, no truncation or row issues; 113 used 47k output tokens (needs the 64k stage).

- Note 12d: "Create a row for each source, even when one is the subject of the sentence and the other sits in a clause." (210 r1: the model dropped the White House row.)
- Name of Source, court documents: internal correspondence that becomes public through court records or a records release, or reaches the reporter through leaks, is Document even when the reporter writes "X wrote"; testimony is the person (113's Farmers emails; user's wording for the opening).
- Note 11a: "heard" taken out of the mental-state list; verbs of recounting (recalls, remembers, has heard from others) count as speech verbs (GT scan: 43 person rows use them as recounting).
- Note 13: a definite reference repeating the institution word of an organization the article has just named is that organization (113 r33); GT 113 r31/r32 "regulators" -> Unnamed Group of People.

## Held for later (not in v62)

Items 2 (gender words in SD), 3 (Document-organization schema), 4 and 5 (political words on organizations), 7 (past position without "former"), 10's first-person self-citation, 12 (awards), 40 (vague attributions bucket).

# User Prompt v62 (CSV output)

Read the attached news article carefully %s. Apply the instructions below only on the attached news article. Follow ALL the steps below to extract the full list of Sourced Statements in the article. For each Sourced Statement, extract the Name of Source, Type of Source, Title of Source, Source Descriptors, and Source Justification.

---

## Step 1 — Identify Sourced Statements

Annotate only the body of the article: its paragraphs and any article-style text panels. Ignore the headline, subtitle, summary boxes ("Summary," "Key points," etc.), photo captions, and any text from charts, maps or tables. This applies to every field: Title of Source, Source Descriptors and Source Justification also come only from the body, never from the headline, subtitle, summary boxes or captions. Go line by line through the body from beginning to end, identify each line or lines together that fit the definition of a Sourced Statement. Remember to read Notes 9, 10, 11, 12, and 12a in the system_prompt, which accompany the definition of Sourced Statement, along with Examples 3, 4, 5, 6, and 6a. If it's a sourced statement, extract the exact full sentences from the article. Do not paraphrase or summarize. Copy and paste the exact text from the article. Never remove or change words inside a sentence, including an attribution clause within a quoted sentence. Sometimes, in the same paragraph, there maybe multiple contiguous statements, one after another, attributed to the same source. In this case, they are one instance of a sourced statement. Do not separate out the lines as multiple, separate, sourced statement instances. If the reporter's own sentence (narration or context not attributed to that source) sits before, between or after the source's statements in that paragraph, leave it out and join the source's sentences with a single space. A context sentence left out this way may still qualify as Source Justification (step 9). This does not apply to unattributed sentences that continue drawing from the same source (system_prompt Notes 9 and 10); those stay in the Sourced Statement (system_prompt Note 12a). On the other hand, there may be sourced statements attributed to the same source in other (i.e. different) paragraphs. These are new instances of Sourced Statements, do not merge them into one. Also apply Notes 11, 11a and 12b–12g in the system prompt: non-responses, mental-state verbs, interleaved sources, separate pathways, two sources in one sentence, nested or relayed statements, the reporter's own analysis and lead sentences, and laws, agreements and petitions. *No need to print anything yet.*

## Step 2 — Classify Type of Source

For each sourced statement, identify the attributed Type of Source. Use the six available definitions to do this: Named Person, Named Organization, Document, Anonymous Source, Unnamed Person, or Unnamed Group of People. Each Type of Source is a canonical category — a source belongs to exactly one type, never more than one. Apply the following boundary rules carefully as you classify:

- If a named person is quoted (directly or indirectly) citing or referring to the contents of a document, the named person is the Type of Source, not the document (system_prompt Note 1).
- If a statement is attributed to a named spokesperson of an organization, the Type of Source is Named Person, not Named Organization. If the spokesperson is not named but the organization is, the Type of Source is Named Organization, not Unnamed Person (Named Organization definition).
- the Type of Source is Document only if the journalist directly accessed the document and used its contents themselves. If an expert or named person is quoted describing or citing a document's contents, the Type of Source is Named Person, not Document — even if they are relaying exactly what the document says (system_prompt Note 3).
- Anonymous Source and Unnamed Person are distinguished by disclosure, because in both cases the source is not named. If the reporter discloses — explicitly or through a blanket statement earlier in the story — that the source's identity has been withheld, or that anonymity was sought/granted – that is a disclosure, and the Type of Source is Anonymous Source. Check near the attribution first (e.g. "The source spoke on condition that they not be named.."). If there's no signal there, check earlier in the story for a blanket disclosure (e.g., "XYZ Post spoke to 13 officials who asked for anonymity to discuss sensitive matters freely.."). If you find no disclosure — anonymity sought, granted, or both — anywhere in the story for that source, classify it as Unnamed Person, not Anonymous Source (system_prompt Note 4). Unnamed Person is the more general, residual case; Anonymous Source is the special sub-case that requires this disclosure signal.
- An unnamed spokesperson or official of a named organization is never an Anonymous Source (system_prompt Note 5).
- Do not confuse Unnamed Group of People with Anonymous Source. Anonymity requests/grants are individual-based and do not apply to the Unnamed Group of People type of source. (system_prompt Note 6).
- A document sent to a journalist may contain references to groups of people saying something. If the reporter is citing the document and carrying those claims into the story, the Type of Source is Document, not Unnamed Group of People (system_prompt Note 7).
- When reporters attribute a statement to unnamed "officials," a "spokesperson," or "lawyers" of a named organization, the Type of Source is Named Organization — not Anonymous Source, Unnamed Person, or Unnamed Group of People (system_prompt Note 8).
- Also apply the system prompt's rules on outlets citing their own work, go-betweens for a named person, capitals and place words, research by affiliated researchers, and non-public documents (Source definition, Notes 8, 13 and 14, Document, Name of Source).

If no Type of Source definition fits, write Unresolved. Keep the row and fill the other five fields as usual. Do not drop the row, force a type that does not fit, or write any other type name. *No need to print anything yet.*

## Step 3 — Name of Source: Named Person / Named Organization

Next, for that sourced statement, if the Type of Source is Named Person or Named Organization, identify the Name of Source using the Name of Source definition. Usually names of individuals or organizations are stated in full as they first appear in the article. No need to print or write anything yet.

## Step 4 — Name of Source: Anonymous Source / Unnamed Person / Unnamed Group of People

If the Type of Source is Anonymous Source, Unnamed Person, or Unnamed Group of People, the Name of Source has a `null` value. No need to print or write anything yet.

## Step 5 — Name of Source: Document

If the Type of Source is Document, and the reporter has stated the document's own title or headline in the text, set the Name of Source to that; otherwise it has a `null` value. Remember: if the reporter names the organization the document comes from -- as its producer, publisher, or the body that keeps it as a public record (e.g., "a Halvorsen Institute study," "data from the county health department") -- the Type of Source is Named Organization and the Name of Source is that organization's name; do not supply an organization's name the reporter has not stated at that point (system_prompt Note 14). If no organization is named as the document's origin, or it is named only as the document's subject (e.g., "a lawsuit against the county"), the Type of Source is Document. For court and legal documents, use the same test: Document when the reporter credits the document ("the lawsuit claims," "court records show"), even if the filer is mentioned; the named person or organization when the reporter credits them as speaking through it ("the union argued in its lawsuit," "Byrne testified"); and the court or judge for its own ruling, opinion or order. This applies especially in investigative and whistleblower reporting, where the reporter's language may deliberately withhold how a document was obtained or whether any organization sanctioned it — in such cases, the document is the source. Remember also that document descriptors are not names: when the reporter uses a generic genre word instead of a title (e.g., "affidavit", "memo", "public records", "expense records") without naming an organization the document comes from, do not put that genre word in Name of Source — it belongs in Source Descriptors instead (see step 8). No need to print or write anything yet.

## Step 6 — Checkpoint

At this point you have a Sourced Statement, Type of Source, and Name of Source. *No need to write or print anything yet.*
## Step 7 — Title of Source

Next, if your Type of Source is Named Person, Anonymous Source, Unnamed Person, or Unnamed Group of People, apply the definition of Title of Source and extract the title if a credentialing word or phrase is present — one that denotes a formal position, licensed profession, or institutionally recognized expertise or authority (e.g., Director, Mayor, Vice President, Secretary, Board Member, Professor, Chief of Police, General Counsel, Spokesperson, Analyst). If the person holds elected office, include the constituency and the party designation the reporter attaches to the office (e.g., "Rep. D-Riverton," "Democratic state Sen."). If the only credential given is authorship of a study, report or book (e.g., "author," "co-author"), that is the Title of Source -- the role only, not the work; if the person also has a position title, leave the authorship out of the Title. A person referred to simply as "leader" also counts as credentialing — community leaders often carry moral or social authority even without a formal office.

Remember that Title of Source is typically a global value for a source (see Title of Source definition in the system_prompt). Write the Title as set out in the system prompt's "Writing the Title of Source": as written, in the reporter's order, keeping or leaving out the parts listed there. If the same source is attributed in earlier or later sourced statements and a title of source has been found, apply that same title for that source here too, even if this specific instance, the reporter does not restate it.

Remember that Named Persons in positions of power, formal authority, leadership, management, or expertise will usually be quoted with a title. When the voices of everyday people who are stakeholders to or impacted by an issue are included in the story, they may not be quoted for a formal position of authority, and will usually not have a Title of Source (system_prompt Note 20) — see step 8 for how to capture their non-credentialing characterization instead.

For Anonymous Source and Unnamed Person specifically, extract the title only if the reporter used a formal position/occupation word (e.g., "police officer", "judge", "a senior administration official") instead of a name; if the reporter used a non-credentialing word instead (e.g., "commenter", "a protestor who spoke on condition of anonymity"), do not put it in Title of Source — capture it as the Source Descriptors value instead, per step 8.

Handle Unnamed Group of People the same way: examine the word or phrase the reporter uses to refer to the group. If it denotes a formal position, licensed profession, or institutionally recognized expertise or authority — e.g., "scientists", "officials", "consultants", "investigators", "meteorologists", "immigration attorneys" — it is credentialing; extract it as the Title of Source. If it denotes what the group is doing in the story — enacting agency, individually or as a community, e.g. "players", "protestors", "attendees", "advocates", "activists", "participants", "onlookers", "commenters" — it is non-credentialing; this also applies to words describing what an institutional or convened body is formed to do (e.g., a "citizens' recount panel" convened to recount ballots), not just an informal identity or action word; leave Title of Source `null` for that source and capture the word (or term) as the Source Descriptors value instead, per step 8.

Do not extract family or social-relationship words (e.g., mother, father, wife, husband, sister, brother, friend, grandmother, grandfather, aunt, uncle, cousin, relative, neighbor) as a Title of Source for any type, even when adjacent to a name (e.g., "Jane Doe's mother and stepfather") — capture these as the Source Descriptors value instead, per step 8. Likewise, a bare trade occupation (e.g., "plumber," "carpenter," "janitor") is not a title — but a formal supervisory or leadership position within a trade (e.g., "plumbing supervisor," "plumbing Union Secretary") is a valid, credentialing Title of Source. Similarly, legal-adjacent support roles that assist a licensed practitioner without holding independent licensed authority themselves (e.g., paralegal, legal secretary, law clerk) are not valid titles — capture them as Source Descriptors instead (step 8).

Only extract a Title of Source word or phrase that is actually stated in connection with this specific source somewhere in the article. Do not borrow, infer, or generalize a title from the story's overall subject matter or a different source's separately-stated title, even when it seems highly plausible that the same title would apply. Resolving a plain reference (e.g., "another one," "she," "the other member") back to something the same or immediately adjacent sentence already named for this specific source is not inference — it is allowed, and the resolved title may be used. Only carry a title forward per the paragraph above if it was itself correctly, verbatim-sourced (or properly resolved per this paragraph) the first time (system_prompt Note 19).

Note, when the Type of Source is Document or Named Organization, there is no Title of Source. Set Title of Source to `null` value. *No need to write or print anything yet.*

## Step 8 — Source Descriptors

Next, extract the Source Descriptors value for this source, if any. This is a plain value, extracted the same way as Name of Source or Title of Source — a separate field in its own right. The descriptor word may also be found embedded inside the Source Justification text; capturing it here does not displace or remove it from Source Justification. For Named Person, Anonymous Source, Unnamed Person, and Unnamed Group of People, this is the non-credentialing word or phrase identified in step 7 — describing what the source is doing in the story, their relationship to someone else, or an informal social identity (e.g., protestor, activist, mother, resident, tenant, candidate, organizer, volunteer, member). If the text also gives an organizational affiliation for the source along with this descriptor, capture only the bare descriptor word here — the affiliation may be Source Justification if it meets that definition (step 9), not appended to the Source Descriptors value (see system_prompt Source Descriptors definition).

For Named Organization, capture only a category word or short phrase — what kind of entity it is (e.g., think tank, nonprofit, advocacy group, app, utility, state agency). If the text describes what the organization does or why it exists using a fuller clause — however that's phrased — it may belong in Source Justification (step 9) instead, do not compress it into Source Descriptors. If no bare category word is present in the text, leave Source Descriptors null.

For Document, it is a word or phrase describing the document's genre or type (e.g., memo, press release, chargesheet, indictment).

Form the descriptor as set out in the system prompt ("Forming a Source Descriptor"): the reporter's own words for this source, taken from one unbroken phrase -- the head word plus the words directly in front of it that sort it into a kind (and, for people, an attached place) -- leaving out words that describe or rate this one source and anything after the head word. Source Descriptors are a story-level value: apply the source's descriptors from anywhere in the article to every row for that source. Separate several with commas; if none applies, set Source Descriptors to 'null'. Keep the reporter's case and number, except: lowercase a capital that comes only from the start of a sentence, and use the singular for a source the reporter names as one of a labeled group. No need to write or print anything yet.*

## Step 9 — Source Justification

Next, find the Source Justification for the source in this sourced statement using the definition. Directly extract the text that matches this definition from the story. Do not synthesize or generate or summarize the Source Justification in your own words. Extract only the actual text.

Source Justification can work at two levels (system_prompt Note 23). A global (story-level) justification explains why the source is in the story as a whole. A local justification is typically some particular context the reporter places near a sourced statement, in the same paragraph or the one just before it. It explains why the source appears in that section of the story, how they came to say what they said, or the basis from which they speak to that claim. Depending on the writer's style, the global justification may appear early in the story and local ones near later statements, or the other way round.

Capture each justification once, on the row where it appears in the text:
- A global justification goes on the row for the sourced statement it is most proximate to. A global justification may sometimes stand apart from any of the source's sourced statements (e.g., a background paragraph between quotes). If so, put it on the row of that source's sourced statement in the same paragraph; if there is none, on the row nearest to it by paragraph, and if one before and one after are equally near, the one after. Once captured for a source, it is part of the dataset for that source. Do not copy it into any of the source's other rows, whether those rows come before or after it in the story.
- A local justification belongs to its own sourced statement. Likewise, do not copy it to any of the source's other rows.
- If more than one justification applies to the same sourced statement (for example a global and a local one), join them as one string separated by " | " (space, vertical bar, space). Keep any semicolon that is part of the article's own text.

If the text around this sourced statement has no justification, set Source Justification to 'null'. Do this even if the same source has a justification on another row. Not every sourced statement has a Source Justification. Some reporters signal a source's credibility only through the Title of Source and add no further context. In that case, do not extract the title by itself as Source Justification.

A mere text of attribution (e.g., "Jane Doe said by email", "posted on Instagram") is NOT source justification. Those are transparency disclosures about how the reporter accessed the source, not why the source matters (system_prompt Note 22). By contrast, in an attribution like "according to three people who were present at the meeting", the phrase "three people present at the meeting" is valid source justification, since it explains their connection to what's being reported.

Extract Source Justification in full, independent of what you captured as Source Descriptors in step 8. The two fields may legitimately share overlapping source text (e.g., the word extracted as a Source Descriptor may also appear inside the Source Justification text). This is intentional: Source Descriptors carries the narrower label; Source Justification is extracted in full by applying its own definition, without regard to what Source Descriptors found. Do not shorten, omit, or null Source Justification merely because part of it overlaps with the Source Descriptors value. Also apply system prompt Notes 22, 22a, 23, 23b and 23c: whose channel it is, non-public documents, capture once, short phrases and work products, the organization's work for a person in a role there, and no self-justification. No need to write or print anything yet.

## Step 10 — Build the Internal List

Organize and add your data to an internal list, but do not output anything yet. Each entry should have the following six fields: Sourced Statement, Type of Source, Name of Source, Title of Source, Source Descriptors, and Source Justification.

## Step 11 — Repeat for the Whole Article

Continue and repeat this exercise for the whole article, finding one sourced statement after another. For each sourced statement, identify the Type of Source, Name of Source (if applicable), Title of Source (as applicable), Source Descriptors (as applicable), and Source Justification (if present). Add to the internal list. Continue until no sourcing statements are left. Remember: do not create duplicate or redundant rows for the same source statements and source data. However, per Note 12 and Example 6 in the system_prompt, when a single sourced statement is jointly attributable to multiple sources at once, create one row per source using the identical Sourced Statement text, even if those sources have different Types of Source — this is not a duplicate, it is the correct treatment for a multi-source statement. Once a Sourced Statement has been fully processed for all of its attributed sources, do not reinstantiate or reprocess it again from scratch.

## Step 12 — Output the CSV

If you have reached this step, that means no sourced statements are left. Now create the full Sourcing Table as a CSV file.

You must obey these CSV rules exactly:

- The header row must be exactly:

```
Sourced Statement,Type of Source,Name of Source,Title of Source,Source Descriptors,Source Justification
```

- Every field in every row must be enclosed in double quotes.
- Any double quote character appearing inside any field value must be escaped by doubling it.
- Commas inside field values are allowed and must remain inside the quoted field.
- Apostrophes such as in don't or it's do NOT need escaping.
- Do not add blank lines.
- Preserve full original text exactly except for CSV escaping of internal double quotes.
- Write the word null (no quotes inside the field) for any field with no value.

Before writing the final file, perform this mandatory validation mentally for every row:

- Count that the row has exactly 6 fields.
- Check whether any field contains a literal " character internally.
- If yes, replace each internal " with "" before writing the row.
- Ensure no field boundary is accidentally closed by an unescaped quote.

Do not print or provide any JSON format output.

Do not print or provide any other analysis. Create an actual downloadable CSV file named output.csv containing the full Sourcing Table.

The final answer must be an actual .csv file, not CSV-formatted text pasted into chat.

**END OF INSTRUCTIONS.**

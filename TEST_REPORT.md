# Test Report

## Scope and method

This report exercises the bundled fictional college FAQ dataset. The “actual answer” column shows deterministic, record-derived reference outputs for an offline evaluation; it is not a claim that live Groq completions were run. The local automated tests use deterministic embeddings and a controlled mock completion so they do not require a Groq credential. Live model wording can vary; the source-grounding expectation does not.

| # | Question | Expected answer | Actual answer (offline evaluation) | Grounded? |
|---|---|---|---|---|
| 1 | When is the fall application deadline? | July 15. | The fall semester application deadline is July 15. [R001] | Yes |
| 2 | How much does full-time undergraduate tuition cost? | $12,400 per semester for 2026–2027. | Full-time undergraduate tuition is $12,400 per semester for the 2026–2027 academic year. [R006] | Yes |
| 3 | What is the library's address? | Harper Learning Commons, 18 College Way. | The library is in the Harper Learning Commons at 18 College Way. [R012] | Yes |
| 4 | When can students move into residence halls? | Fall move-in begins August 22; arrival times are emailed. | Fall residence hall move-in begins August 22; students receive an assigned arrival time by email. [R016] | Yes |
| 5 | How do I reach IT support? | helpdesk@northstar.example or 555-0104, weekdays 8 a.m.–6 p.m. | Contact IT support at helpdesk@northstar.example or call 555-0104 on weekdays from 8 a.m. to 6 p.m. [R013] | Yes |
| 6 | Is there an installment plan for tuition? | Four monthly installments through the billing portal; $35 fee per semester. | Students may pay in four monthly installments through the student billing portal; a $35 enrollment fee applies each semester. [R010] | Yes |
| 7 | What is the spring application deadline? | November 15. | The spring semester application deadline is November 15. [R002] | Yes |
| 8 | What documents do transfer applicants need? | Transcripts from each college and a course-by-course transfer credit form. | Transfer applicants should submit transcripts from every college attended and a course-by-course transfer credit form. [R005] | Yes |
| 9 | What is the college's football team's record? | Not available in the dataset. | I could not find this information in the provided dataset. | Yes — exact fallback |
| 10 | What will the weather be next Tuesday? | Not available in the dataset. | I could not find this information in the provided dataset. | Yes — exact fallback |

Questions 1–8 are represented by dataset records R001, R006, R012, R016, R013, R010, R002, and R005 respectively; the table uses the record IDs assigned by the included CSV. Questions 9–10 must not be answered from general model knowledge. Offline tests also cover duplicate/empty-row cleanup, JSON loading, paraphrase retrieval, context isolation, unsupported model responses, and missing API-key errors.

## Running the local checks

```powershell
python -m pytest -q
```

For a live integration check, set `GROQ_API_KEY`, run the app, and submit the ten questions above. Inspect the displayed source records and similarity scores as part of the review; a fluent answer alone is not evidence that retrieval was correct.

## Sample-data browser smoke test

The running Streamlit app was tested with the bundled college FAQ:

1. An out-of-dataset question, “What is the information you have,” returned the exact fallback.
2. An in-dataset question, “How much is full-time undergraduate tuition?”, retrieved the relevant dataset path and showed a clear missing-Groq-key configuration error because no API key was configured.
3. The unit suite passed all 9 tests after the sample-data changes.

This confirms dataset retrieval and the fallback UI. Generated-answer wording requires a configured Groq key and is not represented as successful without it.

## Live Groq browser test

After configuring the Groq key in the local `.env` file:

| Question | Live answer | Grounded source |
|---|---|---|
| How much is full-time undergraduate tuition? | Full-time undergraduate tuition is $12,400 per semester for the 2026–2027 academic year. [R006] | Yes — R006 |
| What is the college football team's record? | I could not find this information in the provided dataset. | Yes — exact fallback |

The key is stored in `.env`, which is covered by `.gitignore`. It was not added to source code or the test files.

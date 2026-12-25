# Literature retrieval experiment
Build the FAISS index locally with create_memory_for_llm.py using trusted, public PDFs only.
Never load downloaded pickle indexes. Run streamlit run medibot.py with GROQ_API_KEY
and an available GROQ_MODEL. Groq receives questions and passages. The references
identify retrieved pages. Verify citations manually since generation can misattribute them.

BM25 rewards rare exact terms including hyphenated identifiers. FAISS handles paraphrases.
Both return up to 4k chunks. Each distinct chunk gets 1/(60+rank) per list, avoiding
the need to compare raw distances with word scores. Index memory grows with corpus size.
Restart after changing the index.

Run python -m unittest and then python retrieval_metrics.py labels.json with a list like
[{"question":"What is the paper's research question?","source":"paper.pdf","page":2}].
Label unique filenames and one-based pages before comparing methods. Use both exact terms
and paraphrases. Compare hit@3, MRR@3 and warm p95 latency on the same questions.
Inspect misses and contradictory passages. These metrics do not measure answer accuracy.

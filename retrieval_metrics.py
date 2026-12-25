"""Evaluate retrieval only. One relevant PDF page per question, 1-based."""
import json
from pathlib import Path
import sys
from time import perf_counter
from math import ceil


def page_id(doc):
    metadata = doc.metadata
    name = str(metadata.get('source') or 'Unknown').replace(chr(92), '/').split('/')[-1]
    page = metadata.get('page')
    return name, page + 1 if isinstance(page, int) else '?'


def evaluate(search, cases, k=3):
    if k < 1 or not cases:
        raise ValueError('Need labelled queries and positive k')
    ranks, timings = [], []
    for case in cases:
        expected = (case['source'], int(case['page']))
        if expected[1] < 1 or not case['question'].strip():
            raise ValueError('Use one-based pages and nonempty questions')
        start = perf_counter()
        found = search(case['question'], k=k)
        timings.append(1000*(perf_counter()-start))
        ranks.append(next((i for i,d in enumerate(found[:k],1)
                           if page_id(d) == expected), 0))
    return {'queries': len(ranks), 'k': k,
            'hit_rate': sum(bool(r) for r in ranks)/len(ranks),
            'mrr': sum(1/r if r else 0 for r in ranks)/len(ranks),
            'p95_ms': sorted(timings)[ceil(.95*len(ranks))-1],
            'ranks_zero_means_miss': ranks}


if __name__ == '__main__':
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    cases = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    # Only use an index built locally from your own trusted documents.
    db = FAISS.load_local('vectorstore/db_faiss', embeddings,
                          allow_dangerous_deserialization=True)
    from hybrid import Hybrid
    engine = Hybrid(db)
    db.similarity_search("warmup", k=1)
    print(json.dumps({name: evaluate(fn, cases) for name, fn in
                      [('dense', db.similarity_search), ('bm25', engine.lexical),
                       ('hybrid', engine.search)]}, indent=2))

"""In-memory BM25 with reciprocal rank fusion for a small PDF corpus."""
from collections import Counter, defaultdict
from math import log1p
import re


def tokens(text):
    return re.findall(r'\w+(?:-\w+)*', text.casefold())


def key(doc):
    return (doc.metadata.get('source'), doc.metadata.get('page'), doc.page_content)


class Hybrid:
    def __init__(self, db):
        self.db = db
        self.docs = [db.docstore.search(uid) for uid in db.index_to_docstore_id.values()]
        self.postings = defaultdict(list)
        self.lengths = []
        for i, doc in enumerate(self.docs):
            words = tokens(doc.page_content)
            self.lengths.append(len(words))
            for word, count in Counter(words).items():
                self.postings[word].append((i, count))
        self.avg = sum(self.lengths) / max(len(self.docs), 1) or 1

    def lexical(self, query, k=3):
        scores = Counter()
        for word in sorted(set(tokens(query))):
            hits = self.postings.get(word, [])
            weight = log1p((len(self.docs)-len(hits)+.5)/(len(hits)+.5))
            for i, freq in hits:
                norm = .25 + .75*self.lengths[i]/self.avg
                scores[i] += weight*freq*2.2/(freq+1.2*norm)
        return [self.docs[i] for i, _ in scores.most_common(k)]

    def search(self, query, k=3):
        if k < 1 or not self.docs or not tokens(query):
            return []
        depth = min(len(self.docs), 4*k)
        scores, docs = Counter(), {}
        for ranking in (self.db.similarity_search(query, k=depth), self.lexical(query, depth)):
            seen = set()
            for rank, doc in enumerate(ranking, 1):
                uid = key(doc)
                if uid not in seen:
                    scores[uid] += 1/(60+rank)
                    docs[uid] = doc
                    seen.add(uid)
        return [docs[uid] for uid, _ in scores.most_common(k)]

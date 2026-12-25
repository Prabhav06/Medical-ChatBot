import unittest
from types import SimpleNamespace
from retrieval_metrics import evaluate, page_id


class RetrievalTests(unittest.TestCase):
    def test_ranks(self):
        docs = [SimpleNamespace(metadata={'source':'data/test.pdf','page':i}) for i in range(3)]
        cases = [dict(question='test', source='test.pdf', page=p) for p in (2,3)]
        result = evaluate(lambda q,k: docs[:k], cases, k=2)
        self.assertEqual(result['hit_rate'],.5)
        self.assertEqual(result['mrr'],.25)
        self.assertEqual(page_id(docs[0]),('test.pdf',1))

    def test_empty(self):
        with self.assertRaises(ValueError):
            evaluate(None, [])

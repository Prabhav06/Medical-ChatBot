import unittest
from types import SimpleNamespace as Obj
from hybrid import Hybrid


class TestHybrid(unittest.TestCase):
    def setUp(self):
        self.docs = [Obj(page_content=t, metadata={'page': i}) for i, t in
                     enumerate(['abstract', 'index A-12', 'preface'])]
        self.engine = Hybrid(Obj(index_to_docstore_id=dict(enumerate(range(3))),
                                 docstore=Obj(search=self.docs.__getitem__),
                                 similarity_search=lambda q,k: [self.docs[0]]*2+self.docs[1:]))

    def test_fusion(self):
        self.assertEqual(self.engine.search('a-12'), [self.docs[i] for i in (1,0,2)])

    def test_unmatched(self):
        self.assertEqual(self.engine.lexical('missing'), [])
        self.assertEqual(self.engine.search('missing', 1), self.docs[:1])

    def test_blank(self):
        self.assertEqual(self.engine.search('  '), [])

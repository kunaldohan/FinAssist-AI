import unittest
from retrieval import chunk_pages, SearchIndex, read_pdf

class RetrievalTests(unittest.TestCase):
    def test_chunk_overlap(self):
        self.assertEqual(chunk_pages(['a b c d e'], 3, 1), [(1, 'a b c'), (1, 'c d e')])
    def test_search(self):
        index = SearchIndex([(1, 'minimum investment amount'), (2, 'withdrawal processing')])
        self.assertEqual(index.search('investment')[0][0], 1)
        self.assertEqual(index.search('zebra'), [])
    def test_sample(self):
        hits = SearchIndex(read_pdf('sample_policy.pdf')).search('minimum investment')
        self.assertIn('5000', hits[0][1])

if __name__ == '__main__':
    unittest.main()

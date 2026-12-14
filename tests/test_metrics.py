import math
import unittest

from vkmarco.metrics import ndcg_at_10


class NdcgTests(unittest.TestCase):
    def test_ideal_ranking(self):
        self.assertAlmostEqual(ndcg_at_10([1, 1, 1, 1], [1, 3, 0, 2], [1, 3, 0, 2],
                                         ["D1", "D2", "D3", "D4"]), 1.0)

    def test_equal_scores_break_on_ascending_object_id(self):
        actual = ndcg_at_10([1, 1], [3, 0], [1, 1], [9, 1])
        self.assertAlmostEqual(actual, 1.0 / math.log2(3))

    def test_equal_scores_break_on_ascending_document_id(self):
        actual = ndcg_at_10([1, 1], [3, 0], [1, 1], ["D000000009", "D000000001"])
        self.assertAlmostEqual(actual, 1.0 / math.log2(3))

    def test_macro_average_across_queries_and_zero_idcg(self):
        self.assertAlmostEqual(ndcg_at_10([3, 1, 1, 1], [0, 0, 2, 1], [9, 1, 5, 3], [4, 1, 2, 3]), 0.5)

    def test_cutoff(self):
        self.assertAlmostEqual(ndcg_at_10([1] * 11, [0] * 10 + [3], [0] * 11, range(1, 12)), 0.0)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            ndcg_at_10([1], [1], [float("nan")], [1])


if __name__ == "__main__":
    unittest.main()

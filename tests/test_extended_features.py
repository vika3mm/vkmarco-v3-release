import unittest
from bisect import bisect_left
from collections import Counter

import numpy as np

from vkmarco.domain_prior import encode
from vkmarco.extended_features import (_fuzzy, _ngrams_match, min_window, postings, query_context,
                                      stemmer, url_features, url_parts)
from vkmarco.passages import passage_scores, select_passages, windows


class ExtendedFeatureTests(unittest.TestCase):
    def test_phrase_and_ngram_order(self):
        body = ["a", "b", "c", "a", "b"]
        pos = postings(body, set(body))
        self.assertEqual(_ngrams_match([("a", "b"), ("b", "c"), ("c", "b")], body, pos), 2 / 3)
        self.assertEqual(_ngrams_match([("a", "b", "c"), ("c", "b", "a")], body, pos), 1 / 2)
        self.assertEqual(min_window({"a": [0, 4], "b": [3], "c": [5]}), 3)

    def test_passage_candidates_match_brute_force_and_include_tail(self):
        weight = {"a": 2.0, "b": 1.0, "c": 3.0}
        positions = {"a": [20, 98, 194], "b": [62, 95, 160, 181], "c": [192, 196]}
        expected = {}
        for start, end in windows(197):
            score = 0.0
            for term, offsets in positions.items():
                count = bisect_left(offsets, end) - bisect_left(offsets, start)
                score += weight[term] * 2.2 * count / (count + 1.2)
            if score:
                expected[(start, end)] = score
        actual = {(start, end): score for start, end, score in passage_scores(197, positions, weight)}
        self.assertEqual(actual.keys(), expected.keys())
        for bounds, score in expected.items():
            self.assertAlmostEqual(actual[bounds], score)
        excerpt, _ = select_passages("фон " * 200 + "Нужный Ответ", ["нужный", "ответ"], {})
        self.assertIn("Нужный Ответ", excerpt)

    def test_word_forms_typo_and_url_zones(self):
        stem = stemmer()
        self.assertEqual(stem("машинами"), stem("машина"))
        self.assertEqual(stem("ёлка"), stem("елка"))
        q = query_context(["москва"], stem)
        self.assertEqual(_fuzzy(q, {"мокcва", "мосвка"})[0], 1)
        parsed = url_parts("moskva.ru/%D0%9C%D0%BE%D1%81%D0%BA%D0%B2%D0%B0?x=3")
        featured = url_features(q, parsed)
        self.assertEqual((featured[1], featured[2], featured[6], featured[10]), (0, 1, 1, 1))

    def test_domain_labels_exclude_every_row_of_the_current_query(self):
        qid = np.array([10, 10, 20, 20, 30, 30])
        site = np.array([1, 2, 1, 2, 2, 2])
        y = np.array([0, 1, 1, 2, 2, 3])
        fit = qid < 30
        clean = encode(qid, site, y, fit)
        changed_own = y.copy()
        changed_own[qid == 10] = 3
        np.testing.assert_equal(clean[qid == 10], encode(qid, site, changed_own, fit)[qid == 10])
        changed_eval = y.copy()
        changed_eval[qid == 30] = 0
        np.testing.assert_equal(clean, encode(qid, site, changed_eval, fit))


if __name__ == "__main__":
    unittest.main()

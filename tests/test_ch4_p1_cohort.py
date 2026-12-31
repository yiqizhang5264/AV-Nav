"""Offline P1 identity, pairing and isolation guards."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ch4_p1_cohort as cohort


class RetryCohort(unittest.TestCase):
    def test_frozen_strata(self):
        doc = cohort.frozen()
        rows = doc['rows']
        self.assertEqual(Counter((r['history'], r['order']) for r in rows),
                         {('10', 'AB'): 16, ('10', 'BA'): 15,
                          ('01', 'AB'): 16, ('01', 'BA'): 16})
        self.assertEqual([r['history'] for r in rows], ['10', '01'] * 31 + ['01'])
        self.assertTrue(all(r['old_exhaustions'] >= 1 for r in rows))
        self.assertEqual(cohort.interleave(rows[::-1]), rows)
        self.assertTrue(all('/' not in str(r) and '\\' not in str(r) for r in rows))

    def test_overlap_or_removed_cases_fail(self):
        for key in ('uid', 'global_index'):
            rows = cohort.frozen()['rows']
            rows[0][key] = rows[1][key]
            with self.assertRaisesRegex(ValueError, 'cohort overlap'):
                cohort.interleave(rows)
        with self.assertRaisesRegex(ValueError, 'stratum sizes'):
            cohort.interleave(cohort.frozen()['rows'][:-1])

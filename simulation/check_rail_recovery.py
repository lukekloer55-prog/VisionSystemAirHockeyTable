"""Regression tests for recovery when a game drill succeeds but fails mechanically."""
import unittest

import progression as rules


def score(wins=28, stage=4, episodes=32, guard=.042, **failures):
    count = sum(failures.values())
    assert wins + count <= episodes
    return dict(stage=stage, episodes=episodes, success_rate=wins/episodes,
                failure_rate=count/episodes, failure_counts=failures,
                guard_fraction=guard, overshoot_p90=0., successful_time_fraction=.3)


class RailRecovery(unittest.TestCase):
    def test_four_major_exits_in_32_slow_defense_trials(self):
        result = score(table_exit=4)
        self.assertTrue(rules.needs_mechanical_recovery(4, result))
        self.assertEqual(len(rules.gates(4, result)), 2)
        self.assertFalse(rules.gate_report(4, 0, result, 'evaluation', 0, '')['passed'])
        self.assertTrue(rules.needs_mechanical_recovery(4, score(minor_table_exit=4)))
        self.assertFalse(rules.needs_mechanical_recovery(4, score(minor_table_exit=3)))
        self.assertTrue(rules.needs_mechanical_recovery(4, score(linkage_separation=1)))
        self.assertTrue(rules.needs_mechanical_recovery(4, score(invalid_physics=1)))
        self.assertTrue(rules.needs_mechanical_recovery(4, score(unclassified=1)))

    def test_specific_to_successful_game_drills_except_legacy_conditions(self):
        for stage, (_, _, mode, _, rate) in enumerate(rules.STAGES):
            with self.subTest(stage=stage):
                high = score(29, stage, table_exit=1)
                self.assertEqual(rules.needs_mechanical_recovery(stage, high), mode=='game')
                self.assertFalse(rules.needs_mechanical_recovery(
                    stage, score(int(rate*32)-1, stage, table_exit=1)))
                self.assertTrue(rules.needs_mechanical_recovery(stage, score(0, stage, table_exit=7)))
                self.assertTrue(rules.needs_mechanical_recovery(stage, score(0, stage, guard=.51)))
                self.assertFalse(rules.needs_mechanical_recovery(
                    stage, score(0, stage, episodes=100, guard=.5, table_exit=20)))

    def test_severity_progress_counts_even_though_both_still_fail(self):
        before = score(29, table_exit=2, linkage_separation=1)
        after = score(28, table_exit=1, minor_table_exit=2)
        self.assertLess(rules.quality(after), rules.quality(before))
        self.assertTrue(rules.better_candidate(4, after, before))
        self.assertFalse(rules.regressed(before, after))
        state = {'regression_streak': 1}
        self.assertEqual(rules.rollback_decision(state, before, after), 'continue')
        self.assertEqual(state['regression_streak'], 0)
        self.assertTrue(rules.gates(4, after))
        self.assertFalse(rules.better_candidate(4, before, after))
        self.assertTrue(rules.regressed(after, before))
        self.assertEqual(rules.rollback_decision({}, after, before), 'rollback')

    def test_prefer_fewer_major_exits_within_total_failure_budget(self):
        before = score(30, table_exit=2)
        after = score(29, table_exit=1, minor_table_exit=2)
        self.assertTrue(rules.better_candidate(4, after, before))
        self.assertFalse(rules.regressed(before, after))
        for rejected in (score(28, table_exit=1, minor_table_exit=3),
                         score(26, table_exit=1), score(31, invalid_physics=1),
                         score(31, unclassified=1), score(31, table_exit=1) | {'failure_counts': {}}):
            with self.subTest(rejected=rejected):
                self.assertFalse(rules.better_candidate(4, rejected, before))
                self.assertTrue(rules.regressed(before, rejected))
                self.assertTrue(rules.gates(4, rejected))

    def test_passing_candidate_wins_and_limits_are_unchanged(self):
        blocked = score(31, table_exit=1)
        passing = score(26, minor_table_exit=3)
        self.assertTrue(rules.better_candidate(4, passing, blocked))
        self.assertFalse(rules.regressed(blocked, passing))
        self.assertFalse(rules.better_candidate(4, blocked, passing))
        self.assertTrue(rules.regressed(passing, blocked))
        self.assertFalse(rules.gates(4, passing))
        self.assertTrue(rules.gates(4, passing, strict=True))
        audit = score(54, episodes=64, minor_table_exit=5, linkage_separation=1)
        self.assertFalse(rules.gates(4, audit))
        self.assertFalse(rules.needs_mechanical_recovery(4, audit))
        self.assertTrue(rules.needs_mechanical_recovery(
            4, score(54, episodes=64, minor_table_exit=4, linkage_separation=2)))

    def test_reduction_cannot_trade_away_task_or_guard_gate(self):
        baseline = score(28, table_exit=4)
        for rejected in (score(25), score(31, guard=.26)):
            self.assertGreater(rules.quality(rejected), rules.quality(baseline))
            self.assertFalse(rules.better_candidate(4, rejected, baseline))
            self.assertEqual(rules.rollback_decision({}, baseline, rejected), 'rollback')

    def test_movement_and_unqualified_comparisons_keep_ordinary_scoring(self):
        for stage, wins, guard in ((0, 29, .01), (4, 23, .02), (4, 29, .27)):
            with self.subTest(stage=stage, wins=wins, guard=guard):
                a = score(wins, stage, guard=guard, table_exit=2)
                b = score(wins, stage, guard=guard, table_exit=1, minor_table_exit=1)
                self.assertFalse(rules.better_candidate(stage, b, a))
                self.assertFalse(rules.regressed(b, a))


if __name__ == '__main__':
    unittest.main(verbosity=2)

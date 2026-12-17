"""Тесты модели эскалации: стоимость, политики и симуляция."""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import escalation  # noqa: E402
import eval_escalation as sim  # noqa: E402
from escalation import BAD_PAIR_TONE, Operator, Task, cost, pick, skill_gap  # noqa: E402


def operator(identifier="op", skills=("arrest",), capacity=1.0):
    return Operator(id=identifier, skills=frozenset(skills), capacity=capacity)


def task(topic="arrest", tone=0.1, arrived=0.0):
    return Task(id="t", topic=topic, tone=tone, arrived=arrived)


class Cost(unittest.TestCase):
    def test_skill_gap_zero_half_one(self):
        self.assertEqual(skill_gap(task("arrest"), operator(skills=("arrest",))), 0.0)
        self.assertEqual(skill_gap(task("refund"), operator(skills=("arrest",))), 0.5)
        self.assertEqual(skill_gap(task("arrest"), operator(skills=())), 1.0)

    def test_bad_pair_is_forbidden(self):
        exhausted = operator(capacity=0.1)

        self.assertEqual(cost(task(tone=0.9), exhausted, now=0.0), float("inf"))

    def test_calm_client_to_exhausted_operator_is_allowed(self):
        exhausted = operator(capacity=0.1)

        self.assertLess(cost(task(tone=0.1), exhausted, now=0.0), float("inf"))

    def test_wait_is_normalised(self):
        """Ожидание в секундах не должно перебивать несоответствие навыка."""
        slow = cost(task(arrived=0.0), operator(skills=("arrest",)), now=10_000.0)
        mismatched = cost(task(topic="card"), operator(skills=("arrest",)), now=0.0)

        self.assertLessEqual(slow, 1.0 + 1e-9)
        self.assertGreater(mismatched, 0.0)


class Policies(unittest.TestCase):
    def test_fifo_takes_earliest_free(self):
        first = operator("a")
        second = operator("b")
        second.busy_until = 0.0

        self.assertEqual(pick("fifo", task(topic="card"), [first, second], 0.0).id, "a")

    def test_skill_prefers_matching(self):
        wrong = operator("a", skills=("card",))
        right = operator("b", skills=("arrest",))

        self.assertEqual(pick("skill", task("arrest"), [wrong, right], 0.0).id, "b")

    def test_skill_falls_back_when_nobody_matches(self):
        wrong = operator("a", skills=("card",))

        self.assertEqual(pick("skill", task("arrest"), [wrong], 0.0).id, "a")

    def test_cost_refuses_when_all_forbidden(self):
        exhausted = operator("a", capacity=0.1)

        self.assertIsNone(pick("cost", task(tone=0.95), [exhausted], 0.0))

    def test_no_free_operator_means_none(self):
        self.assertIsNone(pick("fifo", task(), [], 0.0))


class SafePolicy(unittest.TestCase):
    """Белый список вместо запрета только плохой пары (WILD-DECISION-SAFE)."""

    def test_operator_without_skill_is_not_allowed(self):
        self.assertFalse(escalation.allowed(task("card"), operator(skills=("arrest",))))

    def test_matching_skill_is_allowed(self):
        self.assertTrue(escalation.allowed(task("arrest"), operator(skills=("arrest",))))

    def test_bad_pair_is_not_allowed(self):
        self.assertFalse(
            escalation.allowed(task("arrest", tone=0.9), operator(skills=("arrest",), capacity=0.1))
        )

    def test_safe_policy_never_picks_a_stranger(self):
        wrong = operator("a", skills=("card",))

        self.assertIsNone(pick("safe", task("arrest"), [wrong], 0.0))

    def test_safe_policy_picks_matching_operator(self):
        wrong = operator("a", skills=("card",))
        right = operator("b", skills=("arrest",))

        self.assertEqual(pick("safe", task("arrest"), [wrong, right], 0.0).id, "b")

    def test_safe_policy_has_no_misroutes_and_no_bad_pairs(self):
        rng = random.Random(7)
        tasks = sim.make_tasks(300, 900.0, rng)
        operators = sim.make_operators(12, random.Random(7))

        report = sim.simulate("safe", operators, tasks)

        self.assertEqual(report.misroutes, 0)
        self.assertEqual(report.bad_pairs, 0)


class Simulation(unittest.TestCase):
    def run_policy(self, name, count=120):
        rng = random.Random(7)
        tasks = sim.make_tasks(count, 900.0, rng)
        operators = sim.make_operators(12, random.Random(7))

        return sim.simulate(name, operators, tasks)

    def test_is_deterministic(self):
        first = self.run_policy("cost")
        second = self.run_policy("cost")

        self.assertEqual(first.assigned, second.assigned)
        self.assertEqual(first.bad_pairs, second.bad_pairs)

    def test_every_task_is_accounted_for(self):
        report = self.run_policy("fifo", count=120)

        self.assertEqual(report.assigned + report.unassigned, 120)

    def test_ban_reduces_bad_pairs(self):
        """Запрет должен что-то запрещать: иначе метрика вакуумна."""
        fifo = self.run_policy("fifo", count=300)
        cost_report = self.run_policy("cost", count=300)

        self.assertGreater(fifo.bad_pairs, 0, "в потоке нет плохих пар — метрика пустая")
        self.assertEqual(cost_report.bad_pairs, 0)

    def test_skill_routing_cuts_misroutes_on_slack(self):
        fifo = self.run_policy("fifo", count=120)
        skill = self.run_policy("skill", count=120)

        self.assertLess(skill.misroute_rate, fifo.misroute_rate / 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

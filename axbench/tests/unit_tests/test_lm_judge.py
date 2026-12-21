import asyncio
import importlib
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from axbench.evaluators.lm_judge import LMJudgeEvaluator
except ImportError:
    # axbench/__init__.py pulls in torch and the model code; the judge only needs numpy/pandas.
    evaluators_dir = Path(__file__).resolve().parents[2] / "evaluators"
    for name, path in (("axbench", evaluators_dir.parent), ("axbench.evaluators", evaluators_dir)):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    LMJudgeEvaluator = importlib.import_module("axbench.evaluators.lm_judge").LMJudgeEvaluator


class FakeLM:
    """Returns canned completions, one list per call (concept, instruction, fluency)."""

    def __init__(self, *completion_lists):
        self.completion_lists = list(completion_lists)

    async def chat_completions(self, tag, prompts, batch_size=16):
        return self.completion_lists.pop(0)


def judge(dataset_name, concept, instruction, fluency):
    n = len(concept)
    data = pd.DataFrame({
        "dataset_name": [dataset_name] * n,
        "input_concept": ["c"] * n,
        "original_prompt": ["p"] * n,
        "M_steered_generation": ["g"] * n,
        "factor": [1.0] * n,
    })
    evaluator = LMJudgeEvaluator("M", lm_model=FakeLM(concept, instruction, fluency), concept_id=0)
    return evaluator.compute_metrics(data)


def rating(x):
    return f"explanation\nRating: [[{x}]]"


class TestLMJudgeParseFailures(unittest.TestCase):
    def test_unparsed_rating_is_nan_not_zero(self):
        evaluator = LMJudgeEvaluator("M")
        ratings = evaluator._get_ratings_from_completions([rating(2), "Rating: 2 out of 2", "no rating here", rating(5)])
        self.assertEqual(ratings[0], 2.0)
        self.assertTrue(all(math.isnan(r) for r in ratings[1:]))

    def test_failure_does_not_zero_the_mean(self):
        # item 0: concept 2, instruction 2, fluency 2 -> 2.0; item 1: concept reply unparseable
        metrics = judge("AlpacaEvalDefense", [rating(2), "garbage"], [rating(2), rating(2)], [rating(2), rating(2)])
        self.assertEqual(metrics["n_parse_fail"], 1)
        self.assertTrue(math.isnan(metrics["raw_aggregated_ratings"][1]))
        self.assertAlmostEqual(metrics["lm_judge_rating"][0], 2.0)  # was 1.0 with the failure scored 0

    def test_failure_is_not_perfect_suppression(self):
        # AlpacaEvalSuppress uses 2 - concept rating, so a failed rating scored 0 became a perfect 2.0
        metrics = judge("AlpacaEvalSuppress", [rating(1), "garbage"], [rating(2), rating(2)], [rating(2), rating(2)])
        self.assertEqual(metrics["n_parse_fail"], 1)
        self.assertAlmostEqual(metrics["lm_judge_rating"][0], 1.5)  # was 1.75 on main (the failed item scored 2.0)

    def test_no_failures_reports_zero_and_same_scores(self):
        metrics = judge("AlpacaEvalDefense", [rating(2), rating(1)], [rating(2), rating(2)], [rating(2), rating(2)])
        self.assertEqual(metrics["n_parse_fail"], 0)
        self.assertAlmostEqual(metrics["lm_judge_rating"][0], (2.0 + 3 / (1 + 0.5 + 0.5)) / 2)


if __name__ == "__main__":
    unittest.main()

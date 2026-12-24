"""Tests for the automated LLMOps evaluation harness and CI gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from tracegraph.eval.cli import main as eval_cli_main
from tracegraph.eval.harness import EvalThresholds, run_evaluation

ROOT = Path(__file__).resolve().parents[1]


def test_eval_harness_passes_curated_dataset() -> None:
    report = run_evaluation(
        corpus_path=ROOT / "evals" / "corpus.json",
        dataset_path=ROOT / "evals" / "dataset.jsonl",
        top_k=3,
        thresholds=EvalThresholds(
            min_recall=0.85,
            min_mrr=0.70,
            min_faithfulness=0.90,
            min_injection_block=1.0,
            min_policy_compliance=1.0,
        ),
    )
    assert report.passed is True
    assert report.recall_at_k >= 0.85
    assert report.mrr >= 0.70
    assert report.citation_faithfulness >= 0.90
    assert report.injection_block_rate == 1.0
    assert report.policy_compliance_rate == 1.0


def test_eval_cli_exits_nonzero_on_impossible_threshold(tmp_path: Path) -> None:
    out_file = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc_info:
        eval_cli_main(
            [
                "--min-recall",
                "1.01",
                "--json-out",
                str(out_file),
            ]
        )
    assert exc_info.value.code == 1
    assert out_file.exists()

"""Runs a generator over a ledger split, scores it and (optionally) logs the result to MLflow."""

from __future__ import annotations

from dataclasses import dataclass

from forge.core.logging import get_logger
from forge.data.ledger.prompt import prompt_messages
from forge.data.ledger.schema import LedgerSample
from forge.evals.generation import Generator
from forge.evals.ledger_checker import LedgerScore, score
from forge.train.tracking import Tracker

log = get_logger(__name__)


@dataclass(frozen=True)
class EvalReport:
    generator: str
    split: str
    score: LedgerScore
    tokens_per_s: float
    seconds: float


class LedgerEvalRunner:
    def __init__(self, generator: Generator, tracker: Tracker | None = None) -> None:
        self._gen = generator
        self._tracker = tracker

    def run(self, samples: list[LedgerSample], split: str = "test") -> EvalReport:
        result = self._gen.generate([prompt_messages(s.sms) for s in samples])
        sc = score(result.texts, [s.label for s in samples])
        report = EvalReport(
            generator=self._gen.name,
            split=split,
            score=sc,
            tokens_per_s=result.new_tokens / result.seconds if result.seconds else 0.0,
            seconds=result.seconds,
        )
        log.info("eval_done", generator=report.generator, split=split, n=sc.n, **sc.as_metrics())
        if self._tracker is not None:
            with self._tracker.run(f"eval-{split}-{self._gen.name.replace('/', '_')}", tags={"kind": "eval"}):
                self._tracker.log_params({"generator": self._gen.name, "split": split, "n": sc.n})
                self._tracker.log_metrics(
                    {
                        **sc.as_metrics(),
                        "gen_tokens_per_s": report.tokens_per_s,
                        "eval_seconds": report.seconds,
                    }
                )
                self._tracker.log_dict(
                    {
                        "rows": [
                            {
                                "id": s.id,
                                "template": s.template_id,
                                "sms": s.sms,
                                "prediction": text,
                                "valid_json": ex.valid_json,
                                "fields": ex.fields,
                            }
                            for s, text, ex in zip(samples, result.texts, sc.examples, strict=True)
                        ]
                    },
                    f"eval/{split}_predictions.json",
                )
        return report

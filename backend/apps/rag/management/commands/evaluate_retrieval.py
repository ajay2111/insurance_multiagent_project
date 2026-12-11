"""Run a reproducible retrieval evaluation against an indexed tenant."""

import json
from pathlib import Path

from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError

from apps.rag.retrieval import (
    RetrievalConfig,
    RetrievalEngine,
    evaluate_retrieval,
    load_dataset,
)
from apps.tenants.models import Tenant


class Command(BaseCommand):
    help = (
        "Evaluate dense/sparse/hybrid retrieval on a JSON dataset and print "
        "Precision@K, Recall@K, MRR, NDCG@K and latency."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--tenant",
            required=True,
            help="Tenant UUID whose indexed chunks are evaluated.",
        )
        parser.add_argument(
            "--dataset",
            required=True,
            help="Path to a JSON evaluation dataset.",
        )
        parser.add_argument(
            "--k",
            default="5,10",
            help="Comma-separated K values (default: 5,10).",
        )
        parser.add_argument(
            "--strategy",
            default=None,
            choices=["dense", "sparse", "hybrid"],
            help="Override the configured retrieval strategy.",
        )
        parser.add_argument(
            "--min-score",
            type=float,
            default=None,
            help="Override the relevance threshold for every case.",
        )
        parser.add_argument(
            "--output",
            default=None,
            help="Optional path to write the full JSON report.",
        )

    def handle(self, *args, **options):
        try:
            tenant = Tenant.objects.filter(pk=options["tenant"]).first()
        except (ValueError, ValidationError) as exc:
            raise CommandError("Invalid tenant identifier.") from exc
        if tenant is None:
            raise CommandError("Tenant not found.")

        try:
            cases = load_dataset(options["dataset"])
        except (OSError, ValueError) as exc:
            raise CommandError(f"Invalid evaluation dataset: {exc}") from exc

        try:
            k_values = tuple(
                int(part)
                for part in str(options["k"]).split(",")
                if part.strip()
            )
        except ValueError as exc:
            raise CommandError("--k must be comma-separated integers.") from exc
        if not k_values or any(value < 1 for value in k_values):
            raise CommandError("--k must contain positive integers.")

        overrides = {}
        if options["strategy"]:
            overrides["strategy"] = options["strategy"]
        if options["min_score"] is not None:
            overrides["min_score"] = options["min_score"]
        config = RetrievalConfig.from_settings(**overrides)

        outcome = evaluate_retrieval(
            RetrievalEngine(config=config),
            tenant,
            cases,
            k_values=k_values,
        )
        report = outcome.as_dict()
        text = json.dumps(report, indent=2, sort_keys=True)

        if options["output"]:
            Path(options["output"]).write_text(text, encoding="utf-8")
            self.stdout.write(
                self.style.SUCCESS(
                    f"Report written to {options['output']} "
                    f"({report['summary']['cases']} cases)."
                )
            )
            return

        self.stdout.write(text)

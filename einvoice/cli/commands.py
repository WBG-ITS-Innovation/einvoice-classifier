from __future__ import annotations

from einvoice.cli.audit import command_name, run_audited
from einvoice.cli.batch import classify_batch
from einvoice.cli.export import export_predictions_command
from einvoice.cli.models import (
    tier2_build_command,
    tier2_evaluate_command,
    tier3_build_command,
    tier3_evaluate_command,
    tier3_run_command,
)
from einvoice.cli.ops import (
    cache_invalidate_command,
    metrics_backfill_escalated_command,
    metrics_fold_command,
    purge_command,
    report_command,
)
from einvoice.cli.parser import build_parser
from einvoice.cli.pipeline import classify, ingest, janitor, migrate, output_command, worker_command
from einvoice.cli.reference import (
    config_show,
    policy_load_command,
    policy_promote_command,
    policy_reapply_command,
    setup_command,
    taxonomy_load_command,
    taxonomy_promote_command,
)
from einvoice.cli.review import (
    review_export_command,
    review_harvest_command,
    review_import_command,
    review_submit_command,
)
from profiles.pack import PackError

HANDLERS = {
    "classify-batch": classify_batch,
    "migrate": migrate,
    "ingest": ingest,
    "classify": classify,
    "janitor": janitor,
    "worker": worker_command,
    "output": output_command,
    "report": report_command,
    "config show": config_show,
    "setup": setup_command,
    "taxonomy load": taxonomy_load_command,
    "taxonomy promote": taxonomy_promote_command,
    "threshold-policy load": policy_load_command,
    "threshold-policy promote": policy_promote_command,
    "threshold-policy reapply": policy_reapply_command,
    "tier2 build": tier2_build_command,
    "tier2 evaluate": tier2_evaluate_command,
    "tier3 build": tier3_build_command,
    "tier3 evaluate": tier3_evaluate_command,
    "tier3 run": tier3_run_command,
    "review submit": review_submit_command,
    "review export": review_export_command,
    "review import": review_import_command,
    "review harvest": review_harvest_command,
    "purge": purge_command,
    "cache invalidate": cache_invalidate_command,
    "metrics fold": metrics_fold_command,
    "metrics backfill-escalated": metrics_backfill_escalated_command,
    "export predictions": export_predictions_command,
}


def main(argv: list[str] | None = None) -> int:
    try:
        parser = build_parser()
    except PackError as error:
        raise SystemExit(f"cannot load the country pack: {error}") from None
    args = parser.parse_args(argv)
    name = command_name(args)
    try:
        handler = HANDLERS[name]
    except KeyError:
        raise SystemExit(f"unknown command: {name}") from None
    return run_audited(args, handler)

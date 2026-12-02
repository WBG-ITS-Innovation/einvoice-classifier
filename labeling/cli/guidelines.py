from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from labeling.guidelines import Crosswalk
    from taxonomy.schema import Taxonomy


def _ranked_excerpts(
    args: argparse.Namespace, crosswalk: Crosswalk, taxonomy: Taxonomy
) -> tuple[dict[str, str], str]:
    from labeling.guidelines import count_purchases, ranked_excerpts

    purchases = count_purchases(args.purchases) if args.purchases else None
    overrides: dict[str, int] = {}
    parts = [f"crosswalk:{Path(args.workbook).name}", "ranked"]
    parts.append(
        f"purchases={Path(args.purchases).name};min={args.min_purchases}"
        if args.purchases
        else "purchases=none"
    )
    parts.append(f"per_category={args.per_category}")
    if args.emphasis:
        lines = Path(args.emphasis).read_text(encoding="utf-8").splitlines()
        ids = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
        overrides = dict.fromkeys(ids, args.emphasis_per_category)
        parts.append(f"emphasis={Path(args.emphasis).name}:{args.emphasis_per_category}")
    parts.append(f"seed={args.seed}")
    mapping = ranked_excerpts(
        crosswalk,
        taxonomy,
        purchases=purchases,
        per_category=args.per_category,
        overrides=overrides,
        min_purchases=args.min_purchases,
        seed=args.seed,
    )
    return mapping, ";".join(parts)


def _cmd_guidelines(args: argparse.Namespace) -> int:
    from labeling.guidelines import (
        excerpts,
        load_crosswalk,
        render_guidelines,
        write_provisional_descriptions,
    )
    from taxonomy.schema import load_taxonomy

    taxonomy_path = Path(args.taxonomy).resolve()
    output = Path(args.output).resolve()
    if output == taxonomy_path or taxonomy_path.parent in output.parents:
        raise SystemExit(
            f"--output {args.output} would land inside {taxonomy_path.parent}; "
            f"guidelines and excerpts are kept beside the taxonomy, never in it."
        )
    if args.guidelines_command == "excerpts":
        if args.sampler == "flat" and args.purchases is not None:
            raise SystemExit("--sampler flat takes no --purchases; it samples every name alike")
        if args.sampler == "flat" and args.emphasis is not None:
            raise SystemExit(
                "--sampler flat takes no --emphasis; it gives every category --per-category names"
            )
        if (args.emphasis is None) != (args.emphasis_per_category is None):
            raise SystemExit("--emphasis and --emphasis-per-category go together")
    taxonomy = load_taxonomy(str(taxonomy_path))
    try:
        crosswalk = load_crosswalk(args.workbook)
        if args.guidelines_command == "render":
            decisions = Path(args.decisions).read_text(encoding="utf-8") if args.decisions else ""
            text = render_guidelines(
                crosswalk,
                taxonomy,
                version=args.version,
                workbook_name=Path(args.workbook).name,
                decisions=decisions,
                examples_per_class=args.examples_per_class,
            )
            output.write_text(text, encoding="utf-8")
            print(len(taxonomy.categories))
            return 0
        if args.sampler == "flat":
            mapping = excerpts(crosswalk, taxonomy, per_category=args.per_category, seed=args.seed)
            generated_by = f"crosswalk:{Path(args.workbook).name};seed={args.seed}"
        else:
            mapping, generated_by = _ranked_excerpts(args, crosswalk, taxonomy)
        count = write_provisional_descriptions(output, taxonomy, mapping, generated_by)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(count)
    return 0


def _cmd_adjudicate(args: argparse.Namespace) -> int:
    from labeling.adjudicate import (
        check_keys,
        check_keys_against_keyed,
        compare_sheets,
        convert_sheet,
        export_blank,
        export_sheet,
        import_sheet,
        merge_decisions,
        write_gold,
    )
    from taxonomy.schema import load_taxonomy

    try:
        if args.adjudicate_command in ("export", "blank"):
            output = Path(args.output)
            taxonomy = load_taxonomy(args.taxonomy) if output.suffix.lower() == ".xlsx" else None
            write = export_sheet if args.adjudicate_command == "export" else export_blank
            print(write(Path(args.input), output, taxonomy))
            return 0
        if args.adjudicate_command == "convert":
            print(convert_sheet(Path(args.input), Path(args.output), load_taxonomy(args.taxonomy)))
            return 0
        if args.adjudicate_command == "compare":
            report = compare_sheets(Path(args.a), Path(args.b), load_taxonomy(args.taxonomy))
            print(
                f"agreement={report.overall:.3f} agreed={report.agreed} disagreed={report.disagreed} abstained={report.abstained}"
            )
            for category, agreement in sorted(report.per_category.items()):
                print(
                    f"  {category}: precision={agreement.precision:.3f} recall={agreement.recall:.3f} support={agreement.support}"
                )
            if args.json:
                import json
                from dataclasses import asdict

                Path(args.json).write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False))
            return 0
        if args.adjudicate_command == "merge":
            print(merge_decisions(Path(args.into), Path(args.source), Path(args.output)))
            return 0
        if (args.proposals is None) == (args.keys is None):
            raise SystemExit("adjudicate import needs exactly one of --proposals or --keys")
        rows = import_sheet(
            Path(args.input), load_taxonomy(args.taxonomy), guidelines=args.guidelines
        )
        if args.proposals is not None:
            rows = check_keys(Path(args.proposals), rows)
        else:
            rows = check_keys_against_keyed(Path(args.keys), rows)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(write_gold(args.output, rows))
    return 0

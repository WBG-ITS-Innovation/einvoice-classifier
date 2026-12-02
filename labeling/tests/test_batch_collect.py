import json

import pytest

from einvoice.llm.prompt import strip_fence
from labeling.batch_collect import collect, reason_kind, response_text
from labeling.batch_jobs import submit
from labeling.batch_records import Variant, prepare, prepare_retry, read_manifest
from labeling.io import _rows
from labeling.keys import KeyedItem
from labeling.ports import LabellerError
from labeling.prompt import parse_answers
from labeling.tests.batch_fakes import FakeBedrock, FakeS3
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
CODE = TAXONOMY.categories[0].source_code
CATEGORY = TAXONOMY.categories[0].id


def _converse(text, tokens=(100, 20)):
    return {
        "output": {"message": {"content": [{"text": text}]}},
        "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1]},
    }


def _ok(n):
    return json.dumps({"answers": [{"item": i, "code": CODE} for i in range(1, n + 1)]})


def _submitted(tmp_path, n=200):
    items = [KeyedItem(f"k{i:03d}", f"articulo {i}", 1) for i in range(n)]
    run = tmp_path / "run"
    prepare(
        run,
        items,
        TAXONOMY,
        run_id="r1",
        model_id="m",
        region="us-east-1",
        variants=[Variant("names", 2)],
        body_format="converse",
        excerpts_path=None,
        guidelines_version=None,
        min_records=100,
        max_records=1000,
    )
    bedrock, s3 = FakeBedrock(), FakeS3()
    submit(run, bedrock=bedrock, s3=s3, bucket="b", prefix="p", role_arn="r")
    arn = read_manifest(run).parts[0]["job_arn"]
    bedrock.statuses[arn] = "Completed"
    return run, bedrock, s3


def _write_output(s3, lines):
    body = "\n".join(json.dumps(line) for line in lines).encode("utf-8")
    s3.put("b", "p/r1/output/part-000/job1/part-000.jsonl.out", body)


def _records(run):
    return [
        json.loads(line)
        for line in (run / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_shuffled_output_joins_by_record_id(tmp_path):
    run, bedrock, s3 = _submitted(tmp_path)
    lines = [{"recordId": r["recordId"], "modelOutput": _converse(_ok(2))} for r in _records(run)]
    _write_output(s3, list(reversed(lines)))
    shape = collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)
    answers = [
        json.loads(l) for l in (run / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(answers) == 200 and {a["category"] for a in answers} == {CATEGORY}
    assert (
        shape["names@2"]["answered_records"] == 100
        and shape["names@2"]["input_tokens"] == 100 * 100
    )


def test_each_failure_lands_with_its_own_reason(tmp_path):
    run, bedrock, s3 = _submitted(tmp_path)
    records = _records(run)
    lines = [{"recordId": r["recordId"], "modelOutput": _converse(_ok(2))} for r in records[4:]]
    lines += [
        {"recordId": records[0]["recordId"], "modelOutput": _converse("no es json")},
        {"recordId": records[1]["recordId"], "modelOutput": _converse(_ok(1))},
        {
            "recordId": records[2]["recordId"],
            "modelOutput": _converse(
                json.dumps({"answers": [{"item": 1, "code": 999}, {"item": 2, "code": CODE}]})
            ),
        },
        {
            "recordId": records[3]["recordId"],
            "error": {"errorCode": 400, "errorMessage": "bad input"},
        },
    ]
    del lines[0]
    _write_output(s3, lines)
    shape = collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)
    failures = {
        json.loads(l)["recordId"]: json.loads(l)["reason"]
        for l in (run / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert failures == {
        records[0]["recordId"]: "not_json",
        records[1]["recordId"]: "wrong_count",
        records[2]["recordId"]: "unknown_code",
        records[3]["recordId"]: "error",
        records[4]["recordId"]: "missing",
    }
    assert shape["names@2"]["failures"] == {
        "not_json": 1,
        "wrong_count": 1,
        "unknown_code": 1,
        "error": 1,
        "missing": 1,
    }


def test_the_shape_counts_records_items_tokens_and_fences_per_variant(tmp_path):
    run, bedrock, s3 = _submitted(tmp_path)
    records = _records(run)
    fenced = "```json\n" + _ok(2) + "\n```"
    lines = [
        {
            "recordId": r["recordId"],
            "modelOutput": _converse(fenced if i % 3 == 0 else _ok(2), tokens=(10, 2)),
        }
        for i, r in enumerate(records[:-1])
    ]
    _write_output(s3, lines)

    shape = collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)

    assert shape == {
        "names@2": {
            "records": 100,
            "answered_records": 99,
            "items": 200,
            "answered_items": 198,
            "fenced": 33,
            "input_tokens": 990,
            "output_tokens": 198,
            "failures": {"missing": 1},
        },
        "_jobs": {"part-000.jsonl": "Completed"},
        "_unattributed": 0,
    }


def test_a_failed_job_turns_every_record_into_a_missing_failure(tmp_path):
    run, bedrock, s3 = _submitted(tmp_path)
    bedrock.statuses[read_manifest(run).parts[0]["job_arn"]] = "Failed"
    shape = collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)
    assert shape["names@2"]["failures"] == {"missing": 100}


def test_collect_refuses_a_job_still_running(tmp_path):
    run, bedrock, s3 = _submitted(tmp_path)
    bedrock.statuses[read_manifest(run).parts[0]["job_arn"]] = "InProgress"
    with pytest.raises(
        ValueError, match=r"part-000.jsonl is InProgress; collect needs every job finished"
    ):
        collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)


def test_an_interrupted_download_leaves_no_answer_file(tmp_path):
    run, bedrock, _ = _submitted(tmp_path)
    s3 = FakeS3(fail_download_after=0)
    _write_output(
        s3, [{"recordId": r["recordId"], "modelOutput": _converse(_ok(2))} for r in _records(run)]
    )
    with pytest.raises(OSError):
        collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)
    assert not (run / "answers.jsonl").exists() and not list((run / "output").rglob("*.out"))


def test_fenced_json_and_reasoning_blocks_are_read():
    output = {
        "output": {
            "message": {
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "hmm"}}},
                    {"text": "```json\n" + _ok(1) + "\n```"},
                ]
            }
        },
        "usage": {"inputTokens": 5, "outputTokens": 7},
    }
    text, tokens_in, tokens_out = response_text(output)
    body, fenced = strip_fence(text)
    assert fenced and parse_answers(body, TAXONOMY, expected=1)[0].category == CATEGORY
    assert (tokens_in, tokens_out) == (5, 7)


def test_anthropic_output_is_read():
    text, tokens_in, tokens_out = response_text(
        {
            "content": [{"type": "text", "text": "x"}],
            "usage": {"input_tokens": 3, "output_tokens": 4},
        }
    )
    assert (text, tokens_in, tokens_out) == ("x", 3, 4)


@pytest.mark.parametrize(
    "raw,expected,kind",
    [
        ("[1]", 1, "not_json"),
        ('{"answers": 3}', 1, "not_json"),
        ('{"answers": [{"item": "1", "code": 1}]}', 1, "bad_entry"),
        ('{"answers": [{"item": 2, "code": 1}]}', 1, "item_out_of_range"),
        ('{"answers": [{"item": 1, "code": 1}, {"item": 1, "code": 1}]}', 2, "duplicate_item"),
        ('{"answers": [{"item": 1, "code": 999}]}', 1, "unknown_code"),
        ('{"answers": [{"item": 1, "code": 1}]}', 2, "wrong_count"),
    ],
)
def test_reason_kind_names_each_parse_refusal(raw, expected, kind):
    with pytest.raises(LabellerError) as caught:
        parse_answers(raw, TAXONOMY, expected=expected)
    assert reason_kind(str(caught.value)) == kind


def test_retry_rebuilds_only_the_failed_items_under_their_variant(tmp_path):
    run, bedrock, s3 = _submitted(tmp_path, n=400)
    records = _records(run)
    _write_output(
        s3,
        [
            {"recordId": r["recordId"], "modelOutput": _converse("x" if i < 100 else _ok(2))}
            for i, r in enumerate(records)
        ],
    )
    collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)
    retry = prepare_retry(
        run, tmp_path / "retry", TAXONOMY, run_id="r1-retry1", min_records=100, max_records=1000
    )
    assert (
        retry.parent_run == "r1"
        and retry.item_count == 200
        and retry.variants == [{"condition": "names", "record_size": 2}]
    )


def _two_variant_failed_run(tmp_path):
    items = [KeyedItem(f"k{i:03d}", f"articulo {i}", 1) for i in range(400)]
    run = tmp_path / "run"
    prepare(
        run,
        items,
        TAXONOMY,
        run_id="r1",
        model_id="m",
        region="us-east-1",
        variants=[Variant("names", 2), Variant("names", 4)],
        body_format="converse",
        excerpts_path=None,
        guidelines_version=None,
        min_records=100,
        max_records=1000,
    )
    bedrock, s3 = FakeBedrock(), FakeS3()
    submit(run, bedrock=bedrock, s3=s3, bucket="b", prefix="p", role_arn="r")
    for part in read_manifest(run).parts:
        bedrock.statuses[part["job_arn"]] = "Completed"
    for part in read_manifest(run).parts:
        stem = part["name"].removesuffix(".jsonl")
        records = list(_records(run))
        ids = {
            json.loads(l)["recordId"]
            for l in (run / "input" / part["name"]).read_text(encoding="utf-8").splitlines()
        }
        lines = [
            {"recordId": r["recordId"], "modelOutput": _converse("x")}
            for r in records
            if r["recordId"] in ids
        ]
        s3.put(
            "b",
            f"p/r1/output/{stem}/job/{stem}.jsonl.out",
            "\n".join(json.dumps(l) for l in lines).encode("utf-8"),
        )
    collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)
    return run


def test_retry_across_variants_needs_a_selector(tmp_path):
    run = _two_variant_failed_run(tmp_path)
    with pytest.raises(
        ValueError,
        match=r"failed under 2 variants \(names@2, names@4\); pass --variant to retry one",
    ):
        prepare_retry(
            run, tmp_path / "retry", TAXONOMY, run_id="r1-retry1", min_records=1, max_records=1000
        )


def test_retry_with_a_selector_rebuilds_only_that_variant(tmp_path):
    run = _two_variant_failed_run(tmp_path)
    retry = prepare_retry(
        run,
        tmp_path / "retry",
        TAXONOMY,
        run_id="r1-retry1",
        min_records=1,
        max_records=1000,
        variant=Variant("names", 4),
    )
    assert retry.item_count == 400 and retry.variants == [{"condition": "names", "record_size": 4}]
    with pytest.raises(ValueError, match="has no failures under excerpts@4"):
        prepare_retry(
            run,
            tmp_path / "retry2",
            TAXONOMY,
            run_id="r1-retry2",
            min_records=1,
            max_records=1000,
            variant=Variant("excerpts", 4),
        )


def test_malformed_output_lines_do_not_abort_collect(tmp_path):
    run, bedrock, s3 = _submitted(tmp_path)
    records = _records(run)
    lines = [{"recordId": r["recordId"], "modelOutput": _converse(_ok(2))} for r in records[3:]]
    lines += [
        {"recordId": records[0]["recordId"], "modelOutput": None},
        {"recordId": records[1]["recordId"], "modelOutput": {"output": {}}},
        {"modelOutput": _converse(_ok(2))},
    ]
    _write_output(s3, lines)
    shape = collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)
    failures = {
        json.loads(l)["recordId"]: json.loads(l)["reason"]
        for l in (run / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert failures == {
        records[0]["recordId"]: "bad_output",
        records[1]["recordId"]: "bad_output",
        records[2]["recordId"]: "missing",
    }
    assert shape["_unattributed"] == 1


from labeling.batch_collect import merge, realtime, to_corpus
from labeling.ports import LabelAnswer


class _OneByOne:
    name = "fake"

    def __init__(self, fail_on=()):
        self.fail_on = set(fail_on)

    def label_batch(self, requests):
        assert len(requests) == 1
        if requests[0].text in self.fail_on:
            raise LabellerError("throttled")
        return [LabelAnswer(category=CATEGORY)]


def _collected_with_failures(tmp_path, failing=2):
    run, bedrock, s3 = _submitted(tmp_path)
    records = _records(run)
    _write_output(
        s3,
        [
            {"recordId": r["recordId"], "modelOutput": _converse("x" if i < failing else _ok(2))}
            for i, r in enumerate(records)
        ],
    )
    collect(run, bedrock=bedrock, s3=s3, taxonomy=TAXONOMY)
    return run


def test_realtime_answers_failed_items_one_at_a_time_and_marks_the_rest(tmp_path):
    run = _collected_with_failures(tmp_path)
    answered, unanswered = realtime(run, lambda condition: _OneByOne(fail_on={"articulo 0"}))
    assert (answered, unanswered) == (3, 1)
    rows = [
        json.loads(l)
        for l in (run / "realtime-answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {r["key"]: r["unanswered"] for r in rows}["k000"] is True


def test_merge_covers_every_item_once(tmp_path):
    run = _collected_with_failures(tmp_path)
    realtime(run, lambda condition: _OneByOne())
    merged = merge([run])
    assert (
        len(merged) == 200
        and len({(m["condition"], m["record_size"], m["key"]) for m in merged}) == 200
    )
    assert not any(m["unanswered"] for m in merged)


def test_merge_marks_items_no_run_answered(tmp_path):
    run = _collected_with_failures(tmp_path)
    merged = merge([run])
    assert sum(m["unanswered"] for m in merged) == 4


def test_merge_skips_a_realtime_retry_that_went_unanswered(tmp_path):
    run = _collected_with_failures(tmp_path)
    realtime(run, lambda condition: _OneByOne(fail_on={"articulo 0"}))
    merged = {m["key"]: m for m in merge([run])}
    assert merged["k000"] == {
        "key": "k000",
        "description": "articulo 0",
        "condition": "names",
        "record_size": 2,
        "recordId": None,
        "category": None,
        "abstained": False,
        "unanswered": True,
        "run_id": None,
    }
    assert merged["k001"]["recordId"].startswith("realtime:")
    assert sum(m["unanswered"] for m in merged.values()) == 1


def test_collect_refuses_a_part_never_submitted(tmp_path):
    items = [KeyedItem(f"k{i:03d}", f"articulo {i}", 1) for i in range(200)]
    run = tmp_path / "run"
    prepare(
        run,
        items,
        TAXONOMY,
        run_id="r1",
        model_id="m",
        region="us-east-1",
        variants=[Variant("names", 2)],
        body_format="converse",
        excerpts_path=None,
        guidelines_version=None,
        min_records=100,
        max_records=1000,
    )
    with pytest.raises(
        ValueError,
        match=r"^part-000\.jsonl was never submitted; run `labeling bedrock submit` first$",
    ):
        collect(run, bedrock=FakeBedrock(), s3=FakeS3(), taxonomy=TAXONOMY)


def test_merge_refuses_an_item_answered_twice(tmp_path):
    run = _collected_with_failures(tmp_path, failing=0)
    (run / "realtime-answers.jsonl").write_text(
        json.dumps(
            {
                "key": "k000",
                "description": "articulo 0",
                "condition": "names",
                "record_size": 2,
                "recordId": "rt",
                "category": CATEGORY,
                "abstained": False,
                "unanswered": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="key 'k000' under names@2 is answered twice"):
        merge([run])


def test_to_corpus_splits_categories_abstentions_and_unanswered(tmp_path):
    merged = [
        {
            "key": "a",
            "description": "aceite",
            "condition": "names",
            "record_size": 2,
            "category": CATEGORY,
            "abstained": False,
            "unanswered": False,
        },
        {
            "key": "b",
            "description": "descuento",
            "condition": "names",
            "record_size": 2,
            "category": None,
            "abstained": True,
            "unanswered": False,
        },
        {
            "key": "c",
            "description": "x",
            "condition": "names",
            "record_size": 2,
            "category": None,
            "abstained": False,
            "unanswered": True,
        },
        {
            "key": "d",
            "description": "otro",
            "condition": "names",
            "record_size": 50,
            "category": CATEGORY,
            "abstained": False,
            "unanswered": False,
        },
    ]
    counts = to_corpus(
        merged,
        condition="names",
        record_size=2,
        groups={"a": 7},
        taxonomy=TAXONOMY,
        corpus_path=tmp_path / "c.jsonl",
        out_of_scope_path=tmp_path / "o.jsonl",
    )
    assert counts == (1, 1, 1)
    row = json.loads((tmp_path / "c.jsonl").read_text(encoding="utf-8"))
    assert row == {
        "description": "aceite",
        "category": CATEGORY,
        "source": "llm_label",
        "key": "a",
        "group": 7,
    }


def _retry_run(tmp_path, original, answer_keys):
    prepare_retry(
        original, tmp_path / "retry", TAXONOMY, run_id="r1-retry1", min_records=1, max_records=1000
    )
    retry = tmp_path / "retry"
    rows = [
        {
            "key": k,
            "description": f"articulo {k[1:].lstrip('0') or 0}",
            "condition": "names",
            "record_size": 2,
            "recordId": "x",
            "category": CATEGORY,
            "abstained": False,
        }
        for k in answer_keys
    ]
    (retry / "answers.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return retry


def test_merge_takes_retried_items_from_the_retry_run(tmp_path):
    run = _collected_with_failures(tmp_path)
    failed = [k for _n, f in _rows(run / "failures.jsonl") for k in f["keys"]]
    retry = _retry_run(tmp_path, run, failed)
    merged = merge([run, retry])
    assert len(merged) == 200 and not any(m["unanswered"] for m in merged)
    by_key = {m["key"]: m["run_id"] for m in merged}
    assert {by_key[k] for k in failed} == {"r1-retry1"} and len(failed) == 4
    assert {v for k, v in by_key.items() if k not in failed} == {"r1"}


def test_merge_refuses_a_retry_answer_outside_the_original(tmp_path):
    run = _collected_with_failures(tmp_path)
    retry = _retry_run(tmp_path, run, ["k999"])
    with pytest.raises(ValueError, match="is not in"):
        merge([run, retry])

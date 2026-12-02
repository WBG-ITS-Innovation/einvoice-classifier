import pytest

from labeling.batch_records import Variant, build_records, prepare, read_manifest, split_parts
from labeling.keys import KeyedItem
from labeling.prompt import ARTICLES_MARKER
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")


def _items(n):
    return [
        KeyedItem(key=f"k{i:04d}", representative=f"articulo numero {i}", raw_count=1)
        for i in range(n)
    ]


def test_records_carry_the_shared_prefix_as_system_and_number_items_from_one():
    bodies, index = build_records(
        _items(30),
        TAXONOMY,
        run_id="r1",
        variants=[Variant("names", 25)],
        descriptions={"names": None},
        body_format="converse",
    )
    assert [b["recordId"] for b in bodies] == ["r1.names.25.000000", "r1.names.25.000001"]
    first = bodies[0]["modelInput"]
    assert ARTICLES_MARKER not in first["system"][0]["text"]
    user = first["messages"][0]["content"][0]["text"]
    assert (
        user.startswith(ARTICLES_MARKER)
        and "1. articulo numero 0" in user
        and "25. articulo numero 24" in user
    )
    assert index[1]["keys"] == [f"k{i:04d}" for i in range(25, 30)]
    assert first["inferenceConfig"]["maxTokens"] == 40 * 25 + 200


def test_two_variants_cover_every_item_each():
    bodies, index = build_records(
        _items(100),
        TAXONOMY,
        run_id="r",
        variants=[Variant("names", 25), Variant("names", 50)],
        descriptions={"names": None},
        body_format="converse",
    )
    assert len(bodies) == 4 + 2
    assert sorted(k for row in index if row["record_size"] == 50 for k in row["keys"]) == [
        f"k{i:04d}" for i in range(100)
    ]


def test_anthropic_body():
    bodies, _ = build_records(
        _items(2),
        TAXONOMY,
        run_id="r",
        variants=[Variant("names", 25)],
        descriptions={"names": None},
        body_format="anthropic",
    )
    body = bodies[0]["modelInput"]
    assert (
        body["anthropic_version"] == "bedrock-2023-05-31"
        and body["messages"][0]["content"][0]["type"] == "text"
    )


def test_split_refuses_below_the_job_minimum():
    with pytest.raises(
        ValueError,
        match="99 records is below the per-job minimum of 100; answer this set with `labeling bedrock realtime`",
    ):
        split_parts([{"recordId": str(i)} for i in range(99)], min_records=100, max_records=1000)


def test_split_spreads_evenly_under_the_maximum():
    parts = split_parts(
        [{"recordId": str(i)} for i in range(250)], min_records=100, max_records=200
    )
    assert [len(p) for p in parts] == [125, 125]


def test_prepare_refuses_a_screened_item(tmp_path):
    items = [*_items(200), KeyedItem("p", "maria fernandez 012-555-0142", 1)]
    with pytest.raises(
        ValueError,
        match="1 items match the screen, first 'p' \\(phone\\); run `labeling screen` first",
    ):
        prepare(
            tmp_path / "run",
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


def test_prepare_writes_a_run_once(tmp_path):
    kwargs = {
        "run_id": "r1",
        "model_id": "m",
        "region": "us-east-1",
        "variants": [Variant("names", 2)],
        "body_format": "converse",
        "excerpts_path": None,
        "guidelines_version": "v1",
        "min_records": 100,
        "max_records": 1000,
    }
    manifest = prepare(tmp_path / "run", _items(200), TAXONOMY, **kwargs)
    assert manifest.record_count == 100 and manifest.item_count == 200
    assert read_manifest(tmp_path / "run").parts[0]["job_arn"] is None
    assert (
        len(
            (tmp_path / "run" / "input" / "part-000.jsonl").read_text(encoding="utf-8").splitlines()
        )
        == 100
    )
    with pytest.raises(ValueError, match="already holds a run"):
        prepare(tmp_path / "run", _items(200), TAXONOMY, **kwargs)


def test_prepare_refuses_a_bad_run_id(tmp_path):
    with pytest.raises(ValueError, match="run id 'Bad_ID' must match"):
        prepare(
            tmp_path / "run",
            _items(200),
            TAXONOMY,
            run_id="Bad_ID",
            model_id="m",
            region="r",
            variants=[Variant("names", 2)],
            body_format="converse",
            excerpts_path=None,
            guidelines_version=None,
            min_records=100,
            max_records=1000,
        )

import json
from pathlib import Path
from typing import Any

import numpy
import pytest

from labeling.__main__ import main
from labeling.io import read_keyed, read_routed, write_keyed, write_routed
from labeling.keys import KeyedItem
from labeling.routing import Outcome, Routed


def write_csv(path: Path, rows: list[str]) -> None:
    path.write_bytes(("\r\n".join(rows) + "\r\n").encode("utf-8"))


def test_key_collapses_a_csv_onto_keys(tmp_path: Path) -> None:
    source, out = tmp_path / "in.csv", tmp_path / "keys.jsonl"
    write_csv(source, ["ARROZ PREM 10LB", "arroz   prem 10 lb", "ACEITE DE OLIVA"])
    assert main(["key", "--input", str(source), "--output", str(out)]) == 0
    assert len(read_keyed(out)) == 2


def test_key_keeps_a_bare_line_feed_and_a_lone_carriage_return_inside_an_item(
    tmp_path: Path,
) -> None:
    source, out = tmp_path / "in.csv", tmp_path / "keys.jsonl"
    write_csv(source, ["ACEITE\nDE OLIVA", "ARROZ\rPREM"])
    main(["key", "--input", str(source), "--output", str(out)])
    items = read_keyed(out)
    assert sorted(i.representative for i in items) == ["ACEITE\nDE OLIVA", "ARROZ\rPREM"]


def test_key_honours_a_limit(tmp_path: Path) -> None:
    source, out = tmp_path / "in.csv", tmp_path / "keys.jsonl"
    write_csv(source, [f"producto {i}" for i in range(100)])
    main(["key", "--input", str(source), "--output", str(out), "--limit", "10"])
    assert sum(i.raw_count for i in read_keyed(out)) == 10


def test_route_records_the_rule_that_fired(tmp_path: Path) -> None:
    source, keys, routed = (tmp_path / "in.csv", tmp_path / "k.jsonl", tmp_path / "r.jsonl")
    write_csv(
        source,
        [
            "Comision por tarjeta Visa 03/2026",
            "Cargo por servicio mensual cuenta 0012345",
            "ARROZ PREM",
        ],
    )
    main(["key", "--input", str(source), "--output", str(keys)])
    assert main(["route", "--input", str(keys), "--output", str(routed)]) == 0
    routes = {item.representative.split()[0]: r for item, r in read_routed(routed)}
    assert (routes["Comision"].outcome, routes["Comision"].rule) == (
        Outcome.RESOLVED,
        "intake-card-commission",
    )
    assert routes["Comision"].category == "servicios_financieros_y_de_seguros"
    assert routes["Cargo"].rule == "intake-bank-service-charge"
    assert routes["ARROZ"].outcome is Outcome.PASS_THROUGH


def test_route_reads_the_intake_rules_file_it_is_given(tmp_path: Path) -> None:
    source, keys, routed, rules = (
        tmp_path / "in.csv",
        tmp_path / "k.jsonl",
        tmp_path / "r.jsonl",
        tmp_path / "rules.yaml",
    )
    rules.write_text(
        "version: t\ntaxonomy_version: v1\npatterns:\n"
        "  - {name: comision, match: '^comision', category: alimentos}\n",
        encoding="utf-8",
    )
    write_csv(source, ["Comision Afiliados 000009370054321 Fecha:2026/03/11"])
    main(["key", "--input", str(source), "--output", str(keys)])
    main(["route", "--input", str(keys), "--output", str(routed), "--intake-rules", str(rules)])
    ((_item, result),) = read_routed(routed)
    assert result.category == "alimentos"


def test_route_refuses_an_intake_rules_file_naming_an_unknown_category(tmp_path: Path) -> None:
    keys, rules = tmp_path / "k.jsonl", tmp_path / "rules.yaml"
    rules.write_text(
        "version: t\ntaxonomy_version: v1\npatterns:\n"
        "  - {name: comision, match: '^comision', category: no_such}\n",
        encoding="utf-8",
    )
    write_keyed(keys, [KeyedItem("arroz", "ARROZ", 1)])
    with pytest.raises(SystemExit, match="maps to 'no_such', which taxonomy v1 does not have"):
        main(
            [
                "route",
                "--input",
                str(keys),
                "--output",
                str(tmp_path / "r.jsonl"),
                "--intake-rules",
                str(rules),
            ]
        )


def test_sample_writes_at_most_the_requested_size(tmp_path: Path) -> None:
    source, keys, out = (tmp_path / "in.csv", tmp_path / "k.jsonl", tmp_path / "s.jsonl")
    write_csv(source, [f"producto distinto item{i}" for i in range(50)])
    main(["key", "--input", str(source), "--output", str(keys)])
    main(["sample", "--input", str(keys), "--output", str(out), "--size", "5", "--seed", "0"])
    assert len(read_keyed(out)) == 5


def test_an_unknown_stage_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["nonsense"])
    assert "invalid choice: 'nonsense'" in capsys.readouterr().err


def test_every_stage_reports_what_it_wrote(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, out = tmp_path / "in.csv", tmp_path / "keys.jsonl"
    write_csv(source, ["ARROZ"])
    main(["key", "--input", str(source), "--output", str(out)])
    assert "1" in capsys.readouterr().out


def _write_routed_rows(path: Path, rows: list[tuple[str, int, Outcome]]) -> None:
    write_routed(
        path, [(KeyedItem(key, key, count), Routed(outcome)) for key, count, outcome in rows]
    )


def test_subsample_keeps_only_pass_through_keys(tmp_path: Path) -> None:
    routed, out = tmp_path / "routed.jsonl", tmp_path / "pool.jsonl"
    _write_routed_rows(
        routed,
        [
            ("arroz", 3, Outcome.PASS_THROUGH),
            ("descuento", 2, Outcome.OUT_OF_SCOPE),
            ("papel", 1, Outcome.PASS_THROUGH),
        ],
    )
    assert main(["subsample", "--input", str(routed), "--output", str(out)]) == 0
    pool = read_keyed(out)
    assert {item.key for item in pool} == {"arroz", "papel"}


def test_subsample_reduces_to_the_requested_size(tmp_path: Path) -> None:
    routed, out = tmp_path / "routed.jsonl", tmp_path / "pool.jsonl"
    _write_routed_rows(routed, [(f"key{i}", 1, Outcome.PASS_THROUGH) for i in range(20)])
    main(["subsample", "--input", str(routed), "--output", str(out), "--size", "5", "--seed", "0"])
    assert len(read_keyed(out)) == 5


def test_subsample_writes_its_pool_sorted_by_key(tmp_path: Path) -> None:
    routed, out = tmp_path / "routed.jsonl", tmp_path / "pool.jsonl"
    _write_routed_rows(
        routed,
        [
            ("papel", 1, Outcome.PASS_THROUGH),
            ("arroz", 1, Outcome.PASS_THROUGH),
            ("cemento", 1, Outcome.PASS_THROUGH),
        ],
    )
    main(["subsample", "--input", str(routed), "--output", str(out)])
    keys = [item.key for item in read_keyed(out)]
    assert keys == sorted(keys)


def test_subsample_without_a_size_keeps_the_whole_pool(tmp_path: Path) -> None:
    routed, out = tmp_path / "routed.jsonl", tmp_path / "pool.jsonl"
    _write_routed_rows(routed, [(f"key{i}", 1, Outcome.PASS_THROUGH) for i in range(9)])
    main(["subsample", "--input", str(routed), "--output", str(out)])
    assert len(read_keyed(out)) == 9


def _write_fake_vectors(path: Path, keys: list[str], dim: int = 4, seed: int = 0) -> None:
    from labeling.encode import write_vectors

    rng = numpy.random.default_rng(seed)
    vectors = rng.normal(size=(len(keys), dim)).astype(numpy.float32)
    vectors /= numpy.linalg.norm(vectors, axis=1, keepdims=True)
    write_vectors(path, keys, vectors, "cpu")


def test_group_refuses_an_oversized_input_on_cpu(tmp_path: Path) -> None:
    vectors, out = tmp_path / "vectors.npz", tmp_path / "groups.jsonl"
    _write_fake_vectors(vectors, ["a", "b", "c"])
    with pytest.raises(
        SystemExit,
        match=r"group was given 3 rows on CPU.*--device cuda.*subsample stage.*--max-rows deliberately",
    ):
        main(
            [
                "group",
                "--input",
                str(vectors),
                "--output",
                str(out),
                "--threshold",
                "0.9",
                "--max-rows",
                "2",
            ]
        )


def test_group_max_rows_raised_lets_an_oversized_input_through(tmp_path: Path) -> None:
    vectors, out = tmp_path / "vectors.npz", tmp_path / "groups.jsonl"
    _write_fake_vectors(vectors, ["a", "b", "c"])
    assert (
        main(
            [
                "group",
                "--input",
                str(vectors),
                "--output",
                str(out),
                "--threshold",
                "0.9",
                "--max-rows",
                "10",
            ]
        )
        == 0
    )
    assert len(_read_group_rows(out)) == 3


def test_group_on_a_non_cpu_device_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    import labeling.cli.corpus as cli_corpus

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(
        cli_corpus,
        "group_vectors",
        lambda vectors, threshold, device=None: numpy.arange(len(vectors)),
    )
    vectors, out = tmp_path / "vectors.npz", tmp_path / "groups.jsonl"
    _write_fake_vectors(vectors, ["a", "b", "c"])
    assert (
        main(
            [
                "group",
                "--input",
                str(vectors),
                "--output",
                str(out),
                "--threshold",
                "0.9",
                "--max-rows",
                "1",
                "--device",
                "mps",
            ]
        )
        == 0
    )
    assert len(_read_group_rows(out)) == 3


def test_group_refuses_cuda_when_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    vectors, out = tmp_path / "vectors.npz", tmp_path / "groups.jsonl"
    _write_fake_vectors(vectors, ["a", "b", "c"])
    with pytest.raises(SystemExit, match=r"--device cuda is not available here.*omit --device"):
        main(
            [
                "group",
                "--input",
                str(vectors),
                "--output",
                str(out),
                "--threshold",
                "0.9",
                "--device",
                "cuda",
            ]
        )


def test_group_gives_identical_ids_across_two_runs(tmp_path: Path) -> None:
    vectors = tmp_path / "vectors.npz"
    _write_fake_vectors(vectors, ["a", "b", "c", "d", "e"], seed=1)
    out1, out2 = tmp_path / "g1.jsonl", tmp_path / "g2.jsonl"
    main(["group", "--input", str(vectors), "--output", str(out1), "--threshold", "0.5"])
    main(["group", "--input", str(vectors), "--output", str(out2), "--threshold", "0.5"])
    assert _read_group_rows(out1) == _read_group_rows(out2)


def _read_group_rows(path: Path) -> list[Any]:
    rows: list[Any] = []
    with open(path, encoding="utf-8") as handle:
        rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


@pytest.fixture
def embedding_model_dir(tmp_path: Path) -> Path:
    from einvoice.embeddings import (
        EMBEDDING_MANIFEST_NAME,
        MODEL_NAME,
        PROBES_NAME,
        TOKENIZER_NAME,
        OnnxTextEncoder,
        read_embedding_model,
        sha256_file,
    )
    from einvoice.tests.test_embeddings import (
        DIMENSION,
        _manifest_payload,
        _write_onnx_model,
        _write_tokenizer,
    )

    root = tmp_path / "embedding"
    root.mkdir()
    _write_tokenizer(root)
    _write_onnx_model(root)
    payload = _manifest_payload(
        dimension=DIMENSION,
        pad_token="<pad>",
        query_prefix="papel ",
        passage_prefix="blanco ",
        artifacts={
            MODEL_NAME: sha256_file(root / MODEL_NAME),
            TOKENIZER_NAME: sha256_file(root / TOKENIZER_NAME),
        },
    )
    (root / EMBEDDING_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")

    model = read_embedding_model(root)
    probe_encoder = OnnxTextEncoder(model)
    probe_texts = ["arroz", "saco"]
    probe_vectors = probe_encoder.encode_passages(probe_texts)
    rows = [
        json.dumps({"text": t, "vector": [float(x) for x in v]})
        for t, v in zip(probe_texts, probe_vectors)
    ]
    (root / PROBES_NAME).write_text("\n".join(rows) + "\n", encoding="utf-8")
    payload["probe_count"] = len(rows)
    (root / EMBEDDING_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_encode_writes_a_unit_vector_per_key(tmp_path: Path, embedding_model_dir: Path) -> None:
    from einvoice.tests.test_embeddings import DIMENSION
    from labeling.encode import read_vectors

    keys_path, out = tmp_path / "keys.jsonl", tmp_path / "vectors.npz"
    write_keyed(
        keys_path,
        [
            KeyedItem("arroz", "arroz saco", 3),
            KeyedItem("papel", "papel blanco", 1),
        ],
    )
    assert (
        main(
            [
                "encode",
                "--input",
                str(keys_path),
                "--output",
                str(out),
                "--embedding-model",
                str(embedding_model_dir),
            ]
        )
        == 0
    )
    keys, vectors, device = read_vectors(out)
    assert keys == ["arroz", "papel"]
    assert vectors.shape == (2, DIMENSION)
    assert device == "cpu"
    numpy.testing.assert_allclose(numpy.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_encode_refuses_cuda_when_unavailable(
    tmp_path: Path, embedding_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"])
    keys_path, out = tmp_path / "keys.jsonl", tmp_path / "vectors.npz"
    write_keyed(keys_path, [KeyedItem("arroz", "arroz", 1)])
    with pytest.raises(SystemExit, match=r"--device cuda is not available here.*omit --device"):
        main(
            [
                "encode",
                "--input",
                str(keys_path),
                "--output",
                str(out),
                "--embedding-model",
                str(embedding_model_dir),
                "--device",
                "cuda",
            ]
        )


def test_encode_verifies_probes_on_cpu_even_when_a_device_is_requested(
    tmp_path: Path, embedding_model_dir: Path
) -> None:
    from einvoice.embeddings import PROBES_NAME, EmbeddingError

    probes_path = embedding_model_dir / PROBES_NAME
    rows = [
        json.loads(line)
        for line in probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows[0]["vector"] = [0.0] * len(rows[0]["vector"])
    probes_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    keys_path, out = tmp_path / "keys.jsonl", tmp_path / "vectors.npz"
    write_keyed(keys_path, [KeyedItem("arroz", "arroz", 1)])
    with pytest.raises(EmbeddingError, match="encodes to a vector at cosine"):
        main(
            [
                "encode",
                "--input",
                str(keys_path),
                "--output",
                str(out),
                "--embedding-model",
                str(embedding_model_dir),
                "--device",
                "cuda",
            ]
        )


def test_encode_refuses_a_routed_file(tmp_path: Path, embedding_model_dir: Path) -> None:
    routed_path, out = tmp_path / "routed.jsonl", tmp_path / "vectors.npz"
    _write_routed_rows(routed_path, [("arroz", 1, Outcome.PASS_THROUGH)])
    with pytest.raises(ValueError, match="routed file rather than a keyed one"):
        main(
            [
                "encode",
                "--input",
                str(routed_path),
                "--output",
                str(out),
                "--embedding-model",
                str(embedding_model_dir),
            ]
        )


def test_partition_splits_the_heaviest_keys_into_the_head(tmp_path: Path) -> None:
    keys_path = tmp_path / "keys.jsonl"
    head_out, tail_out = tmp_path / "head.jsonl", tmp_path / "tail.jsonl"
    items = [KeyedItem(f"key{i}", f"rep{i}", count) for i, count in enumerate([10, 5, 3, 1, 1])]
    write_keyed(keys_path, items)
    assert (
        main(
            [
                "partition",
                "--input",
                str(keys_path),
                "--head-output",
                str(head_out),
                "--tail-output",
                str(tail_out),
                "--head-size",
                "2",
            ]
        )
        == 0
    )
    assert {i.key for i in read_keyed(head_out)} == {"key0", "key1"}
    assert {i.key for i in read_keyed(tail_out)} == {"key2", "key3", "key4"}


def test_partition_prints_the_heads_coverage_share(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from labeling.sample import coverage
    from labeling.sample import partition as partition_fn

    keys_path = tmp_path / "keys.jsonl"
    head_out, tail_out = tmp_path / "head.jsonl", tmp_path / "tail.jsonl"
    items = [KeyedItem(f"key{i}", f"rep{i}", count) for i, count in enumerate([10, 5, 3, 1, 1])]
    write_keyed(keys_path, items)
    main(
        [
            "partition",
            "--input",
            str(keys_path),
            "--head-output",
            str(head_out),
            "--tail-output",
            str(tail_out),
            "--head-size",
            "2",
        ]
    )
    expected_head, _ = partition_fn(items, 2)
    expected_share = coverage(expected_head, items)
    assert f"2 {expected_share:.4f}" == capsys.readouterr().out.strip()


def test_partition_refuses_a_routed_file(tmp_path: Path) -> None:
    routed_path = tmp_path / "routed.jsonl"
    head_out, tail_out = tmp_path / "head.jsonl", tmp_path / "tail.jsonl"
    _write_routed_rows(routed_path, [("arroz", 1, Outcome.PASS_THROUGH)])
    with pytest.raises(ValueError, match="routed file rather than a keyed one"):
        main(
            [
                "partition",
                "--input",
                str(routed_path),
                "--head-output",
                str(head_out),
                "--tail-output",
                str(tail_out),
                "--head-size",
                "1",
            ]
        )


def test_sample_draws_one_per_group_before_a_second(tmp_path: Path) -> None:
    keys_path, groups_path, out = tmp_path / "k.jsonl", tmp_path / "g.jsonl", tmp_path / "s.jsonl"
    items = [KeyedItem(f"key{i}", f"rep{i}", 1) for i in range(6)]
    write_keyed(keys_path, items)
    group_a, group_b = {"key0", "key1", "key2"}, {"key3", "key4", "key5"}
    with open(groups_path, "w", encoding="utf-8") as handle:
        for item in items:
            gid = 0 if item.key in group_a else 1
            handle.write(json.dumps({"key": item.key, "group": gid}) + "\n")

    main(
        [
            "sample",
            "--input",
            str(keys_path),
            "--output",
            str(out),
            "--size",
            "2",
            "--seed",
            "0",
            "--groups",
            str(groups_path),
        ]
    )
    picked = {item.key for item in read_keyed(out)}
    assert len(picked) == 2
    assert picked & group_a
    assert picked & group_b


def test_sample_refuses_groups_missing_an_input_key(tmp_path: Path) -> None:
    keys_path, groups_path, out = tmp_path / "k.jsonl", tmp_path / "g.jsonl", tmp_path / "s.jsonl"
    write_keyed(keys_path, [KeyedItem("arroz", "arroz", 1), KeyedItem("papel", "papel", 1)])
    with open(groups_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"key": "arroz", "group": 0}) + "\n")
    with pytest.raises(SystemExit, match="papel"):
        main(
            [
                "sample",
                "--input",
                str(keys_path),
                "--output",
                str(out),
                "--size",
                "1",
                "--seed",
                "0",
                "--groups",
                str(groups_path),
            ]
        )


def test_sample_refuses_a_routed_file(tmp_path: Path) -> None:
    routed_path, out = tmp_path / "routed.jsonl", tmp_path / "s.jsonl"
    _write_routed_rows(routed_path, [("descuento", 1, Outcome.OUT_OF_SCOPE)])
    with pytest.raises(ValueError, match="routed file rather than a keyed one"):
        main(
            [
                "sample",
                "--input",
                str(routed_path),
                "--output",
                str(out),
                "--size",
                "1",
                "--seed",
                "0",
            ]
        )

import json

import joblib
import pandas
import pytest
from sklearn.preprocessing import LabelEncoder

from labeling.__main__ import main
from labeling.composition import composition_from_codes, read_composition, write_composition
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
ID_OF = {c.source_code: c.id for c in TAXONOMY.categories}


def test_counts_every_category_including_the_absent_ones():
    composition = composition_from_codes([1, 1, 2], TAXONOMY, source="test")
    assert len(composition.counts) == 80
    assert composition.counts[ID_OF[1]] == 2
    assert composition.counts[ID_OF[2]] == 1
    assert composition.counts["terrenos_edificios_estructuras_y_vias"] == 0
    assert composition.rows == 3
    assert sum(composition.counts.values()) == composition.rows


def test_refuses_a_code_outside_the_taxonomy():
    with pytest.raises(ValueError, match="source_code 999 is not in taxonomy v1"):
        composition_from_codes([1, 999], TAXONOMY, source="test")


def test_refuses_no_rows():
    with pytest.raises(ValueError, match="no rows to compose"):
        composition_from_codes([], TAXONOMY, source="test")


def test_round_trips_and_refuses_a_file_whose_counts_do_not_sum(tmp_path):
    path = tmp_path / "c.json"
    write_composition(path, composition_from_codes([1, 2, 2], TAXONOMY, source="s"))
    assert read_composition(path).counts[ID_OF[2]] == 2
    document = json.loads(path.read_text(encoding="utf-8"))
    document["rows"] = 4
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="counts sum to 3 but rows says 4"):
        read_composition(path)


def test_cli_decodes_through_the_label_encoder(tmp_path):
    encoder = LabelEncoder().fit([1, 2, 3])
    pandas.DataFrame(
        {"text": ["a", "b", "c", "d"], "label": encoder.transform([1, 3, 3, 2])}
    ).to_parquet(tmp_path / "t.parquet")
    joblib.dump(encoder, tmp_path / "enc.joblib")
    out = tmp_path / "procurement.json"
    assert (
        main(
            [
                "composition",
                "--parquet",
                str(tmp_path / "t.parquet"),
                "--label-encoder",
                str(tmp_path / "enc.joblib"),
                "--taxonomy",
                "profiles/example/taxonomy/v1.yaml",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    composition = read_composition(out)
    assert composition.counts[ID_OF[3]] == 2
    assert composition.rows == 4
    assert composition.source == str(tmp_path / "t.parquet")

from einvoice.corpus import LabeledExample, cap_per_category, prepare_examples


def test_the_build_path_prepares_before_it_caps():
    examples = [
        LabeledExample(description=f"articulo numero {n}", category="alimentos") for n in range(10)
    ]
    examples += [LabeledExample(description="varios", category="alimentos") for _ in range(10)]

    prepared, counts = prepare_examples(examples)
    capped = cap_per_category(prepared, 4, seed=0)

    assert counts.short == 10
    assert len(capped) == 4


def test_the_build_command_calls_them_in_that_order():
    import inspect

    from einvoice import cli

    source = inspect.getsource(cli.tier2_build_command)
    assert source.index("prepare_examples(") < source.index("cap_per_category(")


def test_the_evaluate_command_prepares_a_corpus_it_is_given():
    import inspect

    from einvoice import cli

    assert "prepare_examples(" in inspect.getsource(cli.tier2_evaluate_command)

import ast
import importlib
import inspect
import pkgutil
import sys
from pathlib import Path

import pytest

from einvoice import ports
from einvoice.adapters.memory import InMemoryWaker
from einvoice.cache import InMemoryCache
from einvoice.classifiers import ScriptedClassifier, StubClassifier
from einvoice.sinks import FileOutputSink
from einvoice.sources import FileDataSource

ROOT = Path(__file__).resolve().parents[2]


def test_in_memory_cache_satisfies_the_cache_port():
    assert isinstance(InMemoryCache(), ports.Cache)


def test_in_memory_waker_satisfies_the_waker_port():
    assert isinstance(InMemoryWaker(), ports.Waker)


@pytest.mark.parametrize(
    "classifier",
    [
        StubClassifier("n", "v", "v1", ["alimentos"]),
        ScriptedClassifier("n", "v", "v1", {}),
    ],
    ids=["stub", "scripted"],
)
def test_classifier_adapters_satisfy_the_classifier_port(classifier):
    assert isinstance(classifier, ports.Classifier)


def test_the_tier1_bundle_classifier_satisfies_the_classifier_port():
    pytest.importorskip("sklearn")
    from einvoice.tier1 import Tier1BundleClassifier

    for member in (
        "name",
        "version",
        "taxonomy_version",
        "supports_batching",
        "consumes_context_keys",
    ):
        assert isinstance(getattr(Tier1BundleClassifier, member), property), (
            f"{member} must be a property, matching every other Classifier"
        )
    assert callable(Tier1BundleClassifier.classify)
    assert callable(Tier1BundleClassifier.classify_batch)


def test_the_tier2_adapter_declares_its_capabilities_the_way_every_port_does():
    from einvoice.tier2 import Tier2IndexClassifier

    for member in (
        "name",
        "version",
        "taxonomy_version",
        "supports_batching",
        "consumes_context_keys",
    ):
        assert isinstance(getattr(Tier2IndexClassifier, member), property), (
            f"{member} must be a property, matching every other Classifier"
        )
    assert callable(Tier2IndexClassifier.classify)
    assert callable(Tier2IndexClassifier.classify_batch)


def test_the_tier3_adapter_declares_its_capabilities_the_way_every_port_does():
    from einvoice.tier3 import Tier3Classifier

    for member in (
        "name",
        "version",
        "taxonomy_version",
        "supports_batching",
        "consumes_context_keys",
    ):
        assert isinstance(getattr(Tier3Classifier, member), property), (
            f"{member} must be a property, matching every other Classifier"
        )
    assert callable(Tier3Classifier.classify)
    assert callable(Tier3Classifier.classify_batch)


def test_file_data_source_satisfies_the_data_source_port():
    assert isinstance(FileDataSource("unused.csv"), ports.DataSource)


def test_file_output_sink_satisfies_the_output_sink_port():
    assert isinstance(FileOutputSink("unused.csv"), ports.OutputSink)


def _port_modules():
    names = sorted(info.name for info in pkgutil.iter_modules(ports.__path__))
    return [ports, *(importlib.import_module(f"{ports.__name__}.{name}") for name in names)]


@pytest.mark.parametrize("module", _port_modules(), ids=lambda m: m.__name__)
def test_ports_module_declares_no_implementations(module):
    source = inspect.getsource(module)

    for forbidden in ("InMemoryCache", "StubClassifier", "FileDataSource", "FileOutputSink"):
        assert forbidden not in source


def _declared_members(port) -> list[str]:
    return sorted(name for name in vars(port) if not name.startswith("_") and name not in {"mro"})


ALL_PORTS = [
    ports.Cache,
    ports.Classifier,
    ports.DataSource,
    ports.OutputSink,
    ports.ItemStore,
    ports.ReferenceStore,
    ports.AuditLog,
    ports.CommandLog,
    ports.RetentionLog,
    ports.SpendStore,
    ports.LockService,
    ports.Waker,
    ports.MetricsStore,
]


def test_all_ports_lists_every_runtime_checkable_protocol_in_ports_module():
    declared = {
        name
        for module in _port_modules()
        for name, obj in vars(module).items()
        if inspect.isclass(obj)
        and getattr(obj, "_is_runtime_protocol", False)
        and obj.__module__ == module.__name__
    }
    assert declared, "no runtime-checkable protocol was found in einvoice.ports"
    named = {port.__name__ for port in ALL_PORTS}
    missing = declared - named
    assert not missing, (
        f"einvoice.ports declares protocols missing from ALL_PORTS: {sorted(missing)}"
    )


@pytest.mark.parametrize("port", ALL_PORTS, ids=lambda p: p.__name__)
def test_every_port_member_documents_its_contract(port):
    members = _declared_members(port)
    assert members, f"{port.__name__} declares no public members"

    undocumented = []
    for name in members:
        member = vars(port)[name]
        target = member.fget if isinstance(member, property) else member
        if not (getattr(target, "__doc__", None) or "").strip():
            undocumented.append(name)

    assert not undocumented, f"{port.__name__} has undocumented members: {undocumented}"


def test_an_object_missing_a_port_method_is_rejected():
    class NotACache:
        def lookup(self, key):
            return None

    assert not isinstance(NotACache(), ports.Cache)


def test_store_capabilities_documents_every_flag_and_its_degradation():
    import dataclasses

    fields = [f.name for f in dataclasses.fields(ports.StoreCapabilities)]
    assert fields, "StoreCapabilities declares no flags"

    source = inspect.getsource(ports.StoreCapabilities)
    for name in fields:
        assert name in source
    assert source.count("Degradation when absent") == len(fields)


def test_metrics_store_names_every_panel_the_report_renders():
    from einvoice.ports import MetricsStore

    for name in (
        "capabilities",
        "funnel",
        "states",
        "tier_escalation",
        "band_outcomes",
        "cache_admission",
        "backlog_trend",
    ):
        assert hasattr(MetricsStore, name), f"MetricsStore is missing {name}"


def test_metric_types_carry_no_io():
    tree = ast.parse((ROOT / "einvoice" / "metrics.py").read_text(encoding="utf-8"))

    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])

    assert "einvoice" not in imported, (
        "metrics.py imports from einvoice, so einvoice.ports importing it would carry an "
        f"implementation edge; found {sorted(imported)}"
    )
    outside_stdlib = imported - set(sys.stdlib_module_names)
    assert not outside_stdlib, f"metrics.py depends on {sorted(outside_stdlib)}"

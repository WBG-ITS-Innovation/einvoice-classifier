from einvoice.conformance.metrics.outcomes import MetricsOutcomesContract
from einvoice.conformance.metrics.runs import MetricsRunsContract
from einvoice.conformance.metrics.since import MetricsSinceContract
from einvoice.conformance.metrics.spend import MetricsSpendContract
from einvoice.conformance.metrics.windows import MetricsWindowsContract


class MetricsStoreContract(
    MetricsOutcomesContract,
    MetricsWindowsContract,
    MetricsRunsContract,
    MetricsSinceContract,
    MetricsSpendContract,
):
    pass


__all__ = ["MetricsStoreContract"]

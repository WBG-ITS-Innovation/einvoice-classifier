from einvoice.conformance.items.batches import ItemStoreBatchContract
from einvoice.conformance.items.claims import ItemStoreClaimsContract
from einvoice.conformance.items.output import ItemStoreOutputContract
from einvoice.conformance.items.purge import ItemStorePurgeContract
from einvoice.conformance.items.reapply import ItemStoreReapplyContract
from einvoice.conformance.items.results import ItemStoreResultsContract
from einvoice.conformance.items.review import ItemStoreReviewContract
from einvoice.conformance.items.tier3 import ItemStoreTier3Contract


class ItemStoreContract(
    ItemStoreClaimsContract,
    ItemStoreResultsContract,
    ItemStoreBatchContract,
    ItemStoreTier3Contract,
    ItemStorePurgeContract,
    ItemStoreOutputContract,
    ItemStoreReviewContract,
    ItemStoreReapplyContract,
):
    pass


__all__ = ["ItemStoreContract"]

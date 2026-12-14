"""Backend-independent deletion planning for a bounded checkpoint store.

Only a caller-confirmed durable manifest authorizes garbage collection. This
module never discovers or deletes arbitrary Drive files. A checkpoint bundle can
contain both current optimizer state and selected best weights: then one object
satisfies both references.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckpointObject:
    object_id: str
    namespace: str
    component: str
    generation: int
    sha256: str
    size: int
    verified: bool
    kind: str = 'checkpoint'


def deletion_plan(objects, *, namespace, component, generation, recovery, best,
                  manifest_verified, max_retained_bytes):
    """Return exact superseded object IDs; never touch other namespaces/reports.

    ``recovery`` and ``best`` are (object_id, sha256) pairs from the committed
    manifest. Verifying upload metadata alone is insufficient: the caller must
    verify the stored payload and commit/read back its manifest first.
    Unreferenced newer generations are left alone: they may belong to a writer.
    """
    if manifest_verified is not True:
        raise ValueError('No pruning before manifest durability verification')
    if not namespace or not component or type(generation) is not int or generation < 0:
        raise ValueError('Explicit managed namespace, component and generation required')
    if type(max_retained_bytes) is not int or max_retained_bytes < 1:
        raise ValueError('An explicit positive storage cap is required')
    objects = list(objects)
    if len({o.object_id for o in objects}) != len(objects):
        raise ValueError('Ambiguous object identities')
    scoped = {o.object_id: o for o in objects if o.namespace == namespace
              and o.component == component and o.kind == 'checkpoint'}
    keep = set()
    for object_id, sha256 in (recovery, best):
        item = scoped.get(object_id)
        if (item is None or item.verified is not True or item.sha256 != sha256
                or len(sha256) != 64 or any(c not in '0123456789abcdef' for c in sha256)
                or type(item.size) is not int or item.size < 1
                or item.generation > generation):
            raise ValueError('Protected checkpoint is missing, unverified or incompatible')
        keep.add(object_id)
    if scoped[recovery[0]].generation != generation:
        raise ValueError('Recovery must identify the newly committed generation')
    if sum(scoped[k].size for k in keep) > max_retained_bytes:
        raise ValueError('Protected checkpoints exceed storage cap; stop, do not delete the only recovery')
    return sorted(o.object_id for o in scoped.values()
                  if o.object_id not in keep and 0 <= o.generation < generation)


def require_capacity(*, retained_bytes, incoming_bytes, cap_bytes):
    """Budget for old+incoming payloads before transfer; no unsafe pre-upload prune."""
    values = (retained_bytes, incoming_bytes, cap_bytes)
    if any(type(v) is not int or v < 0 for v in values) or cap_bytes == 0:
        raise ValueError('Invalid capacity accounting')
    if retained_bytes + incoming_bytes > cap_bytes:
        raise ValueError('Checkpoint transfer would exceed cap; pause before writing')

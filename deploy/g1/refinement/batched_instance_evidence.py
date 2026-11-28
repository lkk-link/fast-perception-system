"""Opt-in single evidence write after the original instance association loop."""

import inspect
from textwrap import dedent
from types import MethodType


_REPLACEMENTS = (
    ('    written_keys, written_ids, rescaled_keys = [], [], []\n',
     '    written_rows, written_ids = [], []\n'),
    ('''            chosen = item['selected']; ids = torch.full((len(chosen),), identifier, dtype=torch.int64, device=self.device)
            rescaled = self._write(slots[chosen], ids)
            written_keys.append(keys[chosen]); written_ids.append(ids); rescaled_keys.append(keys[chosen][rescaled])
''', '''            chosen = item['selected']
            written_rows.append(chosen)
            written_ids.append(torch.full((len(chosen),), identifier, dtype=torch.int64, device=self.device))
'''),
    ('''    # Bound proposal memory by objects, retaining only the immediately preceding attempt.
''', '''    # Local masks partition unique projection slots. The association loop does not read
    # support since the initial clear, so disjoint writes can commit in one call.
    written = torch.cat(written_rows) if written_rows else slots[:0]
    ids = torch.cat(written_ids) if written_ids else slots[:0]
    rescaled = self._write(slots[written], ids) if len(written) else None
    # Bound proposal memory by objects, retaining only the immediately preceding attempt.
'''),
    ('''        updated_voxels=sum(len(x) for x in written_keys))
    if audit:
        assigned = torch.cat(written_keys) if written_keys else keys[:0]
        ids = torch.cat(written_ids) if written_ids else torch.empty(0, dtype=torch.int64, device=self.device)
''', '''        updated_voxels=len(written))
    if audit:
        assigned = keys[written] if len(written) else keys[:0]
'''),
    ('''renormalized_voxel_indices=(torch.cat(rescaled_keys)
                if rescaled_keys else keys[:0]).clone())
''', '''renormalized_voxel_indices=(assigned[rescaled]
                if rescaled is not None else keys[:0]).clone())
'''),
)


def install(instances):
    """Batch writes for one OnlineInstances object without replacing shared source."""
    original = inspect.unwrap(type(instances).update)
    source = dedent(inspect.getsource(original))
    for before, after in _REPLACEMENTS:
        if source.count(before) != 1:
            raise RuntimeError('Unexpected OnlineInstances.update evidence-write implementation')
        source = source.replace(before, after)
    declarations = {}
    exec(compile(source, inspect.getsourcefile(original), 'exec'), vars(inspect.getmodule(original)), declarations)
    instances.update = MethodType(declarations['update'], instances)

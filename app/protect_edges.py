"""Optional N8-P. Keep measured IDs and N5 attachments, disallow additional
ID extrapolation on chair and bookshelf surfaces. Direct semantics are unaffected.
The mask is computed before completion; no previously assigned ID is removed.
"""
def protect(was_empty, semantic_channel, output_id):
    hold = was_empty & ((semantic_channel == 4) | (semantic_channel == 9))
    if hasattr(output_id, 'masked_fill_'):
        output_id.masked_fill_(hold, 0)
    else:
        output_id[hold] = 0

"""Encode a generated final public frame without re-encoding its whole prefix.

The frozen codec uses the first record for its coordinate origin and the previous
record for dt and pedestrian held request. It has no other cross-record state.
Keep those dependencies and call that codec unchanged. This helper is for a
single final frame, never a replacement for encoding an observed history.
"""
from .course_history_tensor_v1 import encode
from .course_observed_future_v1 import slice_ticks


def encode_last(capsule):
    records = capsule['records']
    if len(records) > 3:
        capsule = dict(capsule, records=[records[0], records[-2], records[-1]])
    arrays = encode(capsule)
    n = len(arrays['time_s'])
    return slice_ticks(arrays, n-1, n)

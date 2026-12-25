import pytest

from scripts.analyze_decode import decode_steps


def event(name, ts, duration, correlation, stream=7):
    args = dict(stream=stream, device=0, grid=[18992, 1, 1], block=[128, 1, 1], correlation=correlation)
    return dict(name=name, ts=ts, dur=duration, cat="kernel", args=args)


def trace():
    # Kernel and API time origins deliberately differ. Two kernels share one submission.
    head = "void gemv2T_kernel_val"
    gpu = [event(head, 0, 10, 1), event("a", 13, 7, 2), event("b", 16, 2, 2), event(head, 25, 4, 3)]
    cpu = [dict(name="cudaLaunchKernel", ts=1000 + i, cat="cuda_runtime", args=dict(correlation=i))
           for i in range(1, 4)]
    return gpu + cpu


def test_gap_uses_union_and_distinct_api_correlations():
    row, = decode_steps(trace(), 2, None, False)
    assert row["busy_us"] == 11 and row["gap_us"] == 8 and row["overlap_us"] == 2
    assert row["kernels"] == 3 and row["launches"] == 2


def test_gap_rejects_missing_heads_projections_and_other_streams():
    with pytest.raises(ValueError, match="lm_head"):
        list(decode_steps(trace(), 3, None, False))
    with pytest.raises(ValueError, match="projection"):
        list(decode_steps(trace(), 2, "_gemv", False))
    events = trace()
    events[1]["args"]["stream"] = 2
    with pytest.raises(ValueError, match="streams"):
        list(decode_steps(events, 2, None, False))

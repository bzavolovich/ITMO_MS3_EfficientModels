"""Only imported on the Linux GPU host."""

import torch
import triton
import triton.language as tl


@triton.jit
def _add(x, y, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    a = tl.load(x + i, mask=valid, other=0.0).to(tl.float32)
    b = tl.load(y + i, mask=valid, other=0.0).to(tl.float32)
    tl.store(out + i, a + b, mask=valid)


def check():
    # The last partial block checks that masking works too.
    n, block = 1025, 256
    x = (torch.arange(n, device="cuda") % 31).bfloat16()
    y = torch.full_like(x, 0.5)
    out = torch.full_like(x, float("nan"))
    _add[(triton.cdiv(n, block),)](x, y, out, n, BLOCK=block)
    torch.cuda.synchronize()
    reference = x + y
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    return {
        "elements": n,
        "block": block,
        "dtype": str(out.dtype),
        "max_abs_error": (out - reference).abs().max().item(),
    }

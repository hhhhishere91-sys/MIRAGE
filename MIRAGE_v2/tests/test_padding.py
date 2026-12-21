"""P0 regression: padding count/position must not affect KL, entropy, loss or gradients."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dppo_train import masked_kl_entropy


def case(n_pad_left, n_pad_right, total):
    g = 36
    torch.manual_seed(0)
    valid_cur = torch.randn(1, 3, g)
    valid_ref = torch.randn(1, 3, g)
    cur = torch.randn(1, total, g)
    ref = torch.randn(1, total, g)
    mask = torch.zeros(1, total, dtype=torch.bool)
    start = n_pad_left
    cur[:, start:start + 3] = valid_cur
    ref[:, start:start + 3] = valid_ref
    mask[:, start:start + 3] = True
    cur.requires_grad_()
    kl, entropy, ntok = masked_kl_entropy(torch.log_softmax(cur, -1),
                                           torch.log_softmax(ref, -1), mask)
    loss = kl + 0.25 * entropy / ntok
    loss.backward()
    return kl, entropy, ntok, loss, cur.grad, mask


def main():
    # same three valid actions; 5 padding positions vs 7, on opposite sides
    k1, e1, n1, l1, g1, m1 = case(0, 5, 8)
    k2, e2, n2, l2, g2, m2 = case(5, 2, 10)
    assert int(n1) == int(n2) == 3
    torch.testing.assert_close(k1, k2, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(e1, e2, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(l1, l2, atol=1e-7, rtol=1e-7)
    # gradients at the three valid actions match; padding receives exactly zero
    torch.testing.assert_close(g1[0, :3], g2[0, 5:8], atol=1e-7, rtol=1e-7)
    assert torch.count_nonzero(g1[0, 3:]) == 0
    assert torch.count_nonzero(g2[0, :5]) == 0
    assert torch.count_nonzero(g2[0, 8:]) == 0
    print("PASS: padding count/position do not change KL, entropy, loss or valid-token gradients")


if __name__ == "__main__":
    main()

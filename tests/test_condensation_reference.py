"""Optional cross-check against object-condensation 1.1.0's PyTorch backend."""

import unittest

import torch

from clas12_benchmarks.condensation import event_loss

try:
    from object_condensation.pytorch.losses import condensation_loss
except ImportError:
    condensation_loss = None


@unittest.skipIf(condensation_loss is None, "requires the published object-condensation wheel")
class ReferenceParity(unittest.TestCase):
    def test_values_and_derivatives_with_reference_normalizations_converted(self):
        y = torch.tensor([0, 0, 0, 12, 12, -1, -1, -1, -1])
        torch.manual_seed(81)
        output = (torch.randn(len(y), 4, dtype=torch.float64) / 4).requires_grad_()
        kwargs = {"beta": output[:, -1].sigmoid(), "x": output[:, :3], "noise_threshold": -1, "q_min": 0.5}
        complete = condensation_loss(object_id=y, **kwargs)
        va = vr = output.sum() * 0
        for label in (0, 12):
            member = y == label
            single = condensation_loss(object_id=torch.where(member, label, -1), **kwargs)
            # The reference uses a separate denominator per object and potential.
            # Reassemble Eq. 6 from its single-CP means, including its denominator epsilon.
            va = va + single["attractive"] * (int(member.sum()) + 1e-9) / len(y)
            vr = vr + single["repulsive"] * (int((~member).sum()) + 1e-9) / len(y)
        expected = torch.stack((va, vr, complete["coward"], complete["noise"]))
        actual = event_loss(output, y, 3)[:4]
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), output)[0],
            torch.autograd.grad(expected.sum(), output)[0],
            atol=1e-10,
            rtol=1e-10,
        )

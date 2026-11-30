import math
import unittest

import numpy as np
import torch

from clas12_benchmarks.condensation import Cuts, GravNetOC, batch_loss, event_loss, reconstruct
from clas12_benchmarks.oc_data import check_release


class CondensationTests(unittest.TestCase):
    def test_full_equation_and_gradient_oracle(self):
        # Independent scalar Eq. 6, unequal sizes, noncompact/zero IDs and background.
        torch.manual_seed(7)
        out = (torch.randn(9, 3, dtype=torch.float64) * 0.3).requires_grad_()
        ids = torch.tensor([0, 0, 0, 0, 11, 11, -1, -1, -1])
        actual = event_loss(out, ids, 2)
        beta = torch.sigmoid(out[:, 2])
        charge = beta.atanh().square() + 0.5
        expected = [out.sum() * 0 for _ in range(5)]
        for label in (0, 11):
            members = [j for j in range(len(ids)) if ids[j] == label]
            a = max(members, key=lambda j: beta[j].detach().item())
            expected[2] = expected[2] + (1 - beta[a]) / 2
            for j in range(len(ids)):
                d = (out[a, :2] - out[j, :2]).norm()
                w = charge[j] * charge[a] / len(ids)
                if j in members:
                    expected[0] = expected[0] + w * d.square()
                else:
                    expected[1] = expected[1] + w * (1 - d).relu()
        expected[3] = beta[-3:].mean()
        oracle = torch.stack(expected)
        torch.testing.assert_close(actual, oracle)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), out)[0], torch.autograd.grad(oracle.sum(), out)[0]
        )

    def test_isolated_and_all_background_extremes(self):
        o = torch.tensor([[0.0, 0.0, 150.0], [1.0, 0.0, -150.0]], requires_grad=True)
        terms = event_loss(o, torch.tensor([0, 0]), 2)
        self.assertGreater(terms[0].item(), 0)
        self.assertEqual(terms[1].item(), 0)
        terms.sum().backward()
        self.assertTrue(torch.isfinite(o.grad).all())
        all_bg = event_loss(o.detach(), torch.tensor([-1, -1]), 2)
        torch.testing.assert_close(all_bg, torch.tensor([0.0, 0.0, 0.0, 0.5, 0.0]))
        self.assertTrue((event_loss(o[:0], torch.tensor([], dtype=torch.long), 2) == 0).all())

    def test_repulsion_and_background_occupancy(self):
        x = torch.zeros(102, 3, requires_grad=True)
        with torch.no_grad():
            x[2:, 0] = 0.2
        y = torch.tensor([0, 0] + [-1] * 100)
        t = event_loss(x, y, 2)
        grad = torch.autograd.grad(t[1], x)[0]
        self.assertLess(grad[2, 0].item(), 0)
        self.assertLess(t[1].item(), (math.atanh(0.5) ** 2 + 0.5) ** 2)
        self.assertEqual(t[3].item(), 0.5)

    def test_overlap_duplicates_and_background(self):
        x = np.array([[0], [0.1], [0.2], [0.55], [0.9], [1.0], [1.1], [3.0]])
        b = np.array([0.98, 0.97, 0.2, 0.2, 0.95, 0.3, 0.3, 0.999])
        pred, seeds = reconstruct(x, b, Cuts(0.8, 0.6, min_size=3))
        np.testing.assert_array_equal(pred, [0, 0, 0, 0, 1, 1, 1, -1])
        self.assertEqual(seeds, [0, 4])
        pred, seeds = reconstruct(x, b * 0, Cuts())
        self.assertEqual(seeds, [])
        self.assertTrue((pred == -1).all())
        keep = np.array([1, 1, 1, 0, 1, 1, 1, 0])
        self.assertEqual(reconstruct(x, b, Cuts(0.8, 0.6, 0.5, 3), keep)[0][3], -1)

    def test_event_isolation_and_padding(self):
        torch.manual_seed(27)
        net = GravNetOC({"width": 12, "layers": 2, "neighbors": 4, "propagate": 4}, 2, True)
        x = torch.randn(2, 9, 4, requires_grad=True)
        mask = torch.arange(9)[None, :] < torch.tensor([[6], [9]])
        y = torch.tensor([[0] * 4 + [-1] * 5, [0] * 5 + [3] * 4])
        out = net(x, mask)
        separate = []
        for i, n in enumerate([6, 9]):
            single = net(x[i : i + 1, :n], mask[i : i + 1, :n])[0]
            torch.testing.assert_close(out[i, :n], single)
            separate.append(event_loss(single, y[i, :n], 2, 0.5))
        torch.testing.assert_close(batch_loss(out, mask, y, 2, 0.5), torch.stack(separate).mean(0))
        grad = torch.autograd.grad(separate[0].sum(), x)[0]
        self.assertEqual(grad[1].abs().sum().item(), 0)
        self.assertEqual(grad[0, 6:].abs().sum().item(), 0)

    def test_empty_batch_backpropagates_and_undersized_seeds_release_hits(self):
        model = GravNetOC({"width": 8, "layers": 1, "neighbors": 2})
        mask = torch.empty(2, 0, dtype=torch.bool)
        out = model(torch.empty(2, 0, 4), mask)
        self.assertEqual(out.shape, (2, 0, 4))
        batch_loss(out, mask, torch.empty(2, 0, dtype=torch.long), 3, 0.5).sum().backward()
        x = np.array([[0.0], [0.45], [0.65], [0.8]])
        beta = np.array([0.99, 0.9, 0.1, 0.1])
        labels, seeds = reconstruct(x, beta, Cuts(0.5, 0.5, min_size=3))
        np.testing.assert_array_equal(labels, [0, 0, 0, 0])
        self.assertEqual(seeds, [1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_loss_and_decoder_inputs_match_cpu(self):
        torch.manual_seed(14)
        torch.set_float32_matmul_precision("highest")
        model = GravNetOC({"width": 16, "layers": 2, "neighbors": 4}, 3, True)
        x = torch.randn(2, 11, 4)
        mask = torch.arange(11)[None, :] < torch.tensor([[7], [11]])
        labels = torch.tensor([[0] * 4 + [-1] * 7, [-1] * 11])
        cpu_out = model(x, mask)
        gold = batch_loss(cpu_out, mask, labels, 3, 0.5)
        gpu_out = model.cuda()(x.cuda(), mask.cuda())
        gpu_loss = batch_loss(gpu_out, mask.cuda(), labels.cuda(), 3, 0.5)
        torch.testing.assert_close(cpu_out, gpu_out.cpu(), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(gold, gpu_loss.cpu(), atol=2e-5, rtol=2e-5)
        gpu_loss.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_measured_only_inference_accepts_empty_and_single_cluster(self):
        from clas12_benchmarks.oc_study import predict_clusters

        model = GravNetOC({"width": 8, "layers": 1, "neighbors": 2}, auxiliary=True)
        scales = {"eta": 2.0, "radius": 22.0}
        for xyz in (np.empty((0, 3)), np.array([[12.0, 0.0, 3.0]])):
            labels, seeds = predict_clusters(model, xyz, scales, Cuts())
            np.testing.assert_array_equal(labels, np.full(len(xyz), -1))
            self.assertEqual(seeds, [])

    def test_validation_calibration_rejects_other_roles(self):
        from clas12_benchmarks.oc_evaluation import calibrate

        for role in ("train", "test"):
            with self.assertRaisesRegex(ValueError, "validation"):
                calibrate([], {}, True, role)

    def test_wrong_release_rejected(self):
        with self.assertRaisesRegex(ValueError, "November 18"):
            check_release(
                {
                    "format": "cvt-clusters-h5-v1",
                    "plan_id": "older",
                    "fingerprints": {"manifest.json": "wrong"},
                }
            )

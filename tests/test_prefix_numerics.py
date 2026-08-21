import unittest

import torch


def compare_teacher_forced_logits(
    reference, candidate, *, same_batch_shape, state_errors=()
):
    if state_errors:
        raise AssertionError("; ".join(state_errors))
    if reference.shape != candidate.shape:
        raise AssertionError("logit shapes differ")
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise AssertionError("logits contain NaN or Inf")
    if same_batch_shape:
        if not torch.equal(reference, candidate):
            raise AssertionError("same-shape logits differ")
        return {"classification": "exact", "argmax_flips": 0}

    reference = reference.float()
    candidate = candidate.float()
    delta = candidate - reference
    reference_top2 = reference.topk(2, dim=-1)
    candidate_top2 = candidate.topk(2, dim=-1)
    reference_margin = reference_top2.values[:, 0] - reference_top2.values[:, 1]
    candidate_margin = candidate_top2.values[:, 0] - candidate_top2.values[:, 1]
    flips = reference_top2.indices[:, 0] != candidate_top2.indices[:, 0]
    high_margin_flips = flips & (
        (reference_margin > 0.25) | (candidate_margin > 0.25)
    )
    if high_margin_flips.any():
        raise AssertionError("high-margin argmax changed across batch shapes")

    return {
        "classification": "numerical_ambiguity" if flips.any() else "equivalent",
        "argmax_flips": int(flips.sum()),
        "max_abs": float(delta.abs().max()),
        "rms": float(delta.square().mean().sqrt()),
        "mean_abs": float(delta.abs().mean()),
        "reference_margin": reference_margin.tolist(),
        "candidate_margin": candidate_margin.tolist(),
        "reference_top10": reference.topk(min(10, reference.shape[-1]), dim=-1).indices.tolist(),
        "candidate_top10": candidate.topk(min(10, candidate.shape[-1]), dim=-1).indices.tolist(),
    }


class PrefixNumericsTests(unittest.TestCase):
    def test_same_batch_shape_requires_exact_logits(self):
        logits = torch.tensor([[2.0, 1.0]])
        self.assertEqual(
            compare_teacher_forced_logits(
                logits, logits.clone(), same_batch_shape=True
            )["classification"],
            "exact",
        )
        with self.assertRaisesRegex(AssertionError, "same-shape"):
            compare_teacher_forced_logits(
                logits, logits + 0.01, same_batch_shape=True
            )

    def test_cross_batch_shape_accepts_only_low_margin_argmax_ambiguity(self):
        reference = torch.tensor([[1.0, 0.9, 0.0]])
        candidate = torch.tensor([[0.9, 1.0, 0.0]])
        result = compare_teacher_forced_logits(
            reference, candidate, same_batch_shape=False
        )
        self.assertEqual(result["classification"], "numerical_ambiguity")
        self.assertEqual(result["argmax_flips"], 1)

        with self.assertRaisesRegex(AssertionError, "high-margin"):
            compare_teacher_forced_logits(
                torch.tensor([[2.0, 0.0]]),
                torch.tensor([[0.0, 2.0]]),
                same_batch_shape=False,
            )

    def test_nonfinite_logits_and_state_errors_always_fail(self):
        with self.assertRaisesRegex(AssertionError, "NaN or Inf"):
            compare_teacher_forced_logits(
                torch.tensor([[1.0, 0.0]]),
                torch.tensor([[float("nan"), 0.0]]),
                same_batch_shape=False,
            )
        with self.assertRaisesRegex(AssertionError, "slot mapping"):
            compare_teacher_forced_logits(
                torch.tensor([[1.0, 0.0]]),
                torch.tensor([[1.0, 0.0]]),
                same_batch_shape=False,
                state_errors=("slot mapping changed",),
            )


if __name__ == "__main__":
    unittest.main()

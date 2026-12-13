"""Agreement-weighted similarity term (loss.pair_weighting)."""

import dataclasses

import pytest
import torch
import torch.nn.functional as F

from turkish_distill.config import ExperimentConfig, LossConfig, TeacherConfig, TrainConfig, validate
from turkish_distill.grad_conflict import build_term_specs
from turkish_distill.losses import MultiTeacherLoss, offdiag_similarities, pair_agreement_weights, similarity_loss

N = 12


def teachers(n=3):
    return [TeacherConfig(name=c, hf_id=c, dim=8) for c in "abc"[:n]]


def vectors(seed, dim=8):
    return torch.randn(N, dim, generator=torch.Generator().manual_seed(seed))


def offdiag(matrix):
    return matrix[~torch.eye(N, dtype=torch.bool)]


def run(cfg, targets, pooled, names=3, step_teachers=None):
    ts = step_teachers or teachers(names)
    return MultiTeacherLoss(cfg, ts, seed=0)(pooled, {t.name: targets[t.name] for t in ts}, targets)


def test_weights_are_symmetric_mean_one_and_have_no_diagonal():
    targets = {c: vectors(i) for i, c in enumerate("abc")}
    for mode in ("agree", "disagree"):
        w, _ = pair_agreement_weights(targets, dict.fromkeys("abc", 1.0), mode, 0.5)
        assert torch.equal(w, w.T) and float(w.diagonal().abs().sum()) == 0.0
        assert float(offdiag(w).mean()) == pytest.approx(1.0, abs=1e-5) and float(offdiag(w).min()) > 0.0


def test_agree_and_disagree_order_the_pairs_by_disagreement():
    targets = {c: vectors(i) for i, c in enumerate("abc")}
    iu = torch.triu_indices(N, N, offset=1)
    for mode, sign in (("agree", -1.0), ("disagree", 1.0)):
        w, d = pair_agreement_weights(targets, dict.fromkeys("abc", 1.0), mode, 0.5)
        assert torch.equal(torch.argsort(w[iu[0], iu[1]]), torch.argsort(sign * d))


def test_disagreement_is_relative_and_ignores_each_teachers_offset_and_scale():
    a, b = vectors(0), vectors(1)
    w, d = pair_agreement_weights({"a": a, "b": b}, {"a": 1.0, "b": 1.0}, "agree", 0.5)
    za, zb = (offdiag_similarities(v) for v in (a, b))
    za, zb = ((z - z.mean()) / z.std(unbiased=False) for z in (za, zb))
    expected = (za - zb).abs() / 2 / torch.sqrt(1 + ((za + zb) / 2) ** 2)
    assert torch.allclose(d, expected, atol=1e-4)
    # a teacher whose space is shifted by a common direction keeps its pattern: cosines become c * x + const
    unit = F.normalize(a, dim=-1)
    shifted = torch.cat([unit, torch.full((N, 1), 2.0)], dim=-1)
    _, d2 = pair_agreement_weights({"a": shifted, "b": b}, {"a": 1.0, "b": 1.0}, "agree", 0.5)
    assert torch.allclose(d, d2, atol=1e-3)


def test_identical_teachers_and_very_high_temperature_give_the_plain_loss():
    student = vectors(9)
    same = {c: vectors(0) for c in "abc"}
    plain = similarity_loss(student, same["a"])
    w, d = pair_agreement_weights(same, dict.fromkeys("abc", 1.0), "agree", 0.5)
    assert float(d.abs().max()) < 1e-3
    assert float(similarity_loss(student, same["a"], pair_weights=w)) == pytest.approx(float(plain), rel=1e-3)
    other = {c: vectors(i) for i, c in enumerate("abc")}
    flat, _ = pair_agreement_weights(other, dict.fromkeys("abc", 1.0), "agree", 1e6)
    assert float(similarity_loss(student, other["b"], pair_weights=flat)) == pytest.approx(
        float(similarity_loss(student, other["b"])), rel=1e-4
    )


def test_the_optimum_of_a_pair_stays_the_weighted_mean_of_the_teachers():
    targets = {c: F.normalize(vectors(i), dim=-1) for i, c in enumerate("abc")}
    weights = {"a": 1.0, "b": 2.0, "c": 0.5}
    w, _ = pair_agreement_weights(targets, weights, "agree", 0.25)
    grams = {c: v @ v.T for c, v in targets.items()}
    total = sum(weights.values())
    mean = sum(weights[c] * grams[c] for c in grams) / total
    s = mean.clone().requires_grad_(True)
    (sum(weights[c] / total * (w * (s - grams[c]).pow(2)).mean() for c in grams)).backward()
    assert float(s.grad.abs().max()) < 1e-7


def test_loss_applies_one_weight_matrix_to_every_teacher_and_only_to_the_similarity_term():
    targets = {c: vectors(i) for i, c in enumerate("abc")}
    pooled = vectors(9).requires_grad_(True)
    base = LossConfig(cosine_weight=0.0, resim_weight=0.0)
    cfg = dataclasses.replace(base, pair_weighting="agree")
    total, logs = run(cfg, targets, pooled)
    w, _ = pair_agreement_weights(targets, dict.fromkeys("abc", 1.0), "agree", 0.5)
    expected = sum(200.0 / 3 * similarity_loss(pooled, targets[c], pair_weights=w) for c in "abc")
    assert float(total) == pytest.approx(float(expected), rel=1e-5)
    assert 0.0 < logs["pair/effective_share"] <= 1.0 and logs["pair/disagreement"] > 0.0
    total.backward()
    assert torch.isfinite(pooled.grad).all() and float(pooled.grad.abs().sum()) > 0.0
    # the other terms are the same with and without the option
    rest = LossConfig(sim_weight=0.0, resim_num_samples=32)
    assert float(run(rest, targets, pooled)[0]) == float(
        run(dataclasses.replace(rest, pair_weighting="agree"), targets, pooled)[0]
    )


def test_off_by_default_and_a_silent_teacher_does_not_vote():
    targets = {c: vectors(i) for i, c in enumerate("abc")}
    pooled = vectors(9)
    _, logs = run(LossConfig(resim_num_samples=32), targets, pooled)
    assert not any(k.startswith("pair/") for k in logs)
    cfg = LossConfig(cosine_weight=0.0, resim_weight=0.0, pair_weighting="agree")
    ts = teachers(3)
    ts[2] = dataclasses.replace(ts[2], weight=0.0)
    two = {c: targets[c] for c in "ab"}
    assert float(run(cfg, targets, pooled, step_teachers=ts)[0]) == pytest.approx(
        float(run(cfg, two, pooled, names=2)[0]), rel=1e-6
    )


def test_the_gradient_probe_still_splits_the_loss_into_terms():
    targets = {c: vectors(i) for i, c in enumerate("abc")}
    pooled = vectors(9)
    cfg = LossConfig(resim_weight=0.0, pair_weighting="agree")
    ts = teachers(3)
    parts = sum(
        float(MultiTeacherLoss(s.loss, list(s.teachers), seed=0)(pooled, targets, targets)[0])
        for s in build_term_specs(cfg, ts)
    )
    assert parts == pytest.approx(float(run(cfg, targets, pooled)[0]), rel=1e-5)


def make_cfg(n=3, train=None, **loss):
    return ExperimentConfig(
        name="x", output_dir="o", teachers=teachers(n), loss=LossConfig(**loss), train=train or TrainConfig()
    )


def test_validation_and_fingerprint():
    validate(make_cfg(pair_weighting="agree"))
    validate(make_cfg(n=2, pair_weighting="disagree"))
    for bad in (
        dict(pair_weighting="other"),
        dict(pair_weighting="agree", pair_weight_temperature=0.0),
        dict(pair_weighting="agree", gram_standardize=True),
        dict(pair_weighting="agree", sim_row_centered=True),
        dict(pair_weighting="agree", relation_mode="shared"),
        dict(n=1, pair_weighting="agree"),
        dict(pair_weighting="agree", train=TrainConfig(teacher_sampling="one")),
    ):
        with pytest.raises(ValueError):
            validate(make_cfg(**bad))
    assert make_cfg().fingerprint() != make_cfg(pair_weighting="agree").fingerprint()

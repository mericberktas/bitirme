"""Distillation losses.

The cosine loss compares a per-teacher projection of the student embedding with
the teacher vector, so teachers of different dimensions are supported. The
similarity and relative-similarity losses (Jasper & Stella, arXiv 2412.19048)
operate on in-batch similarity matrices, so they are independent of the
teacher dimension. They use the shared student embedding directly, which makes
the student geometry a consensus of all teachers.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LossConfig, TeacherConfig, teacher_loss_scale, teacher_weight


def cosine_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - cos(pred, target) of every row (shape (batch,))."""
    pred = F.normalize(pred.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    return 1.0 - (pred * target).sum(dim=-1)


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - cos(pred, target), averaged over the batch."""
    return cosine_per_sample(pred, target).mean()


def offdiag_similarities(vectors: torch.Tensor) -> torch.Tensor:
    """Cosine similarities of all distinct pairs in a batch (upper triangle, row-major order)."""
    v = F.normalize(vectors.float(), dim=-1)
    n = v.shape[0]
    iu = torch.triu_indices(n, n, offset=1, device=v.device)
    return (v @ v.T)[iu[0], iu[1]]


def zscore(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean 0 and (population) std 1; the MSE of two z-scored vectors is 2 * (1 - Pearson correlation)."""
    centred = values - values.mean()
    return centred / (centred.pow(2).mean().sqrt() + eps)


def standardized_teacher_pairs(
    teacher: torch.Tensor, ref_mean: float, ref_std: float
) -> torch.Tensor:
    """The teacher's pairwise cosines, standardised and re-scaled to a fixed reference mean and std.

    The pattern of which pairs are more similar than others is the teacher's; the offset and spread are the
    reference's, so a teacher whose vectors sit in a narrow cone (mE5) asks the student for the same absolute
    geometry as a spread-out one (BGE-M3: mean 0.29, std 0.07).
    """
    return ref_mean + ref_std * zscore(offdiag_similarities(teacher))


def row_centered_mse(student_sims: torch.Tensor, teacher_sims: torch.Tensor) -> torch.Tensor:
    """Squared error of two n x n similarity matrices after every row of their difference has lost its own mean.

    Only the off-diagonal entries count (a text's similarity to itself is 1 for both). A row may be shifted by any
    constant without changing the loss: only the pattern of which texts are closer than which is matched, not the
    distance to all of them at once. Divided by n * n so that, for differences whose rows have mean zero, it equals
    `F.mse_loss` of the full matrices (the diagonal adds zero there) and `sim_weight` keeps its meaning.
    """
    n = student_sims.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=student_sims.device)
    diff = (student_sims - teacher_sims).masked_fill(~off, 0.0)
    centred = (diff - diff.sum(dim=1, keepdim=True) / (n - 1)).masked_fill(~off, 0.0)
    return centred.pow(2).sum() / (n * n)


def pair_agreement_weights(
    targets: dict[str, torch.Tensor], weights: dict[str, float], mode: str, temperature: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight of every text pair from how far the teachers agree on it: (n x n weights, relative disagreement vector).

    Each teacher's off-diagonal cosines are z-scored (their offsets and spreads differ), the disagreement of a pair is
    the weighted std of its z-scores over the teachers divided by sqrt(1 + mean^2), and the weight is
    exp(-disagreement / temperature) ("agree") or exp(+...) ("disagree"), scaled to mean 1 over the pairs. The matrix is
    symmetric with a zero diagonal and carries no gradient (it depends on the cached teacher vectors only).
    """
    if mode not in ("agree", "disagree"):
        raise ValueError(f"mode must be 'agree' or 'disagree', got {mode!r}")
    if len(targets) < 2:
        raise ValueError("pair weights need at least two teachers")
    with torch.no_grad():
        z = torch.stack([zscore(offdiag_similarities(v)) for v in targets.values()])  # (teachers, pairs)
        w = torch.tensor([weights[name] for name in targets], device=z.device, dtype=z.dtype)
        w = (w / w.sum())[:, None]
        mean = (w * z).sum(dim=0)
        spread = (w * (z - mean).pow(2)).sum(dim=0).sqrt()
        disagreement = spread / (1.0 + mean.pow(2)).sqrt()
        sign = -1.0 if mode == "agree" else 1.0
        logits = sign * disagreement / temperature
        pair = torch.exp(logits - logits.max())
        pair = pair / pair.mean()
        n = next(iter(targets.values())).shape[0]
        iu = torch.triu_indices(n, n, offset=1, device=z.device)
        matrix = torch.zeros(n, n, device=z.device, dtype=z.dtype)
        matrix[iu[0], iu[1]] = pair
        return matrix + matrix.T, disagreement


def similarity_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    standardize: bool = False,
    ref_mean: float = 0.30,
    ref_std: float = 0.07,
    row_centered: bool = False,
    pair_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MSE between the in-batch cosine-similarity matrices of student and teacher.

    With `standardize` (method b) only the TEACHER side is standardised and re-scaled to (`ref_mean`, `ref_std`);
    the student's own cosines stay as they are. Standardising the student too (Pearson matching) leaves its offset
    and scale free, and a student that is free to stay in a narrow cone did (mE5: 52.85 against 58.46).
    `pair_weights` (n x n, mean 1 off the diagonal, see `pair_agreement_weights`) multiplies the squared errors.
    """
    if pair_weights is not None and (row_centered or standardize):
        raise ValueError("pair_weights cannot be combined with row_centered or standardize")
    if row_centered and standardize:
        raise ValueError("row_centered and standardize cannot be combined")
    if standardize:
        return F.mse_loss(offdiag_similarities(student), standardized_teacher_pairs(teacher, ref_mean, ref_std))
    s = F.normalize(student.float(), dim=-1)
    t = F.normalize(teacher.float(), dim=-1)
    if row_centered:
        return row_centered_mse(s @ s.T, t @ t.T)
    if pair_weights is not None:
        return (pair_weights * (s @ s.T - t @ t.T).pow(2)).mean()
    return F.mse_loss(s @ s.T, t @ t.T)


def ranking_hinge(
    student_pairs: torch.Tensor,
    teacher_pairs: torch.Tensor,
    margin: float,
    num_samples: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Pair-of-pairs hinge on similarity vectors (one entry per text pair); only the teacher's order is used.

    `num_samples` 0: every pair of pairs once, as Jasper's code does (get_score_diff over the upper triangle; ties in
    the teacher count as "b first"; mean over all of them); otherwise `num_samples` random pairs of pairs."""
    if num_samples == 0:
        s_diff = student_pairs[None, :] - student_pairs[:, None]  # [a, b] = s_b - s_a
        label = torch.where(teacher_pairs[None, :] - teacher_pairs[:, None] < 0, 1.0, -1.0)
        upper = torch.triu(torch.ones_like(s_diff, dtype=torch.bool), diagonal=1)
        return F.relu(s_diff * label + margin)[upper].mean()
    num_pairs = student_pairs.shape[0]
    a = torch.randint(0, num_pairs, (num_samples,), device=student_pairs.device, generator=generator)
    b = torch.randint(0, num_pairs, (num_samples,), device=student_pairs.device, generator=generator)
    teacher_prefers_a = teacher_pairs[a] > teacher_pairs[b]
    if not bool(teacher_prefers_a.any()):
        return student_pairs.sum() * 0.0
    violation = F.relu(student_pairs[b] - student_pairs[a] + margin)
    return violation[teacher_prefers_a].mean()


def relative_similarity_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    margin: float,
    num_samples: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Hinge loss on pair-of-pairs ordering.

    For sampled pairs of text pairs (a, b), if the teacher considers pair a more
    similar than pair b, the student must too, by at least `margin`. Sampling
    keeps the cost linear in `num_samples` instead of quadratic in batch pairs.
    """
    return ranking_hinge(
        offdiag_similarities(student), offdiag_similarities(teacher), margin, num_samples, generator
    )


_MASKED = -1e4  # logit of the diagonal (a text is not its own neighbour); exp() of it is exactly 0 in float32


def teacher_row_probs(teacher: torch.Tensor, temperature: float, ref_std: float) -> torch.Tensor:
    """Each text's distribution over the other texts of the batch under one teacher (rows sum to 1, diagonal 0).

    The teacher's in-batch cosines are z-scored over the off-diagonal entries and given the reference spread
    `ref_std` before the softmax with `temperature`: a teacher with a wide spread (8K-embed: std 0.087) and one with a
    narrow spread (BGE-M3: 0.071) then ask for the same sharpness, and the softmax itself ignores the offset.
    """
    t = F.normalize(teacher.float(), dim=-1)
    sims = t @ t.T
    n = sims.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=sims.device)
    values = sims[off]
    z = (sims - values.mean()) / (values.std(unbiased=False) + 1e-6)
    return torch.softmax((z * ref_std / temperature).masked_fill(~off, _MASKED), dim=-1)


def listwise_kl_loss(student: torch.Tensor, target_probs: torch.Tensor, temperature: float) -> torch.Tensor:
    """Mean over the rows of KL(target || student): every text's neighbour distribution under the student (softmax of
    its raw in-batch cosines / temperature) must cover the target's. With a mixture of the teachers' row distributions
    as the target both teachers' neighbours stay plausible, instead of being averaged into a list neither has."""
    s = F.normalize(student.float(), dim=-1)
    n = s.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=s.device)
    log_p = torch.log_softmax((s @ s.T / temperature).masked_fill(~off, _MASKED), dim=-1)
    q = target_probs
    return (q * (torch.log(q.clamp_min(1e-12)) - log_p)).sum(dim=-1).mean()


def bank_logits(vectors: torch.Tensor, bank: torch.Tensor, self_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Cosines of every (unit) row with every bank vector; the row's own text in the bank gets -1e4 (finite, so
    softmax gives it exactly 0 without the NaN gradients of -inf)."""
    sims = F.normalize(vectors.float(), dim=-1) @ bank.T
    return sims.masked_fill(self_mask, -1e4) if self_mask is not None else sims


def bank_kl_loss(
    pred: torch.Tensor, target: torch.Tensor, bank: torch.Tensor, self_mask: Optional[torch.Tensor],
    temperature: float, student_temperature: float,
) -> torch.Tensor:
    """(A) KL(teacher || student) of the two distributions of every text over the bank, mean over the texts."""
    t_logp = F.log_softmax(bank_logits(target, bank, self_mask) / temperature, dim=-1)
    s_logp = F.log_softmax(bank_logits(pred, bank, self_mask) / student_temperature, dim=-1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean()


def bank_nce_loss(
    pred: torch.Tensor, target: torch.Tensor, bank: torch.Tensor, self_mask: Optional[torch.Tensor], temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B) InfoNCE: the own teacher vector is the positive, the bank the negatives. Returns (loss, top-1 accuracy)."""
    p = F.normalize(pred.float(), dim=-1)
    pos = (p * F.normalize(target.float(), dim=-1)).sum(dim=-1, keepdim=True)
    logits = torch.cat([pos, bank_logits(p, bank, self_mask)], dim=-1) / temperature
    zeros = torch.zeros(len(logits), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, zeros), (logits.argmax(dim=-1) == 0).float().mean()


def gor_loss(emb: torch.Tensor) -> torch.Tensor:
    """Spread-out regulariser: mean squared off-diagonal cosine (second moment only)."""
    x = F.normalize(emb.float(), dim=-1)
    sims = x @ x.T
    n = x.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=x.device)
    return (sims[off] ** 2).mean()


def sample_teacher_weights(
    per_sample: dict[str, torch.Tensor], mode: str, temperature: float, floor: float
) -> dict[str, torch.Tensor]:
    """Per-text weights of the teachers' vector terms from the student's own agreement with each teacher.

    `per_sample` holds every active teacher's loss for every text of the batch (shape (batch,)). Softmax over the
    teachers of -loss / temperature (mode "easy": the teacher the student already follows) or +loss / temperature
    ("hard"), floored at `floor`, so the weights of one text sum to one over the teachers, then multiplied by the
    number of teachers: with equal losses every weight is 1 and a single teacher always gets exactly 1. The weights
    carry no gradient (they only re-scale each text's term).
    """
    if mode not in ("easy", "hard"):
        raise ValueError(f"mode must be 'easy' or 'hard', got {mode!r}")
    names = list(per_sample)
    m = len(names)
    stack = torch.stack([per_sample[n].detach().float() for n in names])  # (teachers, batch)
    sign = -1.0 if mode == "easy" else 1.0
    share = torch.softmax(sign * stack / temperature, dim=0)
    weights = (floor + (1.0 - m * floor) * share) * m
    return {n: weights[i] for i, n in enumerate(names)}


class MultiTeacherLoss(nn.Module):
    """Weighted sum of per-teacher losses, normalised by the sum of teacher weights.

    Normalising keeps the gradient scale constant when teachers are added or
    removed, so single- and multi-teacher runs are comparable.
    """

    def __init__(self, loss_cfg: LossConfig, teachers: list[TeacherConfig], seed: int = 0):
        super().__init__()
        self.cfg = loss_cfg
        self.teachers = list(teachers)
        self._by_name = {t.name: t for t in self.teachers}
        self._step = 0
        self._active: Optional[set[str]] = None
        if sum(self.current_weights().values()) <= 0:
            raise ValueError("sum of teacher weights must be positive")
        self._seed = seed
        self._generators: dict[str, torch.Generator] = {}
        self.bank = None  # bank.TeacherBank, set by the training loop when loss.bank_* is on
        self._batch_indices: Optional[torch.Tensor] = None
        # self._active (set in __init__ above): train.teacher_sampling "one", the teacher(s) of this step
        # loss.uncertainty_weighting: one learnable log-variance per (teacher, term), starting at 0 (= the fixed weights)
        self.log_vars = nn.ParameterDict()
        if loss_cfg.uncertainty_weighting:
            for t in self.teachers:
                for term in ("cosine", "sim", "resim", "bank", "bank_nce"):
                    self.log_vars[f"{t.name}__{term}"] = nn.Parameter(torch.zeros(()))

    def _uw(self, name: str, term: str, value: torch.Tensor, logs: dict[str, float]) -> torch.Tensor:
        """Uncertainty weighting of one weighted term: exp(-s) * value + s (identity while off)."""
        if not self.cfg.uncertainty_weighting:
            return value
        s = self.log_vars[f"{name}__{term}"]
        logs[f"uw/{name}/{term}"] = float(torch.exp(-s).detach())
        return torch.exp(-s) * value + s

    def set_active(self, names: Optional[list[str]]) -> None:
        """Restrict the next forward passes to these teachers (None = all); the others get weight 0."""
        self._active = None if names is None else set(names)

    def uses_bank(self) -> bool:
        return self.cfg.bank_size > 0 and (self.cfg.bank_kl_weight > 0 or self.cfg.bank_nce_weight > 0)

    def set_bank(self, bank) -> None:
        self.bank = bank

    def set_batch_indices(self, indices) -> None:
        """Corpus indices of the batch the next forward is computed for (to keep a text out of its own bank)."""
        self._batch_indices = None if indices is None else torch.as_tensor(indices, dtype=torch.long)

    def set_step(self, step: int) -> None:
        """Tell the loss which training step it is computed for (teacher weights may ramp with the step)."""
        self._step = int(step)

    def current_weights(self) -> dict[str, float]:
        weights = {t.name: teacher_weight(t, self._step) for t in self.teachers}
        if self._active is not None:
            weights = {name: (w if name in self._active else 0.0) for name, w in weights.items()}
        return weights

    def _generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        if key not in self._generators:
            g = torch.Generator(device=device)
            g.manual_seed(self._seed)
            self._generators[key] = g
        return self._generators[key]

    def forward(
        self,
        pooled: torch.Tensor,
        projections: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        parts_out: Optional[dict[str, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """`parts_out` (optional, filled in place): every teacher's share of the total (its terms times weight / weight
        sum) under its name, and the terms that belong to no single teacher (shared relation target, listwise, gor)
        under "common"; they sum to the returned total. Used by the gradient surgery between teachers."""
        cfg = self.cfg
        total = pooled.new_zeros((), dtype=torch.float32)
        logs: dict[str, float] = {}
        weights = self.current_weights()
        weight_sum = sum(weights.values())
        if weight_sum <= 0:
            raise ValueError(f"sum of teacher weights is not positive at step {self._step}")
        shared = cfg.relation_mode == "shared"
        common = None  # terms of no single teacher, tracked for `parts_out`

        def add_common(term: torch.Tensor) -> None:
            nonlocal common
            common = term if common is None else common + term

        # vector-term losses of every text and, optionally, the per-text teacher weights computed from them
        cos_ps: dict[str, torch.Tensor] = {}
        for name, weight in weights.items():
            if weight > 0 and cfg.cosine_weight and teacher_loss_scale(self._by_name[name], "cosine") > 0:
                cos_ps[name] = cosine_per_sample(projections[name], targets[name].to(pooled.device))
        sample_w: dict[str, torch.Tensor] = {}
        if cfg.sample_weighting != "none" and len(cos_ps) >= 2:
            sample_w = sample_teacher_weights(
                cos_ps, cfg.sample_weighting, cfg.sample_weight_temperature, cfg.sample_weight_floor
            )
            for name, w in sample_w.items():
                logs[f"sw/{name}"] = float(w.mean())
        pair_w = None  # agreement weights of the text pairs, the same for every teacher's similarity term
        if cfg.pair_weighting != "none" and cfg.sim_weight:
            active = {name: targets[name].to(pooled.device) for name, weight in weights.items() if weight > 0}
            if len(active) >= 2:
                pair_w, disagreement = pair_agreement_weights(
                    active, weights, cfg.pair_weighting, cfg.pair_weight_temperature
                )
                n = pair_w.shape[0]
                logs["pair/disagreement"] = float(disagreement.mean())
                # share of the pairs that effectively count (1 = all equally): (sum w)^2 / (pairs * sum w^2), mean w = 1
                logs["pair/effective_share"] = float(n * (n - 1) / pair_w.pow(2).sum())
        self_mask = None
        if self.uses_bank():
            if self.bank is None or self.bank.indices is None:
                raise ValueError("loss.bank_* is on but no loaded bank was set (MultiTeacherLoss.set_bank)")
            if self._batch_indices is not None:
                if len(self._batch_indices) != len(pooled):
                    raise ValueError("set_batch_indices does not match the batch size")
                b_idx = self._batch_indices.to(self.bank.indices.device)
                self_mask = (b_idx[:, None] == self.bank.indices[None, :]).to(pooled.device)
        shared_gram = None  # (c): the weighted average of the teachers' z-scored Gram vectors
        mixture = None  # listwise term: the weighted mixture of the teachers' row distributions
        mixture_weight = 0.0
        for name, weight in weights.items():
            logs[f"weight/{name}"] = weight
            if weight == 0.0:
                continue  # also leaves that teacher's head without gradient (no weight decay either)
            target = targets[name].to(pooled.device)
            scale = {
                k: teacher_loss_scale(self._by_name[name], k)
                for k in ("cosine", "sim", "resim", "listwise", "bank", "bank_nce")
            }
            if cfg.listwise_weight and scale["listwise"] > 0:
                share = weight * scale["listwise"]
                probs = share * teacher_row_probs(target, cfg.listwise_temperature, cfg.gram_target_std)
                mixture = probs if mixture is None else mixture + probs
                mixture_weight += share
            parts = pooled.new_zeros((), dtype=torch.float32)
            rel_parts = pooled.new_zeros((), dtype=torch.float32)  # sim + resim (averaged over heads with "jasper")
            if name in cos_ps:
                c = cos_ps[name].mean()
                weighted = (sample_w[name] * cos_ps[name]).mean() if name in sample_w else c
                if cfg.cosine_reduction == "sum":  # Jasper's formula: sum over the texts of 1 - cos
                    weighted = weighted * cos_ps[name].shape[0]
                parts = parts + self._uw(name, "cosine", cfg.cosine_weight * scale["cosine"] * weighted, logs)
                logs[f"cos/{name}"] = float(c.detach())
            if self.uses_bank():
                bank_vectors = self.bank.vectors[name].to(pooled.device)
                if cfg.bank_kl_weight and scale["bank"] > 0:
                    kl = bank_kl_loss(
                        projections[name], target, bank_vectors, self_mask, cfg.bank_temperature,
                        cfg.bank_student_temperature or cfg.bank_temperature,
                    )
                    parts = parts + self._uw(name, "bank", cfg.bank_kl_weight * scale["bank"] * kl, logs)
                    logs[f"bank_kl/{name}"] = float(kl.detach())
                if cfg.bank_nce_weight and scale["bank_nce"] > 0:
                    nce, acc = bank_nce_loss(projections[name], target, bank_vectors, self_mask, cfg.bank_nce_temperature)
                    parts = parts + self._uw(name, "bank_nce", cfg.bank_nce_weight * scale["bank_nce"] * nce, logs)
                    logs[f"bank_nce/{name}"] = float(nce.detach())
                    logs[f"bank_acc/{name}"] = float(acc)
            if shared:
                z = zscore(offdiag_similarities(target))
                shared_gram = (weight / weight_sum) * z if shared_gram is None else shared_gram + (weight / weight_sum) * z
            else:
                rel = projections[name] if cfg.relation_on == "head" else pooled
                if cfg.sim_weight and scale["sim"] > 0:
                    s = similarity_loss(
                        rel, target, cfg.gram_standardize, cfg.gram_target_mean, cfg.gram_target_std,
                        cfg.sim_row_centered, pair_w,
                    )
                    rel_parts = rel_parts + self._uw(name, "sim", cfg.sim_weight * scale["sim"] * s, logs)
                    logs[f"sim/{name}"] = float(s.detach())
                if cfg.resim_weight and scale["resim"] > 0:
                    r = relative_similarity_loss(
                        rel,
                        target,
                        cfg.resim_margin,
                        cfg.resim_num_samples,
                        self._generator(pooled.device),
                    )
                    rel_parts = rel_parts + self._uw(name, "resim", cfg.resim_weight * scale["resim"] * r, logs)
                    logs[f"resim/{name}"] = float(r.detach())
            if cfg.teacher_combine == "jasper":
                # Jasper's stage-3 code: cosine of the full head + the MEAN over the active heads of sim and rank
                parts = parts + rel_parts / max(1, sum(1 for w in weights.values() if w > 0))
                share = weight
            else:
                parts = parts + rel_parts
                share = weight if cfg.teacher_combine == "sum" else weight / weight_sum
            total = total + share * parts
            if parts_out is not None:
                parts_out[name] = share * parts
        if shared and shared_gram is not None:
            student_pairs = offdiag_similarities(pooled)
            # averaging disagreeing teachers shrinks the spread: re-standardise, then give it the reference geometry
            target_pairs = cfg.gram_target_mean + cfg.gram_target_std * zscore(shared_gram)
            if cfg.sim_weight:
                s = F.mse_loss(student_pairs, target_pairs)
                total = total + cfg.sim_weight * s
                add_common(cfg.sim_weight * s)
                logs["sim/shared"] = float(s.detach())
            if cfg.resim_weight:
                r = ranking_hinge(
                    student_pairs, target_pairs, cfg.resim_margin, cfg.resim_num_samples, self._generator(pooled.device)
                )
                total = total + cfg.resim_weight * r
                add_common(cfg.resim_weight * r)
                logs["resim/shared"] = float(r.detach())
        if cfg.listwise_weight and mixture is not None:
            lw = listwise_kl_loss(pooled, mixture / mixture_weight, cfg.listwise_temperature)
            total = total + cfg.listwise_weight * lw
            add_common(cfg.listwise_weight * lw)
            logs["listwise"] = float(lw.detach())
        if cfg.gor_weight:
            g = gor_loss(pooled)
            total = total + cfg.gor_weight * g
            add_common(cfg.gor_weight * g)
            logs["gor"] = float(g.detach())
        if parts_out is not None and common is not None:
            parts_out["common"] = common
        logs["total"] = float(total.detach())
        return total, logs

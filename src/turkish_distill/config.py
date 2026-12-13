"""Experiment configuration: YAML <-> typed dataclasses.

Unknown keys raise an error so that typos in a YAML file never go unnoticed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class TeacherConfig:
    name: str
    hf_id: str
    dim: int
    # Prefix prepended to every corpus text when the teacher encodes it.
    # The student always sees the raw text.
    doc_prefix: str = ""
    max_length: int = 512
    batch_size: int = 32
    dtype: str = "bfloat16"
    trust_remote_code: bool = False
    # Hugging Face commit hash of the model. Pinning it makes the teacher
    # vectors reproducible; it is stored in the cache's meta.json and checked
    # when the cache is opened.
    revision: Optional[str] = None
    # Relative weight of this teacher in the total loss (only the ratio between teachers matters).
    weight: float = 1.0
    # Optional linear ramp: the weight is `weight_start` until step `ramp_start_step`, rises linearly to `weight`
    # at step `ramp_end_step` and stays there. `weight_start: null` keeps `weight` constant. Example: a teacher the
    # student imitates poorly can be phased in after the others (weight_start 0, ramp 0 -> 900).
    weight_start: Optional[float] = None
    ramp_start_step: int = 0
    ramp_end_step: int = 0
    # Method (a), vector centring: subtract the mean of this teacher's cached vectors over the corpus and
    # re-normalise before they are used as targets (all loss terms). It opens up a teacher whose vectors sit in a
    # narrow cone (mE5: mean pairwise cosine 0.82). The cache itself is not changed.
    center: bool = False
    # Capacity-aware target: project this teacher's cached vectors onto their top `pca_dim` principal components
    # (fitted on `pca_fit_samples` random texts) and map them back to the original space (mean + projection), so
    # the target keeps its size, offset and cosine geometry but only holds what a `pca_dim`-dimensional student can
    # represent. For Qwen3-Embedding-8B (4096-d, 10% of the variance beyond 768 components) the part a 768-d student
    # can never reach is removed from the targets. The cache itself is not changed.
    pca_dim: Optional[int] = None
    pca_fit_samples: int = 20000
    # Per-teacher multipliers of the loss terms: keys `cosine`, `sim` (Gram MSE), `resim` (ranking hinge) and `listwise`
    # (the teacher's share of the mixture target); missing keys are 1.0, 0 switches that teacher off for that term.
    # They multiply the global `loss.*_weight` and the teacher `weight`. Example: BGE-M3 without the ranking term:
    # `--override teachers.0.loss_weights.resim=0`. Not supported with relation_mode "shared" for sim/resim (one
    # shared target for all teachers).
    loss_weights: dict = field(default_factory=dict)
    # Query instruction for instruction-aware teachers (Qwen3-Embedding, E5-instruct models), applied ONLY to the
    # texts that are questions: those listed in the `question` field of the JSONL files in `query_sources`
    # (the prepare_pairs outputs). Other texts keep `doc_prefix`. The student still sees the raw text. With
    # `reuse_plain_from` (the name of another teacher entry: the same model and revision, already encoded without
    # the instruction) the vectors of the non-question texts are copied from that cache instead of being encoded
    # again, so only the questions go through the model.
    query_prefix: str = ""
    query_sources: list[str] = field(default_factory=list)
    reuse_plain_from: Optional[str] = None


LOSS_TERMS = {"cosine", "sim", "resim", "listwise", "bank", "bank_nce"}
# Fields added after runs were made with this code: while a field keeps its default it is left out of the fingerprint,
# so older runs resume without a "config differs" warning.
LATE_DEFAULTS = {
    "train": {
        "ema_decay": 0.0, "swa_start": 0.0, "swa_every": 200, "sampling": "uniform", "sample_scores": None,
        "keep_fraction": 0.7, "sampling_power": 1.0, "short_max_length": 0, "short_until": 0.5, "sam_rho": 0.0,
        "teacher_sampling": "all", "head_only_until": 0.0, "last_layers_until": 0.0, "last_layers": 3,
        "stage_lrs": None, "stage_schedule": "linear", "final_stage_layers": 0,
    },
    "loss": {"uncertainty_weighting": False, "uncertainty_lr": 0.01, "relation_on": "pooled", "cosine_reduction": "mean",
             "teacher_combine": "weighted_mean", "pair_weighting": "none", "pair_weight_temperature": 0.5},
    "fusion": {"reduce_dims": [], "reduce_from": -1.0, "reduce_weight": 1.0},
}
SAMPLING_MODES = ("uniform", "prune_easy", "prune_hard", "weighted")
BANK_FIELDS = ("bank_size", "bank_refresh_every", "bank_kl_weight", "bank_temperature", "bank_student_temperature",
               "bank_nce_weight", "bank_nce_temperature")


def teacher_loss_scale(teacher: TeacherConfig, term: str) -> float:
    """The teacher's multiplier of one loss term (`loss_weights`, 1.0 when not set)."""
    return float(teacher.loss_weights.get(term, 1.0))


def teacher_weight(teacher: TeacherConfig, step: int) -> float:
    """The loss weight of a teacher at a training step (constant unless `weight_start` is set)."""
    if teacher.weight_start is None or step >= teacher.ramp_end_step:
        return float(teacher.weight)
    if step <= teacher.ramp_start_step:
        return float(teacher.weight_start)
    fraction = (step - teacher.ramp_start_step) / (teacher.ramp_end_step - teacher.ramp_start_step)
    return float(teacher.weight_start + fraction * (teacher.weight - teacher.weight_start))


@dataclass
class StudentConfig:
    hf_id: str = "ytu-ce-cosmos/modernbert-tr-base-1k"
    max_length: int = 512
    pooling: str = "mean"
    revision: Optional[str] = None  # HF commit hash of the student backbone/tokenizer
    head: str = "linear"  # per-teacher projection head: "linear" or "mlp" (Linear - GELU - Linear)
    head_hidden: int = 0  # width of the MLP's hidden layer; 0 = the backbone's hidden size
    # Optional `teacher_heads.pt` of an earlier run whose projection heads start this run (alternating.py hands the head
    # of a teacher's arm from one round to the next). Loaded strictly: the same teachers, the same head type.
    heads_path: Optional[str] = None
    # Query instruction the STUDENT sees on the question texts (those in the `question` field of `query_sources`),
    # during training and in the in-training retrieval check; evaluate the model with the same `--query-prompt`.
    # The teacher targets are unchanged (the caches are keyed on the plain corpus). Empty = plain text, as before.
    query_prefix: str = ""
    query_sources: list[str] = field(default_factory=list)


@dataclass
class DataConfig:
    corpus_path: str = ""
    text_column: str = "text"
    cache_dir: str = ""
    shard_size: int = 10_000
    max_samples: Optional[int] = None
    min_chars: int = 20
    val_size: int = 2000


@dataclass
class LossConfig:
    cosine_weight: float = 10.0
    sim_weight: float = 200.0
    resim_weight: float = 20.0
    resim_margin: float = 0.015
    resim_num_samples: int = 4096
    gor_weight: float = 0.0
    # Method (b), Gram standardisation: the TEACHER's in-batch cosine matrix is standardised (z-scored over its
    # off-diagonal entries) and re-scaled to a fixed reference mean/std (`gram_target_mean`, `gram_target_std`,
    # BGE-M3's 0.29 / 0.07 by default); the student's matrix stays in raw cosine units. The pattern of who is more
    # similar than whom is the teacher's, its offset and spread are the reference's (a teacher in a narrow cone,
    # mE5: mean 0.82, std 0.04, then asks for the same absolute geometry as BGE-M3). The units are the raw ones, so
    # keep sim_weight 200. The ranking hinge only uses the teacher's order and is not affected. (A first version
    # z-scored the student too: the student's own offset and scale were then free, it stayed in a narrow cone
    # and mE5 fell from 58.46 to 52.85.)
    gram_standardize: bool = False
    gram_target_mean: float = 0.30
    gram_target_std: float = 0.07
    # Method (c), "per_teacher" (default): every teacher gets its own relation terms. "shared": the teachers'
    # z-scored Gram matrices are averaged with the teacher weights into ONE target matrix (re-standardised) that
    # feeds the similarity and ranking terms once (re-scaled to the reference mean/std above, the student stays in
    # raw cosine units); the vector term stays per teacher. Shared always standardises.
    relation_mode: str = "per_teacher"
    # Which student vectors the relation terms (similarity, ranking) compare. "pooled" (our recipe): the pooled
    # backbone embedding, the vector used at inference; the heads only serve the vector term. "head": every teacher's
    # relation terms use that teacher's head output, as Jasper (Zhang et al. 2024) does with its single FC1 layer on
    # the concatenated target (`fusion.mode: concat`); the pooled vector is then shaped only through the heads.
    relation_on: str = "pooled"
    # Reduction of the vector (cosine) term over the batch: "mean" (our recipe; the weights 10/200/20 were set with it)
    # or "sum" (as Jasper's formula is written: sum over the texts of 1 - cos).
    cosine_reduction: str = "mean"
    # How the teachers' (heads') loss parts are combined: "weighted_mean" (our recipe: sum of weight * part / sum of
    # weights), "sum" (sum of weight * part) or "jasper" (Jasper's stage-3 code: sum of weight * vector term, plus
    # the similarity and ranking terms of the heads with positive weight averaged over those heads).
    teacher_combine: str = "weighted_mean"
    # Listwise term (any relation_mode, 0 = off): for every text of the batch, the softmax (temperature
    # `listwise_temperature`) of its cosines to the other texts is its neighbour distribution; the student's must cover
    # the MIXTURE of the teachers' distributions (teacher weights as mixture weights; each teacher's cosines are
    # z-scored and given `gram_target_std` as spread first), KL(mixture || student), mean over the rows. It looks at
    # the nearest neighbours (retrieval) instead of all 16K pairs equally, and a mixture keeps both teachers'
    # neighbours instead of averaging them into a list neither has. The softmax ignores the offset, so keep
    # sim_weight (it pins the student's geometry, see gram_standardize).
    listwise_weight: float = 0.0
    listwise_temperature: float = 0.05
    # Row-centred similarity term (0.0 = the plain Gram MSE): every row of the student-minus-teacher similarity matrix
    # loses its own mean before squaring, so a text may sit at any distance from ALL the others (an offset per row is
    # free) and only the pattern inside the row is matched. This is the objective of score-only distillation
    # (query-wise, offset-free); the plain term also pins the absolute geometry. Not combined with gram_standardize or
    # relation_mode "shared".
    sim_row_centered: bool = False
    # Agreement-weighted similarity term (>= 2 teachers; "none" = every text pair counts the same). For every text pair
    # of the batch the teachers' cosines are z-scored per teacher; d = (weighted std over the teachers) /
    # sqrt(1 + (weighted mean)^2) is their RELATIVE disagreement, and the pair's squared error in every teacher's
    # similarity term is multiplied by exp(-d / pair_weight_temperature) ("agree") or exp(+d / ...) ("disagree", the
    # control), scaled to mean 1 over the pairs of the batch. The weight of a pair is the same for all teachers, so its
    # optimum stays the weighted mean of the teachers' similarities; only which pairs matter more changes. The division
    # keeps the few very similar pairs: their raw spread is large (z >= 4: 0.99 against 0.48) though all teachers agree
    # that they are close. The ranking hinge and the vector term are not weighted.
    pair_weighting: str = "none"
    pair_weight_temperature: float = 0.5
    # Sample-wise teacher weights for the vector (cosine) term, label-free (adapted from CA-MKD / COMPACT, which weight
    # teachers by their agreement with the label or the student): for every text a softmax over the teachers of
    # -loss / temperature ("easy": the teacher the student already follows gets more weight) or +loss / temperature
    # ("hard"); the weights are floored at `sample_weight_floor`, sum to one over the teachers, are multiplied by the
    # number of teachers (so equal weights stay equal on average) and carry no gradient. "none" = the usual fixed weights.
    sample_weighting: str = "none"
    sample_weight_temperature: float = 0.05
    sample_weight_floor: float = 0.2
    # Teacher-bank terms (bank.py; 0 = off). A bank of `bank_size` cached teacher vectors of random TRAINING texts
    # (redrawn every `bank_refresh_every` steps, 0 = once) gives every text real neighbours, which a batch of 128
    # random texts does not have. Both terms work in each teacher's own space, on the head output, and exclude the
    # text itself from the bank.
    # (A) relational (RRD / SEED / CompRess style): the teacher's distribution of the text over the bank,
    #     softmax(t . bank / bank_temperature), is the target of the student's, softmax(head(s) . bank /
    #     bank_student_temperature) (0 = the same temperature; equal temperatures keep the optimum of this term the
    #     optimum of the vector term, head(s) = t); loss = KL(teacher || student), mean over the texts.
    # (B) contrastive (CKD / CRD style): InfoNCE, head(s) must be closer to its own teacher vector than to every bank
    #     vector, temperature `bank_nce_temperature`.
    # Per teacher: `loss_weights` keys `bank` and `bank_nce`.
    bank_size: int = 0
    bank_refresh_every: int = 200
    bank_kl_weight: float = 0.0
    bank_temperature: float = 0.02
    bank_student_temperature: float = 0.0
    bank_nce_weight: float = 0.0
    bank_nce_temperature: float = 0.05
    # Uncertainty weighting (Kendall et al. 2018, multi-task vision; off by default): every (teacher, term) pair gets a
    # learnable log-variance s, and its weighted loss w * L becomes exp(-s) * w * L + s (equal to w * L at s = 0, the
    # start). The optimum of s is log(w * L), so the terms are rebalanced towards equal shares as training goes. The
    # log-variances have their own learning rate `uncertainty_lr` (with the model's lr they would barely move) and no
    # weight decay. Terms of no single teacher (shared relation target, listwise, gor) are not weighted.
    uncertainty_weighting: bool = False
    uncertainty_lr: float = 0.01


@dataclass
class FusionConfig:
    # Jasper-style target (Zhang et al. 2024), "concat": every teacher vector is normalised, scaled by the square root
    # of its weight share, concatenated and normalised again (dim = sum of the teacher dims; reference/dim/fit_samples
    # unused). Its Gram matrix is the weight-averaged Gram of the teachers. One head, one "teacher" called "concat".
    # Method (d), shared vector space: "aligned_mean" reduces every teacher to `dim` PCA components, rotates each
    # onto the `reference` teacher's space with an orthogonal Procrustes fit on `fit_samples` texts, and averages
    # the aligned unit vectors with the teacher weights into one fused target. The student then has a single head
    # (dim `dim`) and a single "teacher" called "fused". "none" keeps the usual one head per teacher.
    mode: str = "none"
    reference: str = ""
    dim: int = 512
    fit_samples: int = 20_000
    seed: int = 0
    # Jasper's stage 3 (concat only): extra heads mapping the pooled student vector to each of `reduce_dims`, trained
    # with the similarity and ranking terms only (no vector term: the dimensions differ) against the concat target,
    # from `reduce_from` (share of max_steps; -1 = from train.last_layers_until, Jasper's stage 3) with weight
    # `reduce_weight`. They are extra "teachers" named concat_r<dim> on the same target; export one with export_head.
    reduce_dims: list = field(default_factory=list)
    reduce_from: float = -1.0
    reduce_weight: float = 1.0


@dataclass
class TrainConfig:
    batch_size: int = 128
    # None: the whole batch goes through the encoder at once. Otherwise gradient caching: the batch is encoded in
    # mini-batches of this size (same maths, memory of one mini-batch). batch_size 128 with 512-token texts ran
    # out of memory on an L4 (22 GB) without it.
    chunk_size: Optional[int] = None
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_steps: int = 10_000
    grad_clip: float = 1.0
    bf16: bool = True
    seed: int = 42
    num_workers: int = 2
    log_every: int = 50
    diag_every: int = 500
    ckpt_every: int = 1000
    keep_last: int = 2
    # Neighbour-rich batches (0 = plain random batches): this fraction of every batch is made of groups of
    # `neighbor_group_size` texts from one cluster of the teachers' joint vector space (spherical k-means with
    # `neighbor_clusters` clusters, `neighbor_iters` iterations, computed once per corpus and teacher set and cached next
    # to the teacher caches), the rest is random. In a random batch of 128 almost no text has a real nearest neighbour,
    # which makes the neighbour-based terms (listwise, ranking) see mostly easy negatives.
    # `neighbor_clusters` 0 = automatic: corpus size / group size (clusters about as large as a group measured best: on a
    # 10K shard the share of a text's true top-10 neighbours that are in its batch rose from 0.012 (random) to 0.065
    # with fraction 0.5; clusters of ~100 gave only 0.024).
    neighbor_fraction: float = 0.0
    neighbor_group_size: int = 8
    neighbor_clusters: int = 0
    neighbor_iters: int = 10
    # Gradient-conflict probe (0 = off): every this many steps the gradients of every (teacher, loss term) pair are
    # measured on the batch about to be trained on (norms, cosines between terms) and logged as gradprobe/... (see
    # grad_conflict.py). `grad_probe_params` is 'all' encoder parameters or 'last:N' top layers (less memory: one
    # gradient copy per term).
    grad_probe_every: int = 0
    grad_probe_params: str = "all"
    # Gradient surgery between the teachers ("none" = sum of the teachers' gradients). "pcgrad": the gradient each
    # teacher's loss gives the pooled embedding of the batch loses its component along any other teacher's gradient it
    # conflicts with (negative inner product), as in PCGrad / Road MOPD, then the gradients are summed. Applied at the
    # pooled embedding (what gradient caching hands to the encoder), which is where the teachers' terms meet.
    grad_projection: str = "none"
    # --- Methods adapted from outside NLP (all off by default; see averaging.py, score_texts.py) ---
    # Weight averaging during training, the training loop's own "soup" (Mean Teacher / EMA, SWA from vision). The
    # trained model is unchanged; the averages are extra models saved next to it as `final_ema/` and `final_swa/`.
    # `ema_decay` (0 = off): exponential moving average of all weights after every step (the decay is warmed up as
    # min(decay, (1 + n) / (10 + n)) over the first updates). `swa_start` (0 = off): uniform average of the weights every
    # `swa_every` steps from step `swa_start * max_steps` on (stochastic weight averaging over the decaying-lr tail).
    ema_decay: float = 0.0
    swa_start: float = 0.0
    swa_every: int = 200
    # Which training texts the batches are drawn from (data pruning / importance sampling, from vision: Sorscher et al.
    # 2022, Katharopoulos & Fleuret 2018). `sample_scores`: a scores file written by score_texts.py (per-text student
    # error against the teachers, for exactly this corpus). "uniform": every text once per epoch (default).
    # "prune_easy": only the `keep_fraction` hardest training texts are used (the easiest are dropped). "prune_hard":
    # only the easiest `keep_fraction` (the hardest, possibly noise, are dropped). "weighted": every batch is drawn with
    # replacement with probability proportional to score ** `sampling_power` (scores clipped at their 1st percentile so
    # no text gets probability zero); an "epoch" is still len(train texts) // batch_size batches.
    sampling: str = "uniform"
    sample_scores: Optional[str] = None
    keep_fraction: float = 0.7
    sampling_power: float = 1.0
    # Progressive input length (progressive resizing from vision, 0 = off): the student's inputs are cut to
    # `short_max_length` tokens for the first `short_until` share of the steps, then to student.max_length. Batches are
    # padded to their longest text, so the short phase is much faster per step. The teacher targets are always those of
    # the full texts (for long texts the two views then differ during the short phase).
    short_max_length: int = 0
    short_until: float = 0.5
    # Sharpness-aware minimisation (SAM, Foret et al. 2021; 0 = off): the gradient is taken at the weights moved by
    # `sam_rho` along the normalised gradient, then applied at the original weights. Twice the compute per step.
    sam_rho: float = 0.0
    # Staged freezing as in Jasper's stages 1-2 (shares of max_steps; 0 = off): until `head_only_until` only the
    # projection heads are trained, until `last_layers_until` the heads and the last `last_layers` encoder layers (and
    # the final norm), afterwards everything. The frozen parameters' gradients are dropped before the optimiser step
    # (no update, no weight decay); the learning-rate schedule is the usual single one.
    head_only_until: float = 0.0
    last_layers_until: float = 0.0
    last_layers: int = 3
    # Learning rate per freezing stage, restarted at every stage boundary (Jasper: 1e-4 / 8e-5 / 7e-5 for its stages
    # 1 / 2 / 3), as [head-only, last-layers, all]; entries of stages that do not occur are ignored. None = the usual
    # single schedule over all steps. Within a stage: warmup over `warmup_ratio` of the stage, then `stage_schedule`
    # ("linear" decay to 0, "cosine" decay to 0, or "constant").
    stage_lrs: Optional[list] = None
    # Encoder layers trained in the last stage (with the final norm, without embeddings); 0 = all parameters. The
    # paper says all; Jasper's released stage-3 code trains the last 3 layers and the final norm only.
    final_stage_layers: int = 0
    stage_schedule: str = "linear"
    # "all": every teacher in every step (default). "one": one teacher per step, drawn with probability proportional to
    # the teacher weights (deterministic in seed and step); the others sit the step out.
    teacher_sampling: str = "all"


@dataclass
class EvalConfig:
    # Optional fast STS evaluation during training (HF dataset id).
    sts_dataset: Optional[str] = None
    sts_split: str = "validation"
    sts_columns: Optional[list[str]] = None  # [sentence1, sentence2, score]
    # Optional validation retrieval (the same metric the contrastive runs log, so the methods are comparable):
    # a pairs JSONL written by prepare_pairs. Passages are encoded with student.max_length.
    pairs_val: Optional[str] = None
    query_max_length: int = 64


JOINT_ANSWER_MODES = ("none", "fixed", "words", "chars")


@dataclass
class JointContrastiveConfig:
    """Contrastive loss on (question, passage) pairs trained together with the distillation (off while `pairs` is None).

    Every `every`-th step from `start_step` on, a batch of `batch_size` pairs (no passage twice, see
    `contrastive.unique_passage_batches`) adds `weight` x InfoNCE (question -> in-batch passages, scale `scale`) to the
    step's gradient, before the optimiser step: the distillation and the contrastive loss form one objective. With
    `answer_weight_mode` other than none the pairs file must carry answers and the weighted question -> answer term of
    the contrastive fine-tuning (contrastive.answer_info_nce) is added too, times `weight`. The pair batches follow
    their own deterministic order (seed train.seed), so a resumed run sees the same batches.
    """

    pairs: Optional[str] = None
    weight: float = 0.1
    batch_size: int = 128
    every: int = 4
    start_step: int = 0
    loss: str = "mnrl"  # or mnrl_symmetric
    scale: float = 20.0
    query_max_length: int = 64
    passage_max_length: int = 512
    hard_negatives: int = 0  # mined negatives per question (pairs file from mine_negatives)
    answer_max_length: int = 128
    answer_weight_mode: str = "none"
    answer_weight: float = 0.3
    answer_weight_min: float = 0.1
    answer_weight_max: float = 0.5
    answer_ref_words: float = 20.0
    answer_ref_chars: float = 150.0
    answer_weight_inverse: bool = False


@dataclass
class ExperimentConfig:
    name: str
    output_dir: str
    teachers: list[TeacherConfig]
    student: StudentConfig = field(default_factory=StudentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    joint: JointContrastiveConfig = field(default_factory=JointContrastiveConfig)
    tensorboard: bool = True
    # Optional local scratch directory; checkpoints are written here first
    # and then moved to output_dir (e.g. Colab /content -> Drive).
    local_tmp_dir: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def fingerprint(self) -> str:
        data = self.to_dict()
        if self.joint.pairs is None:
            data.pop("joint")  # off: the same fingerprint as before the section existed (resumes stay quiet)
        if self.loss.bank_size == 0 and self.loss.bank_kl_weight == 0 and self.loss.bank_nce_weight == 0:
            for key in BANK_FIELDS:  # off: same fingerprint as before these fields existed
                data["loss"].pop(key)
        if not self.student.query_prefix and not self.student.query_sources:
            for key in ("query_prefix", "query_sources"):  # off: same fingerprint as before these fields existed
                data["student"].pop(key)
        for section, defaults in LATE_DEFAULTS.items():
            for key, default in defaults.items():
                if data[section].get(key) == default:
                    data[section].pop(key)
        blob = json.dumps(data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _build(cls, data: dict[str, Any], path: str = ""):
    if not isinstance(data, dict):
        raise TypeError(f"{path or 'config'}: expected a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"{path or 'config'}: unknown keys {sorted(unknown)}")
    kwargs = {}
    for key, value in data.items():
        sub = f"{path}.{key}" if path else key
        if key == "teachers":
            if not isinstance(value, list) or not value:
                raise ValueError("teachers: expected a non-empty list")
            kwargs[key] = [_build(TeacherConfig, t, f"teachers[{i}]") for i, t in enumerate(value)]
        elif key in _SECTIONS and cls is ExperimentConfig:
            kwargs[key] = _build(_SECTIONS[key], value or {}, sub)
        else:
            kwargs[key] = value
    return cls(**kwargs)


_SECTIONS = {
    "student": StudentConfig,
    "data": DataConfig,
    "loss": LossConfig,
    "train": TrainConfig,
    "eval": EvalConfig,
    "fusion": FusionConfig,
    "joint": JointContrastiveConfig,
}


_SCIENTIFIC_WITHOUT_DOT = re.compile(r"^[+-]?\d+[eE][+-]?\d+$")


def parse_override_value(text: str) -> Any:
    """YAML value of a command-line override.

    PyYAML (YAML 1.1) reads `3e-05` as a string because the mantissa has no dot, while `3.0e-05` is a float;
    notebooks and shells naturally produce the first form, so it is converted here.
    """
    value = yaml.safe_load(text)
    if isinstance(value, str) and _SCIENTIFIC_WITHOUT_DOT.match(value.strip()):
        return float(value)
    return value


def _set_dotted(d: Any, dotted: str, value: Any) -> None:
    """Set `a.b.c` in nested dicts; a numeric part indexes a list (`teachers.0.weight`)."""
    parts = dotted.split(".")
    for p in parts[:-1]:
        d = d[int(p)] if isinstance(d, list) else d.setdefault(p, {})
    if isinstance(d, list):
        d[int(parts[-1])] = value
    else:
        d[parts[-1]] = value


def load_config(path: str | Path, overrides: Optional[list[str]] = None) -> ExperimentConfig:
    """Load a YAML config. `overrides` are 'a.b.c=value' strings (value parsed as YAML)."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        key, value = item.split("=", 1)
        _set_dotted(raw, key.strip(), parse_override_value(value))
    cfg = _build(ExperimentConfig, raw)
    validate(cfg)
    return cfg


def validate(cfg: ExperimentConfig) -> None:
    lo = cfg.loss
    tr = cfg.train
    if tr.ema_decay != 0.0 and not 0.0 < tr.ema_decay < 1.0:
        raise ValueError("train.ema_decay must be 0 (off) or in (0, 1)")
    if tr.swa_start != 0.0 and not 0.0 < tr.swa_start < 1.0:
        raise ValueError("train.swa_start must be 0 (off) or in (0, 1)")
    if tr.swa_every < 1:
        raise ValueError("train.swa_every must be >= 1")
    if tr.sampling not in SAMPLING_MODES:
        raise ValueError(f"train.sampling must be one of {SAMPLING_MODES}, got {tr.sampling!r}")
    if tr.sampling != "uniform":
        if not tr.sample_scores:
            raise ValueError(f"train.sampling {tr.sampling!r} needs train.sample_scores (a file from score_texts.py)")
        if tr.neighbor_fraction > 0:
            raise ValueError("train.sampling and train.neighbor_fraction cannot be combined")
    if not 0.0 < tr.keep_fraction <= 1.0 or tr.sampling_power < 0:
        raise ValueError("train.keep_fraction must be in (0, 1] and train.sampling_power >= 0")
    if tr.short_max_length:
        if not 0 < tr.short_max_length < cfg.student.max_length or not 0.0 < tr.short_until < 1.0:
            raise ValueError("train.short_max_length must be in (0, student.max_length) and train.short_until in (0, 1)")
    if tr.sam_rho < 0:
        raise ValueError("train.sam_rho must be >= 0")
    if not 0.0 <= tr.head_only_until < 1.0 or not 0.0 <= tr.last_layers_until < 1.0 or tr.last_layers < 1:
        raise ValueError("train.head_only_until and train.last_layers_until must be in [0, 1), train.last_layers >= 1")
    if tr.last_layers_until and tr.last_layers_until < tr.head_only_until:
        raise ValueError("train.last_layers_until must be 0 (off) or >= train.head_only_until")
    if lo.cosine_reduction not in ("mean", "sum") or lo.teacher_combine not in ("weighted_mean", "sum", "jasper"):
        raise ValueError("loss.cosine_reduction: 'mean' or 'sum'; loss.teacher_combine: 'weighted_mean', 'sum' or 'jasper'")
    if lo.resim_num_samples < 0:
        raise ValueError("loss.resim_num_samples must be >= 0 (0 = every pair of pairs, as in Jasper's code)")
    if tr.stage_lrs is not None:
        if not tr.head_only_until and not tr.last_layers_until:
            raise ValueError("train.stage_lrs needs freezing stages (train.head_only_until / last_layers_until)")
        if len(tr.stage_lrs) != 3 or any(float(x) <= 0 for x in tr.stage_lrs):
            raise ValueError("train.stage_lrs must list 3 positive learning rates: [head-only, last-layers, all]")
    if tr.final_stage_layers < 0:
        raise ValueError("train.final_stage_layers must be >= 0 (0 = all parameters)")
    if tr.stage_schedule not in ("linear", "cosine", "constant"):
        raise ValueError(f"train.stage_schedule must be linear, cosine or constant, got {tr.stage_schedule!r}")
    fz = cfg.fusion
    if fz.reduce_dims:
        if fz.mode != "concat" or lo.relation_on != "head":
            raise ValueError("fusion.reduce_dims needs fusion.mode concat and loss.relation_on head")
        if any(int(d) < 2 for d in fz.reduce_dims) or fz.reduce_weight <= 0:
            raise ValueError("fusion.reduce_dims must be >= 2 and fusion.reduce_weight positive")
        start = tr.last_layers_until if fz.reduce_from < 0 else fz.reduce_from
        if not 0.0 <= start < 1.0:
            raise ValueError("fusion.reduce_from must be -1 (= train.last_layers_until) or in [0, 1)")
    if lo.relation_on not in ("pooled", "head"):
        raise ValueError(f"loss.relation_on must be 'pooled' or 'head', got {lo.relation_on!r}")
    if lo.relation_on == "head" and (lo.relation_mode == "shared" or lo.listwise_weight or lo.gor_weight):
        raise ValueError("loss.relation_on 'head' supports only relation_mode 'per_teacher' without listwise/gor terms")
    if tr.teacher_sampling not in ("all", "one"):
        raise ValueError(f"train.teacher_sampling must be 'all' or 'one', got {tr.teacher_sampling!r}")
    if tr.teacher_sampling == "one" and (len(cfg.teachers) < 2 or cfg.fusion.mode != "none"):
        raise ValueError("train.teacher_sampling 'one' needs at least two teachers and no fusion")
    if lo.uncertainty_weighting:
        if lo.uncertainty_lr <= 0:
            raise ValueError("loss.uncertainty_lr must be positive")
        if tr.grad_probe_every:
            raise ValueError("the gradient probe does not support loss.uncertainty_weighting")
    if lo.bank_size < 0 or lo.bank_refresh_every < 0 or lo.bank_kl_weight < 0 or lo.bank_nce_weight < 0:
        raise ValueError("loss.bank_size, bank_refresh_every, bank_kl_weight and bank_nce_weight must be >= 0")
    if (lo.bank_kl_weight > 0 or lo.bank_nce_weight > 0) and lo.bank_size < 1:
        raise ValueError("loss.bank_kl_weight / bank_nce_weight need loss.bank_size >= 1")
    if lo.bank_temperature <= 0 or lo.bank_nce_temperature <= 0 or lo.bank_student_temperature < 0:
        raise ValueError("loss.bank_temperature and bank_nce_temperature must be positive, bank_student_temperature >= 0")
    if bool(cfg.student.query_prefix) != bool(cfg.student.query_sources):
        raise ValueError("student.query_prefix and student.query_sources must be given together")
    j = cfg.joint
    if j.pairs is not None:
        if j.weight < 0 or j.batch_size < 2 or j.every < 1 or j.start_step < 0 or j.scale <= 0:
            raise ValueError("joint: weight >= 0, batch_size >= 2, every >= 1, start_step >= 0 and scale > 0 are required")
        if j.loss not in ("mnrl", "mnrl_symmetric"):
            raise ValueError(f"joint.loss must be 'mnrl' or 'mnrl_symmetric', got {j.loss!r}")
        if j.hard_negatives < 0:
            raise ValueError("joint.hard_negatives must be >= 0")
        if j.answer_weight_mode not in JOINT_ANSWER_MODES:
            raise ValueError(f"joint.answer_weight_mode must be one of {JOINT_ANSWER_MODES}, got {j.answer_weight_mode!r}")
        if min(j.answer_weight, j.answer_weight_min, j.answer_weight_max) < 0 or j.answer_weight_min > j.answer_weight_max:
            raise ValueError("joint: answer weights must be >= 0 and answer_weight_min <= answer_weight_max")
        if j.answer_ref_words <= 0 or j.answer_ref_chars <= 0:
            raise ValueError("joint.answer_ref_words and joint.answer_ref_chars must be positive")
    if cfg.student.head not in ("linear", "mlp"):
        raise ValueError(f"student.head must be 'linear' or 'mlp', got {cfg.student.head!r}")
    if cfg.student.head_hidden < 0:
        raise ValueError("student.head_hidden must be >= 0 (0 = the backbone's hidden size)")
    names = [t.name for t in cfg.teachers]
    if len(set(names)) != len(names):
        raise ValueError(f"teacher names must be unique, got {names}")
    for t in cfg.teachers:
        if t.dim <= 0:
            raise ValueError(f"teacher {t.name}: dim must be positive")
        if t.weight < 0:
            raise ValueError(f"teacher {t.name}: weight must be >= 0")
        if not isinstance(t.loss_weights, dict) or set(t.loss_weights) - LOSS_TERMS:
            raise ValueError(f"teacher {t.name}: loss_weights must be a mapping with keys from {sorted(LOSS_TERMS)}")
        if any(v < 0 for v in t.loss_weights.values()):
            raise ValueError(f"teacher {t.name}: loss_weights values must be >= 0")
        if cfg.loss.relation_mode == "shared" and any(t.loss_weights.get(k, 1.0) != 1.0 for k in ("sim", "resim")):
            raise ValueError(f"teacher {t.name}: loss_weights sim/resim are not supported with relation_mode 'shared'")
        if t.pca_dim is not None:
            if not 2 <= t.pca_dim < t.dim:
                raise ValueError(f"teacher {t.name}: pca_dim must be in [2, dim), got {t.pca_dim} (dim {t.dim})")
            if t.pca_fit_samples < t.pca_dim:
                raise ValueError(f"teacher {t.name}: pca_fit_samples must be at least pca_dim")
            if t.center:
                raise ValueError(f"teacher {t.name}: pca_dim and center cannot be combined")
        if t.query_prefix and not t.query_sources:
            raise ValueError(f"teacher {t.name}: query_prefix needs query_sources (JSONL files with a `question` field)")
        if t.reuse_plain_from is not None and (not t.query_prefix or t.reuse_plain_from == t.name):
            raise ValueError(f"teacher {t.name}: reuse_plain_from needs a query_prefix and another teacher's name")
        if t.weight_start is not None:
            if t.weight_start < 0:
                raise ValueError(f"teacher {t.name}: weight_start must be >= 0")
            if t.ramp_end_step < t.ramp_start_step or t.ramp_start_step < 0:
                raise ValueError(f"teacher {t.name}: need 0 <= ramp_start_step <= ramp_end_step")
    if sum(teacher_weight(t, 0) for t in cfg.teachers) <= 0:
        raise ValueError("at step 0 at least one teacher must have a positive weight")
    if cfg.train.warmup_ratio < 0 or cfg.train.warmup_ratio >= 1:
        raise ValueError("train.warmup_ratio must be in [0, 1)")
    if cfg.train.batch_size < 2:
        raise ValueError("train.batch_size must be >= 2 (similarity losses need pairs)")
    if cfg.train.chunk_size is not None and cfg.train.chunk_size < 1:
        raise ValueError("train.chunk_size must be >= 1 or null")
    tr = cfg.train
    if not 0.0 <= tr.neighbor_fraction <= 1.0:
        raise ValueError("train.neighbor_fraction must be in [0, 1]")
    if tr.neighbor_fraction > 0 and not (
        2 <= tr.neighbor_group_size <= tr.batch_size and (tr.neighbor_clusters == 0 or tr.neighbor_clusters >= 2) and tr.neighbor_iters >= 1
    ):
        raise ValueError(
            "neighbour batches need 2 <= neighbor_group_size <= batch_size, neighbor_clusters 0 (auto) or >= 2, neighbor_iters >= 1"
        )
    if tr.grad_probe_every < 0:
        raise ValueError("train.grad_probe_every must be >= 0")
    if tr.grad_probe_params != "all" and not re.fullmatch(r"last:[1-9]\d*", tr.grad_probe_params):
        raise ValueError(f"train.grad_probe_params must be 'all' or 'last:N', got {tr.grad_probe_params!r}")
    if cfg.loss.gram_target_std <= 0:
        raise ValueError("loss.gram_target_std must be positive")
    if cfg.loss.listwise_weight < 0 or cfg.loss.listwise_temperature <= 0:
        raise ValueError("loss.listwise_weight must be >= 0 and loss.listwise_temperature positive")
    if cfg.loss.relation_mode not in ("per_teacher", "shared"):
        raise ValueError(f"loss.relation_mode must be 'per_teacher' or 'shared', got {cfg.loss.relation_mode!r}")
    if cfg.loss.sim_row_centered and (cfg.loss.gram_standardize or cfg.loss.relation_mode == "shared"):
        raise ValueError("loss.sim_row_centered cannot be combined with gram_standardize or relation_mode 'shared'")
    if cfg.loss.pair_weighting not in ("none", "agree", "disagree"):
        raise ValueError(f"loss.pair_weighting must be 'none', 'agree' or 'disagree', got {cfg.loss.pair_weighting!r}")
    if cfg.loss.pair_weight_temperature <= 0:
        raise ValueError("loss.pair_weight_temperature must be positive")
    if cfg.loss.pair_weighting != "none":
        if len(cfg.teachers) < 2 or cfg.fusion.mode != "none" or cfg.train.teacher_sampling == "one":
            raise ValueError("loss.pair_weighting needs at least two teachers in every step and no fusion")
        if cfg.loss.gram_standardize or cfg.loss.sim_row_centered or cfg.loss.relation_mode == "shared":
            raise ValueError(
                "loss.pair_weighting cannot be combined with gram_standardize, sim_row_centered or relation_mode 'shared'"
            )
    if cfg.loss.sample_weighting not in ("none", "easy", "hard"):
        raise ValueError(f"loss.sample_weighting must be 'none', 'easy' or 'hard', got {cfg.loss.sample_weighting!r}")
    if cfg.loss.sample_weight_temperature <= 0:
        raise ValueError("loss.sample_weight_temperature must be positive")
    if not 0.0 <= cfg.loss.sample_weight_floor < 1.0 / max(len(cfg.teachers), 1):
        raise ValueError("loss.sample_weight_floor must be in [0, 1 / number of teachers)")
    if cfg.train.grad_projection not in ("none", "pcgrad"):
        raise ValueError(f"train.grad_projection must be 'none' or 'pcgrad', got {cfg.train.grad_projection!r}")
    fusion = cfg.fusion
    if fusion.mode not in ("none", "aligned_mean", "concat"):
        raise ValueError(f"fusion.mode must be 'none', 'aligned_mean' or 'concat', got {fusion.mode!r}")
    if fusion.mode == "concat":
        if len(cfg.teachers) < 2:
            raise ValueError("fusion concat needs at least two teachers")
        if any(t.weight_start is not None for t in cfg.teachers):
            raise ValueError("fusion uses static teacher weights: remove weight_start/ramp settings")
        if any(t.pca_dim is not None for t in cfg.teachers):
            raise ValueError("fusion concat does not combine with teachers[].pca_dim")
    elif fusion.mode != "none":
        if len(cfg.teachers) < 2:
            raise ValueError("fusion needs at least two teachers")
        if fusion.reference not in names:
            raise ValueError(f"fusion.reference must be one of the teachers {names}, got {fusion.reference!r}")
        if fusion.dim < 2 or fusion.dim > min(t.dim for t in cfg.teachers):
            raise ValueError("fusion.dim must be between 2 and the smallest teacher dimension")
        if fusion.fit_samples < fusion.dim:
            raise ValueError("fusion.fit_samples must be at least fusion.dim")
        if any(t.weight_start is not None for t in cfg.teachers):
            raise ValueError("fusion uses static teacher weights: remove weight_start/ramp settings")
        if any(t.center for t in cfg.teachers):
            raise ValueError("fusion centres the teachers itself (PCA): remove teachers[].center")
        if any(t.pca_dim is not None for t in cfg.teachers):
            raise ValueError("fusion reduces the teachers itself (PCA): remove teachers[].pca_dim")


def dump_config(cfg: ExperimentConfig, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)

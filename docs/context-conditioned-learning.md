# Context-conditioned learning with chronological feature contracts

Context features can improve adaptive decisions when they carry pre-decision signal, or degrade decisions when they introduce leakage, scale drift, or noise. COLEMAN separates full-information conditional prediction from genuine selected-action bandit feedback and evaluates every conditional model against context-free baselines under strict chronological cutoffs.

## Capability boundary and feedback regimes

Full-information context does not create a contextual bandit. COLEMAN requires the caller to declare `feedback_mode` and `propensity_required` in `ContextHypothesis` before any parameter fit runs.

| Regime | `feedback_mode` | Observed losses per step | `logged_propensity` | Update rule |
| --- | --- | --- | --- | --- |
| Full-information conditional ridge | `full_information` | Every observed action in `action_space` | Forbidden (`None`) | Weighted L2 ridge with unpenalized intercept (no LinUCB equations) |
| Selected-action contextual bandit | `selected_action_bandit` | At most one action (`executed_action`) | Required in `(0, 1]` | Clipped inverse-propensity weighted (IPS) ridge on `executed_action` only |

Passing a complete response panel (two or more observed actions) under `selected_action_bandit` fails validation. Passing a `logged_propensity` under `full_information` also fails validation.

## Chronological feature and anti-leakage contracts

The pure contracts in `coleman.learning.context_contracts` enforce point-in-time feature discipline at validation time without filesystem, clock, or runner dependencies:

| Contract | What it enforces | Rejected inputs |
| --- | --- | --- |
| `ContextFeatureSpec` | Versioned feature identity, `UnitSemantics`, origin, missingness policy, and sign bounds | `origin="retrospective_regime_label"` or `"post_decision_outcome"` |
| `ContextFeatureValue` | `source_available_at`, `received_at`, and typed status (`observed`, `unknown`, `unavailable`, `not_applicable`) | `received_at < source_available_at`, nonfinite values, observed status with `value=None`, non-observed status with numeric value |
| `ContextSnapshot` | Point-in-time vector at `decision_cutoff` | Any feature with `max(source_available_at, received_at) > decision_cutoff`, duplicate feature references |
| `ContextHypothesis` | Public predeclared hypothesis, scaling discipline, predictive loss, feedback mode, parameter sharing, and context-free reduction rule | `scaling_mode="whole_sample_standardize"`, mismatched `propensity_required`, fewer than two unique actions |
| `ContextDecisionStep` | Chronological decision step with `feedback_available_at >= decision_cutoff` | Feedback preceding decision cutoff, snapshot cutoff mismatch, complete panels under bandit mode |

```mermaid
flowchart LR
    A["ContextSnapshot at decision_cutoff"] --> B{"effective_available_at <= decision_cutoff?"}
    B -- "No" --> R1["Reject snapshot"]
    B -- "Yes" --> C["Flush pending steps with feedback_available_at <= decision_cutoff"]
    C --> D["Causal Welford scaling + missingness indicators"]
    D --> E["Regularized conditional ridge (unpenalized intercept)"]
    E --> F["ContextDecision: predicted_losses, mixture_weights, selected_action"]
    C --> G["Context-free baselines: unconditional mean and Hedge"]
    F --> H["ContextEvaluationReport + leave-one-feature-out ablations"]
    G --> H
```

## Exact context-free reduction and worked arithmetic

Each action `a` fits a regularized linear model over design vector `phi = [1, z_1, m_1, ..., z_p, m_p]`, where `z_j` is the causally scaled feature value and `m_j` is the explicit missingness indicator (`1.0` when non-observed under `explicit_indicator_and_zero_centered`, `0.0` when observed). The intercept carries zero L2 penalty, while all context and missingness slopes carry `regularization = lambda > 0`:

- Gram matrix: `A_a = sum_t (w_t * phi_t * phi_t^T) + diag(0, lambda, ..., lambda)`
- Target vector: `b_a = sum_t (w_t * y_{t,a} * phi_t)`
- Parameter vector: `theta_a = A_a^{-1} b_a`, solved via Cholesky factorization
- Predicted bounded loss: `clip(phi^T theta_a, 0.0, 1.0)` (or `0.5` when `sum_t w_t == 0`)

Because the intercept is unpenalized, when context and missingness-indicator coordinates are identically zero across observations (or in the limit `lambda -> infinity`), `A_a` reduces to `diag(W_a, lambda, ..., lambda)` and yields `theta_{a,0} = (sum_t w_t y_{t,a}) / W_a`, which equals the exact weighted unconditional mean.

Worked example (`scaling_mode="raw"`, `lambda = 2.0`, one feature, full-information):

1. Step 0 observes `x = 1.0` (`phi_0 = [1, 1, 0]`) with `action-fast-suite` loss `0.2`.
2. Step 1 observes `x = -1.0` (`phi_1 = [1, -1, 0]`) with `action-fast-suite` loss `0.8`.
3. `X^T X = diag(2, 2, 0)`, so `A = diag(2, 4, 2)` and `X^T y = [1.0, -0.6, 0.0]`.
4. Exact solution: `theta = [0.5, -0.15, 0.0]`.
5. At query `x = 2.0`: predicted loss is `0.5 + 2.0 * (-0.15) = 0.20`.
6. At query `x = 0.0`: predicted loss is `0.50`, matching `(0.2 + 0.8) / 2` and setting `reduced_to_context_free=True`.

## Prequential evaluation, ablations, and audits

`evaluate_context_prequential(config, steps)` evaluates the declared context-conditioned learner against `context_free_unconditional`, `context_free_hedge`, and prospective leave-one-feature-out ablations (`ablated_drop_<feature_id>_v<version>`) using the same delayed-feedback flush schedule. Every arm reports `mean_selected_loss`, `mean_predictive_mse`, `cumulative_operational_cost_flops`, `effective_context_used_steps`, and `context_free_fallback_steps`.

`ContextEvaluationReport.evidence_disposition` reports one of three explicit outcomes:

- `context_improved`: `evaluated_steps >= minimum_evidence_steps` and `delta_vs_unconditional_loss < 0`.
- `no_skill_or_degraded`: `evaluated_steps >= minimum_evidence_steps` and `delta_vs_unconditional_loss >= 0`. Failed, noisy, and shifted-context runs remain in the report rather than being hidden.
- `insufficient_evidence`: `evaluated_steps < minimum_evidence_steps`.

Two runtime audits verify causal integrity:

- Model-fit cutoff audit: every emitted `ContextDecision` enforces `fit_cutoff <= decision_cutoff`, and `ContextConditionedLearner.predict` rejects retroactive cutoffs.
- Future-perturbation invariance: `audit_future_perturbation_invariance(config, baseline_steps, perturbed_steps, split_cutoff)` verifies that mutating features and feedback strictly after `split_cutoff` produces byte-for-byte identical decisions at or before `split_cutoff`.

## Checkpoint continuation and idempotency

`ContextConditionedLearner.observe(step)` deduplicates repeated deliveries by canonical `(step_id.id, step_id.version)` and rejects conflicting payloads for the same step identifier. `to_algorithm_state(owner)` and `from_algorithm_state(config, state)` serialize and restore the exact Welford scalers, per-action Gram matrices, right-hand sides, unconditional Hedge losses, fit cutoff, processed-step index, and operation count inside a versioned `AlgorithmState` envelope bound by `CONTEXT_LEARNER_CODEC` (`context-conditioned-ridge-state@1`) and `config.fingerprint`.

## Complete input, cycle, and output example

```python
from datetime import UTC, datetime, timedelta

from coleman.core.identity import Reference
from coleman.core.primitives import fingerprint
from coleman.core.units import UnitSemantics
from coleman.learning.context_conditioned import evaluate_context_prequential
from coleman.learning.context_contracts import (
    ActionFeedbackEntry,
    ConditionalRidgeConfig,
    ContextDecisionStep,
    ContextFeatureSpec,
    ContextFeatureValue,
    ContextHypothesis,
    ContextSnapshot,
)
from coleman.objectives.bindings import DefinitionLineage

t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
queue_unit = UnitSemantics(unit="1", meaning="ci-queue-depth-normalized-v1")
loss_unit = UnitSemantics(unit="1", meaning="bounded-ci-latency-loss-v1")
fast = Reference(id="action-fast-suite", version="1")
deep = Reference(id="action-deep-suite", version="1")
queue_feat = Reference(id="ci-queue-depth", version="1")

hypothesis = ContextHypothesis(
    schema_version=1,
    hypothesis=Reference(id="hyp-ci-context", version="1"),
    lineage=DefinitionLineage(
        source=Reference(id="public-ci-example", version="1"),
        source_fingerprint=fingerprint({"example": "context-v1"}),
        declared_at=t0,
        supersedes=None,
    ),
    statement="ci-queue-depth-predicts-suite-loss",
    feature_specs=(ContextFeatureSpec(schema_version=1, feature=queue_feat, unit_semantics=queue_unit),),
    scaling_mode="causal_online_standardize",
    predictive_loss="squared_error_bounded_01",
    feedback_mode="full_information",
    parameter_sharing="per_action_disjoint",
    action_space=(fast, deep),
    outcome_semantics=loss_unit,
    propensity_required=False,
    context_free_reduction_rule="zero_context_equals_exact_unconditional_mean",
)
config = ConditionalRidgeConfig(
    schema_version=1,
    reference=Reference(id="cfg-ci-context", version="1"),
    hypothesis=hypothesis,
    regularization=2.0,
    hedge_learning_rate=1.0,
    minimum_evidence_steps=4,
)

steps = []
for idx, (q_val, fast_loss, deep_loss) in enumerate(
    [(1.0, 0.2, 0.8), (-1.0, 0.8, 0.2), (1.0, 0.2, 0.8), (-1.0, 0.8, 0.2)]
):
    cutoff = t0 + timedelta(minutes=idx * 10)
    snapshot = ContextSnapshot(
        schema_version=1,
        snapshot_id=Reference(id=f"snap-{idx}", version="1"),
        decision_cutoff=cutoff,
        features=(
            ContextFeatureValue(
                feature=queue_feat,
                unit_semantics=queue_unit,
                status="observed",
                value=q_val,
                source_available_at=cutoff - timedelta(minutes=1),
                received_at=cutoff,
            ),
        ),
    )
    steps.append(
        ContextDecisionStep(
            schema_version=1,
            step_id=Reference(id=f"step-{idx}", version="1"),
            decision_cutoff=cutoff,
            feedback_available_at=cutoff,
            context=snapshot,
            feedback_mode="full_information",
            feedback=(
                ActionFeedbackEntry(action=fast, status="observed", loss=fast_loss),
                ActionFeedbackEntry(action=deep, status="observed", loss=deep_loss),
            ),
        )
    )

report = evaluate_context_prequential(config, steps)
print(report.evidence_disposition, report.fit_cutoff_audit_passed)
```

## Limits and out-of-scope boundaries

- Predicted losses in `ContextDecision.predicted_losses` are bounded regression estimates in `[0, 1]`, not calibrated event probabilities. `ContextDecision.mixture_weights` are simplex weights over actions, not posterior probabilities.
- Native LinUCB equations from `coleman.policy.contextual` are not applied to full-information targets.
- General automated feature search and general LLM router search remain out of scope; features must be predeclared in `ContextHypothesis`.
- Clipped IPS in `selected_action_bandit` mode introduces bias whenever true propensities fall below `propensity_clip_min` and assumes accurate logged propensities for the executed action.

## Primary references

- Vowpal Wabbit contextual bandit tutorial: <https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/python_Contextual_bandits_and_Vowpal_Wabbit.html>
- River online-learning API: <https://riverml.xyz/latest/api/overview/>
- Saito et al. (2021), "Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation", NeurIPS Datasets and Benchmarks: <https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/33e75ff09dd601bbe69f351039152189-Abstract-round2.html>
- Marcus et al. (2021), "Bao: Making Learned Query Optimization Practical", SIGMOD: <https://doi.org/10.1145/3448016.3452838>
- Hu et al. (2024), "RouterBench: A Benchmark for Multi-LLM Routing System", arXiv:2403.12031: <https://arxiv.org/abs/2403.12031>
- Ong et al. (2025), "RouteLLM: Learning to Route LLMs with Preference Data", ICLR 2025: <https://openreview.net/forum?id=8sSqNntaMr>
- Learning to Route LLMs from Bandit Feedback: One Policy, Many Trade-offs (2025), arXiv:2510.07429: <https://arxiv.org/abs/2510.07429>

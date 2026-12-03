# Off-policy evaluation with support and sequential limits

COLEMAN provides optional off-policy evaluation (OPE) contracts and estimators in `coleman.evaluation.off_policy` for bounded discrete and contextual logged-action data. The package makes unsupported evaluation a first-class result: deterministic logs without target support, unverified observational propensities, stateful feedback-coupled trajectories, and mismatched uncertainty procedures return `status="unsupported"` instead of producing a confident promotion.

## What the caller supplies and what comes back

An off-policy evaluation run pairs two frozen v1 contracts:

1. `OffPolicyProtocol` declares the reward unit and bounds (`ScalarSpec`), behavior and target policy version lineage (`PropensityLineage`), observation mechanism (`realized_chosen_only`, `simulated_chosen_only`, or `slate_position_logged`), logging regime, identification basis, overlap declaration, temporal dependence, inspection regime, trajectory coupling, and uncertainty procedure.
2. `OffPolicyDataset` supplies unique `LoggedActionRecord` entries containing logged propensities, target policy probabilities, observed or missing rewards (`0.0` remains `observed`, while `null` carries `unknown`, `unavailable`, or `not_applicable`), optional item-position or whole-slate metadata, and optional direct-model predictions for doubly robust (DR) estimation.

`evaluate_off_policy` returns an `OffPolicyEstimate` bound to canonical protocol and data fingerprints. `compare_off_policy_estimators` evaluates multiple estimators (`ipw`, `snips`, `dr`, `dm`) on the same frozen inputs and returns an `OffPolicyComparisonReport`.

```mermaid
flowchart LR
    A["OffPolicyProtocol + OffPolicyDataset"] --> B["Unit, bounds and scope validation"]
    B --> C["Support, clipping and Kish ESS audit"]
    C --> D{"Regime, support and sequential gates"}
    D -- "Violation" --> E["OffPolicyEstimate (status='unsupported')"]
    D -- "Valid" --> F["IPW / SNIPS / DR / DM + matched uncertainty"]
    F --> G{"Promotion thresholds"}
    G -- "Pass" --> H["disposition='supported_promotable'"]
    G -- "Incomplete or approximate" --> I["Fallback preserved"]
```

## Supported estimators and worked arithmetic

For $n$ observed records with effective weights $w_i = \min(\pi_e(a_i \mid x_i) / p_i, c)$ under optional clip threshold $c$:

| Estimator | Formula | Role and limit |
| --- | --- | --- |
| `ipw` | $\frac{1}{n} \sum_{i=1}^n w_i r_i$ | Unbiased under exact propensities and full overlap; variance grows under tiny propensities. |
| `snips` | $\frac{\sum_{i=1}^n w_i r_i}{\sum_{i=1}^n w_i}$ | Lower variance ratio estimator; biased in finite samples and unsupported by martingale confidence sequences. |
| `dr` | $\frac{1}{n} \sum_{i=1}^n \left[\hat{V}_{\text{DM}}(x_i) + w_i (r_i - \hat{q}(x_i, a_i))\right]$ | Consistent if either propensities or the direct model $\hat{q}$ is exact (Dudík et al., 2011). |
| `dm` | $\frac{1}{n} \sum_{i=1}^n \hat{V}_{\text{DM}}(x_i)$ | Model-dependent baseline without propensity debiasing; never clears promotion (`supported_approximate_no_promotion`). |

Consider a two-action stochastic logger with $p(a_0) = 0.25$, $p(a_1) = 0.75$, target policy $\pi_e(a_0) = 0.6$, $\pi_e(a_1) = 0.4$, and deterministic rewards $r(a_0) = 1.0$, $r(a_1) = 0.2$. The true target value is $V(\pi_e) = 0.6 \times 1.0 + 0.4 \times 0.2 = 0.68$. Over four records $(a_0, a_1, a_1, a_1)$ with $\hat{q}(a_0) = 0.9$, $\hat{q}(a_1) = 0.3$, and $\hat{V}_{\text{DM}} = 0.66$:

- Weights are $w_0 = 0.6 / 0.25 = 2.4$ and $w_1 = w_2 = w_3 = 0.4 / 0.75 = 8 / 15$, so $\sum w_i = 4.0$.
- `ipw` $= (2.4 \times 1.0 + 3 \times \frac{8}{15} \times 0.2) / 4 = 0.68$.
- `snips` $= 2.72 / 4.0 = 0.68$.
- `dr` $= 0.66 + (2.4 \times 0.1 + 3 \times \frac{8}{15} \times (-0.1)) / 4 = 0.68$.
- `dm` $= 0.66$ (biased by the direct model).
- Kish effective sample size is $\text{ESS} = (\sum w_i)^2 / \sum w_i^2 = 16 / (5.76 + 0.8533\dots) \approx 2.419$.

## Complete input, evaluation, and output example

```python
import datetime as dt

from coleman.core.identity import Reference
from coleman.core.numeric import ScalarSpec
from coleman.core.primitives import fingerprint
from coleman.core.units import UnitSemantics
from coleman.evaluation.off_policy import (
    LoggedActionRecord,
    OffPolicyDataset,
    OffPolicyProtocol,
    PropensityLineage,
    evaluate_off_policy,
)

ts = dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.UTC)
protocol = OffPolicyProtocol(
    schema_version=1,
    protocol_id="ci-ope-example-v1",
    reward_spec=ScalarSpec(
        dimension=Reference(id="ci-fault-detection-reward", version="1.0.0"),
        role="reward",
        semantics=UnitSemantics(unit="1", meaning="dimensionless_reward"),
        minimum=0.0,
        maximum=1.0,
    ),
    lineage=PropensityLineage(
        behavior_policy=Reference(id="behavior-eps-greedy", version="1.0.0"),
        target_policy=Reference(id="target-contextual", version="2.0.0"),
        propensity_source="exact_logged",
        propensity_scope="action",
    ),
    observation_mechanism="realized_chosen_only",
    logging_regime="stationary_randomized",
    identification_basis="randomized_logged_propensity",
    overlap_declared=True,
    propensity_floor=0.25,
    temporal_dependence="independent",
    inspection_regime="fixed_sample",
    trajectory_coupling="contextual_one_step",
    uncertainty_method="normal_wald_iid_v1",
    minimum_effective_sample_size=2.0,
)
dataset = OffPolicyDataset(
    schema_version=1,
    dataset_id="tiny-oracle",
    data_fingerprint=fingerprint({"dataset": "tiny-oracle"}),
    records=(
        LoggedActionRecord(
            observation_id="o0",
            context_id="ctx-0",
            timestamp=ts,
            action_id="a0",
            propensity=0.25,
            target_probability=0.6,
            reward=1.0,
            reward_status="observed",
            reward_unit="1",
            direct_model_prediction=0.9,
            target_direct_value=0.66,
            origin="synthetic",
        ),
        LoggedActionRecord(
            observation_id="o1",
            context_id="ctx-0",
            timestamp=ts + dt.timedelta(seconds=1),
            action_id="a1",
            propensity=0.75,
            target_probability=0.4,
            reward=0.2,
            reward_status="observed",
            reward_unit="1",
            direct_model_prediction=0.3,
            target_direct_value=0.66,
            origin="synthetic",
        ),
    ),
)

estimate = evaluate_off_policy(protocol, dataset, estimator="dr")
assert estimate.status == "supported"
assert estimate.point_estimate is not None
```

## Regime, support, and sequential validity rules

| Condition | Result | Reason |
| --- | --- | --- |
| `trajectory_coupling="stateful_feedback_coupled"` | `unsupported` | One-step contextual importance weighting cannot certify stateful policy trajectories. |
| `logging_regime="observational_conditional"` without `conditional_ignorability_declared` | `unsupported` | An estimated propensity alone does not establish causal identification. |
| `propensity == 0.0` while `target_probability > 0.0` | `unsupported` | Deficient support prevents unbiased target evaluation (`deterministic_log_without_target_support` or `zero_propensity_on_target_support`). |
| Fixed-sample interval (`normal_wald_iid_v1`, `empirical_bernstein_fixed_v1`) under `adaptive_logged`, non-independent dependence, or `anytime_sequential` inspection | `unsupported` | Fixed-sample intervals violate coverage under adaptive logging or repeated monitoring. |
| `anytime_cs_martingale_v1` with bounded rewards and bounded weights under `martingale_adaptive` and `anytime_sequential` | `supported` | Time-uniform normal-mixture martingale confidence sequence (Howard et al., 2021; Waudby-Smith et al., 2024). |
| Active weight clipping (`clip_threshold`) or estimated propensities without declared bounds | `supported_approximate_no_promotion` | Unquantified clipping or propensity bias blocks automatic promotion. |

## External package adapter boundary

Optional third-party off-policy packages (such as Open Bandit Pipeline or Vowpal Wabbit) stay outside COLEMAN's core imports. Callers integrating an external estimator wrap it in `ExternalOPEAdapter` and execute it through `execute_external_ope_adapter`:

- When `protocol.protected_holdout_id` is set, the caller must pass a matching `ProtectedExposureAttestation` bound to the frozen evaluation and access receipt. Missing or mismatched attestations raise `ValueError`.
- COLEMAN runs its native support, regime, and sequential audit first. External adapters cannot execute on or upgrade an `unsupported` regime.
- Adapter outputs are checked for matching `estimator`, `reward_unit`, `adapter_version`, and chronological `evaluated_at` timestamps.

## Scope limits and primary citations

This module does not infer propensities from ranking scores, does not certify production safety from a descriptive estimate, and does not implement sequential trajectory estimators for stateful feedback-coupled policies.

- Dudík, M., Langford, J., and Li, L. (2011). Doubly Robust Policy Evaluation and Learning. *ICML 2011*.
- Sachdeva, N., Su, Y., and Joachims, T. (2020). Off-Policy Bandits with Deficient Support. *KDD 2020*.
- Saito, Y., Aihara, S., Matsutani, M., and Narita, Y. (2021). Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation. *NeurIPS Datasets and Benchmarks 2021*.
- Hadad, V., Hirshberg, D. A., Zhan, R., Wager, S., and Athey, S. (2021). Confidence Intervals for Policy Evaluation in Adaptive Experiments. *PNAS* 118(15):e2014602118.
- Howard, S. R., Ramdas, A., McAuliffe, J., and Sekhon, J. (2021). Time-Uniform, Nonparametric, Nonasymptotic Confidence Sequences. *Annals of Statistics* 49(2):1055-1080.
- Waudby-Smith, I., Wu, L., Ramdas, A., Karampatziakis, N., and Mineiro, P. (2024). Anytime-Valid Off-Policy Inference for Contextual Bandits. *ACM/IMS Journal of Data Science*.

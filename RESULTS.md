# Measured results (v0.3)

Full grid: **8,192** configurations, 4 seeds each, loads 16/32/64/128, query noise 0.1. Metrics: `recall_auc` = mean top-1 identification accuracy across loads; `recent_acc` = accuracy on the last 8 of 64 stored pairs; `state` = fast-weight state size; `params` = attention-block parameters. Median seed standard error of `recall_auc`: 0.009.

**Scope.** Random Gaussian keys/values, zero-shot (no training). This measures the *memory mechanism*, not language-model quality; trained keys are correlated, which changes kernel rankings.

## 1. Main effects (mean over all other axes)

| axis | level | recall_auc | recent_acc |
|---|---|---|---|
| d_model | 64 | 0.371 | 0.420 |
| d_model | 128 | 0.404 | 0.459 |
| d_model | 256 | 0.422 | 0.484 |
| d_model | 512 | 0.430 | 0.484 |
| n_heads | 1 | 0.347 | 0.383 |
| n_heads | 2 | 0.395 | 0.450 |
| n_heads | 4 | 0.430 | 0.491 |
| n_heads | 8 | 0.456 | 0.522 |
| kv_dim | 16 | 0.317 | 0.375 |
| kv_dim | 32 | 0.396 | 0.449 |
| kv_dim | 64 | 0.444 | 0.497 |
| kv_dim | 128 | 0.470 | 0.525 |
| normalize | True | 0.553 | 0.620 |
| normalize | False | 0.261 | 0.303 |
| kernel | identity | 0.573 | 0.621 |
| kernel | elu+1 | 0.087 | 0.150 |
| kernel | relu | 0.360 | 0.442 |
| kernel | dpfp2 | 0.608 | 0.634 |
| update_rule | outer_product | 0.519 | 0.384 |
| update_rule | delta_rule | 0.312 | 0.340 |
| update_rule | gated_outer_product | 0.460 | 0.775 |
| update_rule | push_pull_dual | 0.338 | 0.348 |
| learning_rate_schedule | constant | 0.405 | 0.511 |
| learning_rate_schedule | annealed | 0.409 | 0.412 |
| write_mode | online | 0.416 | 0.475 |
| write_mode | batched | 0.398 | 0.449 |

Inert axes (spread < 0.001): none

## 2. Update rule x kernel (recall_auc)

| rule | identity | elu+1 | relu | dpfp2 |
|---|---|---|---|---|
| outer_product | 0.804 | 0.084 | 0.384 | 0.804 |
| delta_rule | 0.398 | 0.076 | 0.298 | 0.475 |
| gated_outer_product | 0.672 | 0.098 | 0.402 | 0.666 |
| push_pull_dual | 0.419 | 0.091 | 0.353 | 0.488 |

## 3. Update rule x normalize (recall_auc)

| rule | normalize=True | normalize=False |
|---|---|---|
| outer_product | 0.526 | 0.512 |
| delta_rule | 0.593 | 0.030 |
| gated_outer_product | 0.466 | 0.454 |
| push_pull_dual | 0.628 | 0.048 |

Unnormalised delta-style writes are unstable (they diverge once beta*|phi(k)|^2 > 2); the benchmark reports that as chance-level accuracy rather than hiding it.

## 4. Pareto front

94 of 8,192 configurations are non-dominated on (recall_auc, recent_acc, -state, -params). 32 of them score >= 0.95 on the coarse benchmark, which is saturated there.

Best coarse recall_auc within a state budget:

| state <= | recall_auc | recent_acc | config |
|---|---|---|---|
| 1,024 | 0.829 | 0.875 | d_model=512, n_heads=4, kv_dim=16, normalize=True, kernel=identity, update_rule=outer_product, learning_rate_schedule=constant, write_mode=online |
| 4,096 | 0.994 | 1.000 | d_model=512, n_heads=4, kv_dim=32, normalize=True, kernel=identity, update_rule=outer_product, learning_rate_schedule=constant, write_mode=online |
| 16,384 | 1.000 | 1.000 | d_model=256, n_heads=8, kv_dim=32, normalize=True, kernel=identity, update_rule=outer_product, learning_rate_schedule=constant, write_mode=online |
| 65,536 | 1.000 | 1.000 | d_model=256, n_heads=8, kv_dim=32, normalize=True, kernel=identity, update_rule=outer_product, learning_rate_schedule=constant, write_mode=online |
| 262,144 | 1.000 | 1.000 | d_model=256, n_heads=8, kv_dim=32, normalize=True, kernel=identity, update_rule=outer_product, learning_rate_schedule=constant, write_mode=online |

## 5. Heavy-load refinement of the saturated front (loads 256/512/1024, 2 fresh seeds)

| hard_auc | acc@256 | acc@512 | acc@1024 | state | config |
|---|---|---|---|---|---|
| 0.833 | 0.99 | 0.93 | 0.58 | 65,536 | d_model=128, n_heads=1, kv_dim=128, normalize=True, kernel=dpfp2, update_rule=push_pull_dual, learning_rate_schedule=constant, write_mode=online |
| 0.825 | 0.99 | 0.92 | 0.56 | 65,536 | d_model=128, n_heads=1, kv_dim=128, normalize=True, kernel=dpfp2, update_rule=push_pull_dual, learning_rate_schedule=constant, write_mode=batched |
| 0.726 | 0.99 | 0.77 | 0.41 | 32,768 | d_model=256, n_heads=2, kv_dim=64, normalize=True, kernel=dpfp2, update_rule=push_pull_dual, learning_rate_schedule=constant, write_mode=online |
| 0.711 | 0.98 | 0.76 | 0.40 | 32,768 | d_model=256, n_heads=2, kv_dim=64, normalize=True, kernel=dpfp2, update_rule=push_pull_dual, learning_rate_schedule=constant, write_mode=batched |
| 0.694 | 0.97 | 0.74 | 0.37 | 65,536 | d_model=128, n_heads=1, kv_dim=128, normalize=True, kernel=dpfp2, update_rule=delta_rule, learning_rate_schedule=constant, write_mode=online |
| 0.684 | 0.97 | 0.72 | 0.36 | 32,768 | d_model=128, n_heads=2, kv_dim=64, normalize=True, kernel=dpfp2, update_rule=push_pull_dual, learning_rate_schedule=constant, write_mode=online |
| 0.617 | 0.94 | 0.66 | 0.26 | 16,384 | d_model=256, n_heads=1, kv_dim=128, normalize=False, kernel=identity, update_rule=outer_product, learning_rate_schedule=constant, write_mode=online |
| 0.617 | 0.94 | 0.66 | 0.26 | 16,384 | d_model=256, n_heads=1, kv_dim=128, normalize=False, kernel=identity, update_rule=outer_product, learning_rate_schedule=constant, write_mode=batched |
| 0.595 | 0.92 | 0.58 | 0.28 | 32,768 | d_model=128, n_heads=8, kv_dim=32, normalize=True, kernel=dpfp2, update_rule=push_pull_dual, learning_rate_schedule=constant, write_mode=online |
| 0.575 | 0.88 | 0.56 | 0.28 | 16,384 | d_model=256, n_heads=1, kv_dim=64, normalize=True, kernel=dpfp2, update_rule=push_pull_dual, learning_rate_schedule=constant, write_mode=online |

## 6. Push/pull strength (pull=0 is outer product, pull=1 is the delta rule)


dpfp2, d_model=128, 1 head, kv_dim=128, loads 256/512/1024 (4 fresh seeds)

| pull | auc | se |
|---|---|---|
| 0.0 | 0.390 | 0.010 |
| 0.1 | 0.848 | 0.009 |
| 0.2 | 0.871 | 0.010 |
| 0.3 | 0.861 | 0.009 |
| 0.5 | 0.822 | 0.008 |
| 0.75 | 0.759 | 0.005 |
| 1.0 | 0.692 | 0.007 |

identity, d_model=256, 1 head, kv_dim=128, loads 64/128/256 (4 fresh seeds)

| pull | auc | se |
|---|---|---|
| 0.0 | 0.981 | 0.001 |
| 0.1 | 0.984 | 0.000 |
| 0.2 | 0.976 | 0.001 |
| 0.3 | 0.955 | 0.002 |
| 0.5 | 0.901 | 0.005 |
| 0.75 | 0.832 | 0.004 |
| 1.0 | 0.750 | 0.008 |

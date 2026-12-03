# v0.4 study: correlated keys

Config: d_model=128, 1 head, kv_dim=64, normalize=True, constant lr, online writes. Metric: recall_auc over loads (64, 128, 256), mean of 4 fresh seeds. `rho` = key correlation (0 = isotropic Gaussian as in v0.3; keys share a rank-8 structure as rho grows). Still synthetic and zero-shot: this probes how conclusions move with key geometry, it is not a trained-model result.

## A. Kernel x update rule, by rho


**rho = 0.0**

| rule | identity | relu | dpfp2 | elu+1 |
|---|---|---|---|---|
| outer_product | 0.683 | 0.104 | 0.717 | 0.016 |
| delta_rule | 0.424 | 0.375 | 0.852 | 0.019 |
| gated_outer_product | 0.261 | 0.124 | 0.275 | 0.035 |
| push_pull_dual (pull=0.2) | 0.714 | 0.477 | 0.953 | 0.064 |

**rho = 0.25**

| rule | identity | relu | dpfp2 | elu+1 |
|---|---|---|---|---|
| outer_product | 0.613 | 0.111 | 0.689 | 0.016 |
| delta_rule | 0.392 | 0.351 | 0.833 | 0.014 |
| gated_outer_product | 0.247 | 0.117 | 0.263 | 0.041 |
| push_pull_dual (pull=0.2) | 0.658 | 0.460 | 0.934 | 0.061 |

**rho = 0.5**

| rule | identity | relu | dpfp2 | elu+1 |
|---|---|---|---|---|
| outer_product | 0.444 | 0.117 | 0.621 | 0.014 |
| delta_rule | 0.309 | 0.263 | 0.774 | 0.018 |
| gated_outer_product | 0.210 | 0.107 | 0.243 | 0.039 |
| push_pull_dual (pull=0.2) | 0.535 | 0.400 | 0.873 | 0.054 |

**rho = 0.75**

| rule | identity | relu | dpfp2 | elu+1 |
|---|---|---|---|---|
| outer_product | 0.255 | 0.097 | 0.492 | 0.014 |
| delta_rule | 0.184 | 0.169 | 0.621 | 0.019 |
| gated_outer_product | 0.163 | 0.093 | 0.220 | 0.039 |
| push_pull_dual (pull=0.2) | 0.348 | 0.282 | 0.754 | 0.048 |

**rho = 0.9**

| rule | identity | relu | dpfp2 | elu+1 |
|---|---|---|---|---|
| outer_product | 0.176 | 0.082 | 0.388 | 0.014 |
| delta_rule | 0.103 | 0.116 | 0.442 | 0.023 |
| gated_outer_product | 0.134 | 0.084 | 0.195 | 0.035 |
| push_pull_dual (pull=0.2) | 0.212 | 0.202 | 0.611 | 0.041 |

## B. Push/pull strength by rho (push_pull_dual)


**kernel = dpfp2** (recall_auc; best pull in bold)

| rho | pull=0.0 | pull=0.1 | pull=0.2 | pull=0.3 | pull=0.5 | pull=0.75 | pull=1.0 | best pull |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.717 | 0.924 | **0.953** | 0.951 | 0.940 | 0.896 | 0.852 | 0.2 |
| 0.25 | 0.689 | 0.906 | 0.934 | **0.935** | 0.919 | 0.882 | 0.833 | 0.3 |
| 0.5 | 0.621 | 0.845 | 0.873 | **0.874** | 0.853 | 0.819 | 0.774 | 0.3 |
| 0.75 | 0.492 | 0.716 | **0.754** | 0.746 | 0.712 | 0.663 | 0.621 | 0.2 |
| 0.9 | 0.388 | 0.578 | **0.611** | 0.592 | 0.550 | 0.497 | 0.442 | 0.2 |

**kernel = identity** (recall_auc; best pull in bold)

| rho | pull=0.0 | pull=0.1 | pull=0.2 | pull=0.3 | pull=0.5 | pull=0.75 | pull=1.0 | best pull |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.683 | **0.722** | 0.714 | 0.683 | 0.604 | 0.515 | 0.424 | 0.1 |
| 0.25 | 0.613 | **0.668** | 0.658 | 0.621 | 0.555 | 0.483 | 0.392 | 0.1 |
| 0.5 | 0.444 | 0.523 | **0.535** | 0.503 | 0.443 | 0.370 | 0.309 | 0.2 |
| 0.75 | 0.255 | **0.355** | 0.348 | 0.326 | 0.265 | 0.229 | 0.184 | 0.1 |
| 0.9 | 0.176 | **0.217** | 0.212 | 0.189 | 0.156 | 0.124 | 0.103 | 0.1 |

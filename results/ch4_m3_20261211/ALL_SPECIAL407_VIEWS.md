# 407 条前瞻性样本中新增三例及同类别对照的所有真实机位

同一前缀的 14 个动作方案互斥；每行只使用该分支实际到达的 RGB-D 和检测掩码，原位及每个动作的不同种子使用完全相同的图像与提示。Qwen 栏依次为173、419、811，未达与无框不调用。原门槛要求检测分 ≥0.80，强制送审弱框只用于诊断。距离为实际累计移动 m，动作数含转向和移动。

## 1UnKg1rAb8A · 行 5192 · sofa · extra_positive

| 机位 | 实到 | 动作 | 米 | 分数 | 对源实例 IoU | 真值归属 | Qwen 173／419／811 | 原门槛同一合法接收 |
|---|---|---:|---:|---:|---:|---|---|---:|
| stay | 是 | 0 | 0.00 | 0.707 | 0.717 | same_legal | N / N / N | 0/3 |
| left | 是 | 1 | 0.00 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| right | 是 | 1 | 0.00 | 0.837 | 0.859 | same_legal | N / Y / Y | 2/3 |
| forward | 是 | 1 | 0.25 | 0.796 | 0.779 | same_legal | Y / N / Y | 0/3 |
| diagonal_left | 是 | 3 | 0.25 | 0.808 | 0.859 | same_legal | N / Y / N | 1/3 |
| diagonal_right | 是 | 3 | 0.25 | 0.797 | 0.858 | same_legal | N / N / Y | 0/3 |
| ahead2_aim | 是 | 3 | 0.50 | 0.749 | 0.860 | same_legal | N / N / N | 0/3 |
| ahead4_aim | 是 | 5 | 1.00 | 0.817 | 0.800 | same_legal | Y / Y / N | 2/3 |
| retreat2_aim | 否 | 13 | 0.32 | 0.877 | 0.702 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| retreat4_aim | 否 | 15 | 0.32 | 0.877 | 0.702 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_left2_aim | 是 | 9 | 0.50 | 0.892 | 0.608 | same_legal | Y / Y / Y | 3/3 |
| side_left4_aim | 否 | 11 | 0.83 | 0.637 | 0.831 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_right2_aim | 是 | 8 | 0.52 | 0.531 | 0.866 | same_legal | N / N / N | 0/3 |
| side_right4_aim | 是 | 10 | 1.05 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |

## QN2dRqwd84J · 行 40526 · sofa · no_same_legal

| 机位 | 实到 | 动作 | 米 | 分数 | 对源实例 IoU | 真值归属 | Qwen 173／419／811 | 原门槛同一合法接收 |
|---|---|---:|---:|---:|---:|---|---|---:|
| stay | 是 | 0 | 0.00 | 0.762 | 0.822 | same_legal | Y / Y / Y | 0/3 |
| left | 是 | 1 | 0.00 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| right | 是 | 1 | 0.00 | 0.659 | 0.702 | same_legal | N / Y / N | 0/3 |
| forward | 是 | 1 | 0.25 | 0.750 | 0.749 | same_legal | N / Y / Y | 0/3 |
| diagonal_left | 是 | 3 | 0.25 | 0.747 | 0.537 | same_legal | N / Y / N | 0/3 |
| diagonal_right | 是 | 3 | 0.25 | 0.747 | 0.853 | same_legal | Y / Y / Y | 0/3 |
| ahead2_aim | 是 | 2 | 0.50 | 0.793 | 0.407 | ambiguous_partial_overlap | N / N / N | 0/3 |
| ahead4_aim | 是 | 4 | 1.00 | 0.561 | 0.000 | different_legal | N / N / N | 0/3 |
| retreat2_aim | 否 | 14 | 0.30 | 0.642 | 0.767 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| retreat4_aim | 否 | 16 | 0.30 | 0.642 | 0.767 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_left2_aim | 是 | 8 | 0.50 | 0.648 | 0.112 | ambiguous_partial_overlap | Y / N / N | 0/3 |
| side_left4_aim | 否 | 10 | 0.63 | — | — | unknown | 未达 / 未达 / 未达 | 0/3 |
| side_right2_aim | 是 | 8 | 0.50 | 0.833 | 0.439 | ambiguous_partial_overlap | Y / Y / N | 0/3 |
| side_right4_aim | 否 | 10 | 0.86 | — | — | unknown | 未达 / 未达 / 未达 | 0/3 |

## ACZZiU6BXLz · 行 40254 · tv_monitor · extra_positive

| 机位 | 实到 | 动作 | 米 | 分数 | 对源实例 IoU | 真值归属 | Qwen 173／419／811 | 原门槛同一合法接收 |
|---|---|---:|---:|---:|---:|---|---|---:|
| stay | 是 | 0 | 0.00 | 0.663 | 0.655 | same_legal | Y / Y / Y | 0/3 |
| left | 是 | 1 | 0.00 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| right | 是 | 1 | 0.00 | 0.298 | 0.593 | same_legal | Y / N / Y | 0/3 |
| forward | 是 | 1 | 0.25 | 0.544 | 0.534 | same_legal | N / Y / Y | 0/3 |
| diagonal_left | 是 | 3 | 0.25 | 0.750 | 0.582 | same_legal | Y / Y / Y | 0/3 |
| diagonal_right | 是 | 3 | 0.25 | 0.624 | 0.747 | same_legal | N / Y / N | 0/3 |
| ahead2_aim | 是 | 3 | 0.50 | 0.574 | 0.736 | same_legal | Y / Y / Y | 0/3 |
| ahead4_aim | 否 | 5 | 0.63 | 0.723 | 0.720 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| retreat2_aim | 是 | 13 | 0.50 | 0.560 | 0.737 | same_legal | Y / Y / Y | 0/3 |
| retreat4_aim | 否 | 15 | 0.52 | 0.604 | 0.732 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_left2_aim | 是 | 9 | 0.50 | 0.820 | 0.750 | same_legal | Y / Y / Y | 3/3 |
| side_left4_aim | 否 | 11 | 0.75 | 0.361 | 0.790 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_right2_aim | 否 | 7 | 0.41 | 0.444 | 0.741 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_right4_aim | 否 | 10 | 0.41 | 0.595 | 0.647 | same_legal | 未达 / 未达 / 未达 | 0/3 |

## j6fHrce9pHR · 行 23372 · tv_monitor · extra_zero_overlap

| 机位 | 实到 | 动作 | 米 | 分数 | 对源实例 IoU | 真值归属 | Qwen 173／419／811 | 原门槛同一合法接收 |
|---|---|---:|---:|---:|---:|---|---|---:|
| stay | 是 | 0 | 0.00 | 0.750 | — | no_legal_overlap | N / N / N | 0/3 |
| left | 是 | 1 | 0.00 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| right | 是 | 1 | 0.00 | 0.688 | — | no_legal_overlap | N / N / N | 0/3 |
| forward | 是 | 1 | 0.25 | 0.670 | — | no_legal_overlap | N / N / N | 0/3 |
| diagonal_left | 是 | 3 | 0.25 | 0.606 | — | no_legal_overlap | Y / Y / N | 0/3 |
| diagonal_right | 是 | 3 | 0.25 | 0.400 | — | no_legal_overlap | N / N / N | 0/3 |
| ahead2_aim | 是 | 3 | 0.50 | 0.297 | — | no_legal_overlap | Y / N / N | 0/3 |
| ahead4_aim | 是 | 5 | 1.00 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| retreat2_aim | 是 | 13 | 0.50 | 0.845 | — | no_legal_overlap | N / N / N | 0/3 |
| retreat4_aim | 是 | 15 | 1.00 | 0.859 | — | no_legal_overlap | Y / N / N | 0/3 |
| side_left2_aim | 是 | 9 | 0.50 | 0.604 | — | no_legal_overlap | N / N / N | 0/3 |
| side_left4_aim | 否 | 11 | 0.73 | 0.327 | — | no_legal_overlap | 未达 / 未达 / 未达 | 0/3 |
| side_right2_aim | 是 | 7 | 0.50 | 0.482 | — | no_legal_overlap | N / N / N | 0/3 |
| side_right4_aim | 是 | 10 | 1.00 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |

## xgLmjqzoAzF · 行 17665 · chair · extra_positive

| 机位 | 实到 | 动作 | 米 | 分数 | 对源实例 IoU | 真值归属 | Qwen 173／419／811 | 原门槛同一合法接收 |
|---|---|---:|---:|---:|---:|---|---|---:|
| stay | 是 | 0 | 0.00 | 0.583 | 0.521 | same_legal | Y / Y / Y | 0/3 |
| left | 是 | 1 | 0.09 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| right | 是 | 1 | 0.09 | 0.591 | 0.474 | ambiguous_partial_overlap | Y / Y / Y | 0/3 |
| forward | 是 | 1 | 0.26 | 0.735 | 0.552 | same_legal | Y / Y / Y | 0/3 |
| diagonal_left | 是 | 3 | 0.34 | 0.751 | 0.737 | same_legal | Y / Y / Y | 0/3 |
| diagonal_right | 是 | 3 | 0.34 | 0.588 | 0.542 | same_legal | Y / Y / Y | 0/3 |
| ahead2_aim | 是 | 2 | 0.52 | 0.794 | 0.759 | same_legal | Y / Y / Y | 0/3 |
| ahead4_aim | 是 | 4 | 1.03 | 0.846 | 0.563 | same_legal | Y / Y / Y | 3/3 |
| retreat2_aim | 否 | 14 | 0.36 | 0.719 | 0.527 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| retreat4_aim | 否 | 16 | 0.36 | 0.719 | 0.527 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_left2_aim | 否 | 8 | 0.27 | 0.795 | 0.754 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_left4_aim | 否 | 11 | 0.27 | 0.731 | 0.643 | same_legal | 未达 / 未达 / 未达 | 0/3 |
| side_right2_aim | 是 | 8 | 0.60 | 0.776 | 0.500 | same_legal | Y / Y / Y | 0/3 |
| side_right4_aim | 否 | 10 | 1.01 | 0.740 | 0.597 | same_legal | 未达 / 未达 / 未达 | 0/3 |

## gmuS7Wgsbrx · 行 34870 · chair · extra_zero_overlap

| 机位 | 实到 | 动作 | 米 | 分数 | 对源实例 IoU | 真值归属 | Qwen 173／419／811 | 原门槛同一合法接收 |
|---|---|---:|---:|---:|---:|---|---|---:|
| stay | 是 | 0 | 0.00 | 0.319 | — | no_legal_overlap | Y / Y / Y | 0/3 |
| left | 是 | 1 | 0.00 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| right | 是 | 1 | 0.00 | 0.470 | — | no_legal_overlap | Y / Y / Y | 0/3 |
| forward | 是 | 1 | 0.25 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| diagonal_left | 是 | 3 | 0.24 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| diagonal_right | 是 | 3 | 0.25 | 0.820 | — | no_legal_overlap | Y / Y / Y | 0/3 |
| ahead2_aim | 否 | 3 | 0.34 | — | — | unknown | 未达 / 未达 / 未达 | 0/3 |
| ahead4_aim | 否 | 6 | 0.34 | 0.510 | — | ambiguous_partial_overlap | 未达 / 未达 / 未达 | 0/3 |
| retreat2_aim | 是 | 13 | 0.50 | 0.256 | — | no_legal_overlap | Y / Y / Y | 0/3 |
| retreat4_aim | 是 | 15 | 1.00 | 0.615 | — | no_legal_overlap | Y / Y / Y | 0/3 |
| side_left2_aim | 否 | 9 | 0.30 | 0.552 | — | no_legal_overlap | 未达 / 未达 / 未达 | 0/3 |
| side_left4_aim | 否 | 12 | 0.30 | 0.303 | — | no_legal_overlap | 未达 / 未达 / 未达 | 0/3 |
| side_right2_aim | 是 | 7 | 0.50 | — | — | unknown | 无框 / 无框 / 无框 | 0/3 |
| side_right4_aim | 否 | 9 | 0.63 | 0.451 | — | no_legal_overlap | 未达 / 未达 / 未达 | 0/3 |


# 所有弱转强同实例前缀的实到机位

从每一折全体分支中回溯选取存在同实例跨 0.80 门槛的前缀。每个前缀列出全部互斥动作、所有返回框及无框结果。复核栏包括原检测门槛以下的强制询问。动作编码 1 前进、2 左转、3 右转。坐标是 Habitat 实测机体世界坐标，转角是相对源朝向的指令角。所有相机 RGB、深度、轮廓、请求哈希与原始图像路径见同目录 case_views.jsonl。

## HfMobPm86Xn · 行 7446 · 原训练 episode 21 · sofa #680

| 机位 / 框 | 分数 | Qwen | 对原实例 IoU | 实到 / 动作数 | XYZ (m) | 相对转角 | 表面绑定 / 两路送检 |
|---|---:|---|---:|---|---|---:|---|
| stay / 0 | 0.7935 | no | 0.682 | 是 / 0 | -25.127, 0.146, -5.218 | 0° | same source / — |
| left / — | — | no_endpoint_box | — | 是 / 1 | -25.127, 0.146, -5.218 | 30° | not bound / — |
| right / — | — | no_endpoint_box | — | 是 / 1 | -25.127, 0.146, -5.218 | -30° | not bound / — |
| forward / 0 | 0.8633 | no | 0.660 | 是 / 1 | -24.878, 0.146, -5.193 | 0° | not bound / independent_track |
| diagonal_left / 0 | 0.7939 | no | 0.560 | 是 / 3 | -24.899, 0.146, -5.321 | 0° | not bound / — |
| diagonal_left / 1 | 0.4885 | no | 0.000† | 是 / 3 | -24.899, 0.146, -5.321 | 0° | not bound / — |
| diagonal_right / 0 | 0.9067 | yes | 0.724 | 是 / 3 | -24.924, 0.146, -5.072 | 0° | not bound / independent_track |
| diagonal_right / 1 | 0.4988 | no | 0.000† | 是 / 3 | -24.924, 0.146, -5.072 | 0° | not bound / — |
| ahead2_aim / 0 | 0.8418 | no | 0.792 | 是 / 3 | -24.629, 0.146, -5.168 | -30° | not bound / independent_track |
| ahead4_aim / 0 | 0.6191 | no | 0.833 | 是 / 6 | -24.132, 0.146, -5.118 | -60° | not bound / — |
| retreat2_aim / — | — | no_endpoint_box | — | 是 / 13 | -25.624, 0.146, -5.268 | -30° | not bound / — |
| retreat4_aim / — | — | no_endpoint_box | — | 是 / 15 | -26.122, 0.146, -5.318 | -30° | not bound / — |
| side_left2_aim / 0 | 0.6714 | yes | 0.781 | 是 / 9 | -25.078, 0.146, -5.700 | -30° | not bound / — |
| side_left4_aim / 0 | 0.7056 | yes | 0.797 | 否 / 12 | -25.078, 0.146, -5.700 | -60° | not bound / — |
| side_right2_aim / 0 | 0.4192 | yes | 0.000 | 否 / 7 | -25.168, 0.146, -4.803 | -30° | not bound / — |
| side_right4_aim / 0 | 0.4192 | yes | 0.000 | 否 / 9 | -25.168, 0.146, -4.803 | -30° | not bound / — |

† 非首框仅保留历史 IoU，复核重建同一框的 SAM 掩码，原始像素逐点对应关系未保存。独立轨迹送检表示允许单独核验；策略对同一实例的归属仍未确证。

## j6fHrce9pHR · 行 39944 · 原训练 episode 7 · toilet #849

| 机位 / 框 | 分数 | Qwen | 对原实例 IoU | 实到 / 动作数 | XYZ (m) | 相对转角 | 表面绑定 / 两路送检 |
|---|---:|---|---:|---|---|---:|---|
| stay / 0 | 0.7915 | yes | 0.869 | 是 / 0 | 8.484, 0.084, 5.754 | 0° | same source / — |
| left / — | — | no_endpoint_box | — | 是 / 1 | 8.484, 0.084, 5.754 | 30° | not bound / — |
| right / 0 | 0.6528 | yes | 0.818 | 是 / 1 | 8.484, 0.084, 5.754 | -30° | not bound / — |
| forward / 0 | 0.8335 | yes | 0.851 | 是 / 1 | 8.722, 0.084, 5.677 | 0° | not bound / independent_track |
| diagonal_left / 0 | 0.7871 | yes | 0.883 | 是 / 3 | 8.652, 0.084, 5.568 | 0° | not bound / — |
| diagonal_right / 0 | 0.7729 | yes | 0.901 | 是 / 3 | 8.729, 0.084, 5.806 | 0° | not bound / — |
| ahead2_aim / 0 | 0.7944 | yes | 0.881 | 是 / 2 | 8.960, 0.084, 5.600 | 0° | not bound / — |
| ahead4_aim / 0 | 0.8857 | yes | 0.863 | 是 / 4 | 9.436, 0.084, 5.446 | 0° | not bound / independent_track |
| retreat2_aim / 0 | 0.8032 | yes | 0.878 | 是 / 14 | 8.008, 0.084, 5.908 | 0° | not bound / independent_track |
| retreat4_aim / 0 | 0.7368 | yes | 0.890 | 是 / 16 | 7.533, 0.084, 6.062 | 0° | not bound / — |
| side_left2_aim / 0 | 0.7441 | yes | 0.843 | 是 / 8 | 8.330, 0.084, 5.278 | 0° | not bound / — |
| side_left4_aim / — | — | no_endpoint_box | — | 否 / 10 | 8.311, 0.084, 5.219 | 0° | not bound / — |
| side_right2_aim / — | — | no_endpoint_box | — | 是 / 8 | 8.638, 0.084, 6.230 | 0° | not bound / — |
| side_right4_aim / — | — | no_endpoint_box | — | 是 / 10 | 8.792, 0.084, 6.705 | 0° | not bound / — |

† 非首框仅保留历史 IoU，复核重建同一框的 SAM 掩码，原始像素逐点对应关系未保存。独立轨迹送检表示允许单独核验；策略对同一实例的归属仍未确证。

## qk9eeNeR4vw · 行 16432 · 原训练 episode 44 · bed #384

| 机位 / 框 | 分数 | Qwen | 对原实例 IoU | 实到 / 动作数 | XYZ (m) | 相对转角 | 表面绑定 / 两路送检 |
|---|---:|---|---:|---|---|---:|---|
| stay / 0 | 0.7075 | no | 0.578 | 是 / 0 | -6.288, 0.090, -2.969 | 0° | same source / — |
| stay / 1 | 0.5435 | no | 0.000† | 是 / 0 | -6.288, 0.090, -2.969 | 0° | not bound / — |
| left / 0 | 0.3699 | no | 0.000 | 是 / 1 | -6.288, 0.090, -2.969 | 30° | not bound / — |
| right / 0 | 0.7461 | yes | 0.694 | 是 / 1 | -6.288, 0.090, -2.969 | -30° | projected overlap / — |
| forward / 0 | 0.5923 | no | 0.357 | 是 / 1 | -6.273, 0.090, -2.719 | 0° | not bound / — |
| diagonal_left / 0 | 0.4062 | no | 0.000 | 是 / 3 | -6.151, 0.090, -2.760 | 0° | not bound / — |
| diagonal_right / 0 | 0.7939 | no | 0.581 | 是 / 3 | -6.400, 0.090, -2.745 | 0° | projected overlap / — |
| ahead2_aim / — | — | no_endpoint_box | — | 是 / 3 | -6.259, 0.090, -2.470 | -30° | not bound / — |
| ahead4_aim / — | — | no_endpoint_box | — | 是 / 5 | -6.230, 0.090, -1.971 | -30° | not bound / — |
| retreat2_aim / 0 | 0.6431 | no | 0.588 | 是 / 13 | -6.317, 0.090, -3.468 | -30° | not bound / — |
| retreat4_aim / 0 | 0.5869 | no | 0.766 | 是 / 15 | -6.346, 0.090, -3.967 | -30° | not bound / — |
| side_left2_aim / — | — | no_endpoint_box | — | 是 / 9 | -5.789, 0.090, -2.998 | -30° | not bound / — |
| side_left4_aim / — | — | no_endpoint_box | — | 是 / 11 | -5.290, 0.090, -3.027 | -30° | not bound / — |
| side_right2_aim / 0 | 0.9121 | yes | 0.594 | 是 / 7 | -6.787, 0.090, -2.940 | -30° | projected overlap / bound_source |
| side_right4_aim / 0 | 0.8857 | yes | 0.666 | 是 / 10 | -7.286, 0.090, -2.911 | 0° | projected overlap / bound_source |
| side_right4_aim / 1 | 0.3271 | no | 0.000† | 是 / 10 | -7.286, 0.090, -2.911 | 0° | not bound / — |

† 非首框仅保留历史 IoU，复核重建同一框的 SAM 掩码，原始像素逐点对应关系未保存。独立轨迹送检表示允许单独核验；策略对同一实例的归属仍未确证。


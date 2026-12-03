# 同场景一败一成在撤销前后看见了哪个实例？

2026-12-03。按已冻结的 12 集筛查表取第一对，两集均在场景 `bxsVRursffK` 寻找 toilet，同配置、同分片。以原记录的撤销步为中心，两集各取从前三步到后四步的八个决策。使用原版 Habitat-Sim 0.2.5、原场景和完整历史动作，在 Mesa llvmpipe 上用 CPU 渲染 640×480 RGB 与实例标注。逐步几何距离与既有校准记录最大差为 0 m。两集共 14/16 帧达到此前冻结的原图配准标准；`:52` 第 94、95 步的历史和重放图像都互为近重复，保留为未知。六个主要判读帧全部通过。[逐帧原图散列、配准误差及测量](../aggregates/matched_handoff_cpu_01/matched_handoff_01.json)

|历史 Episode|撤销及两次后续代理步|各步合法实例 219 的可见像素|各步身体至最近合法视点的测地距离|
|---|---|---|---|
|`:81` 失败|77、78、79|39,150、40,104、23,824|0.04749、0.04749、0.04749 m|
|`:52` 成功|97、98、99|26,382、23,967、29,817|0.24530、0.24530、0.03850 m|

场景另有两个合法马桶实例 27 和 446，六帧可见像素均为零。两例在撤销时都看得见真实目标。失败例 `:81` 于第 76–86 步处在合法停车范围内；第 77、78、79 步连续左转，第 80、81 步仍可合法停车，但真实马桶已完全离开画面。成功例 `:52` 在第 97 步右转，第 98 步前进，第 99 步才进入该段合法停车范围，随后第 99–109 步连续可停。成功判定使用身体到任一合法视点的测地距离严格小于 0.1 米。

原 JPG 的首个面板同时保留了检测框、标签及 SAM 掩码轮廓。按原比例缩回传感器坐标，提取相对无标记 RGB 新增的红色标记，计算落在真实实例区域或其 2 像素邻域内的标记比例。`:81` 三帧分别为 81.81%、90.19%、98.12%；`:52` 为 50.20%、50.07%、53.66%。这些比例以选出的红色标记像素为分母。原版检测框也可能呈红色。

独立对照采用此前 `:83` 的四个有原始掩码、RGB 身份和 GPU 语义结果的决策。CPU 重放在其中三帧精确重现合法实例的可见像素数，另一帧多 1 个边缘像素。红色标记与真实 SAM 轮廓之间采用 2 像素容差时，四帧召回率均为 100%，精确率为 100%、62.09%、100%、100%。因此可以报告与实例语义配准后的可见性及标记重叠；恢复历史选中三维点的实例身份还需要真实写入来源、点云和选点。两集在日志中均有撤销后的正类云打印，是否被空间门拦截及是否具备干预资格仍分别未知。[原始分片行和代理定义](blacklist_negative_control_screen.md)

## 可重复运行

在服务器研究目录执行。下列环境变量仅作用于离线子进程，驱动还须在活动 GL 上下文中报告 llvmpipe。处理只输出 JSON 和运行日志。

```bash
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
O=$(mktemp -d "$R/diagnostics/matched_handoff_recheck.XXXXXX")
P=/home/zyq/miniconda3/envs/vlfm/bin/python
H=/home/zyq/venvs/beliefmapnav-c9800d0/lib/python3.9/site-packages/habitat_sim-0.2.5-py3.9-linux-x86_64.egg
cc -O2 -fPIC -shared -o "$O/software_egl.so" "$R/scripts/mesa_software_device.c" -ldl
env CUDA_VISIBLE_DEVICES= PYTHONPATH="$H" LP_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1 \
  EGL_PLATFORM=surfaceless GALLIUM_DRIVER=llvmpipe LD_PRELOAD="$O/software_egl.so" \
  "$P" "$R/scripts/audit_matched_handoff_appearance.py" "$R" "$O/result.json"
```

服务器完整结果在 `diagnostics/matched_handoff_cpu_01/matched_handoff_01.json`，SHA-256 为 `eaa591fce6c21f594038aa081d0ed21fa7cb1d1e1c16e47776102eed9f4d16fc`。原始场景、录像、JPG、日志及基线代码均未修改。


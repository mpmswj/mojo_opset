# vision_pos_embed_interp 三平台复验附件

2026 年 12 月 23 日在 Ascend A2、A3、950 上复验 PR #544 的纯 Triton 实现。代码提交 `b46b6928d77fb7915a6add845adf6eba6a76abe2`，基线 `7eea0192a6b374e37f1cbb9ce68834b9a364a5bb`。三台指定精度 81/81，任务书性能矩阵 19/21 达标。[复验报告与未达标项分析](test-report.md)

- [A2](A2)、[A3](A3)、[950](950) 各有 16 份原始 `kernel_details.csv`，包括当轮 `fill_` 和 `copy_` 标定、7 个配置各自的 native 与 Triton 记录。每份 CSV 与对应的原始采集文件逐字节相同。
- `benchmark.json` 保存原始计时、标定和逐配置判定，CSV 路径调整为相对路径。`summary.json` 提供由 CSV 复算的耗时、MBU、门槛耗时及流水线数据。`npu-smi.log` 包含采集时的设备状态。
- JUnit 中 `official` 为 #523 指定精度，`developer` 为本次提交开发测试，`provided-performance` 和 `community-performance` 为两套 pytest 性能测试，`attached` 为验收包旧版开发套件。公开副本移除主机名和机器上的工作目录。`integration.json` 记录 vLLM 插值组件对比。
- 依据 `vision_pos_embed_interp_验收材料_20261031T051430Z.zip`，SHA-256 为 `25aaead411d251505c931ed7e6223c2da98fa8d323c2ab284df18e3c869736de`。性能脚本 SHA-256 为 `3d1d3f7c3443220b15b3370d7dc900c2ff6cd45c9fd46b41acce417f927f9db7`。[指定套件校验值](official-overlays.json)

在附件根目录运行 `sha256sum -c SHA256SUMS` 即可核对文件内容。

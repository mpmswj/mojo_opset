## 实现与检视整改

本次提交 `b46b692` 基于 `master` 的 `7eea019`，采用纯 Triton 实现。原先的 CCE 预编译产物会使精度和性能 CI 命中不同路径。现已移除 CCE 源码、`.bc` 加载、私有 ABI 以及 native 构建、打包改动。两类 CI 都调用同一 Triton provider。[12 月 22 日检视意见](https://github.com/XPU-Forces/mojo_opset/pull/544#issuecomment-7935340758)

- 单图以运行时参数传递尺寸和缩放系数，多图使用运行时元数据。非空网格每次调用只启动一个 kernel，完成四邻点插值、空间重排和帧重复。算子静态注册，避免按分辨率增加全局注册项。
- A2/A3 的 BF16 上采样优化路径按连续 merge 块分配任务，依次写回四个舍入后的乘积。输入极值可能触发硬件饱和时，在同一 kernel 中逐项显式舍入。单帧等宽优化路径只计算纵向两项，遇到可能影响 NaN 和零符号的输入时恢复四项运算。视频尾块对齐加载，复制已舍入的首帧。950 对符合条件的相邻列复用输入。
- 按权重所在设备启动。修复 Torch 标杆的混合精度提升，舍入测试遵循实现分派。补齐公共 CI 选例和标准 pytest 性能测试，移除个人脚本、外部集成补丁、独立 benchmark 与 `target.py` 改动。公开导出 `vision_pos_embed_interp` 和 `vision_pos_embed_interp_batch`，保留按名称导入的 vLLM 兼容函数。[12 月 11 日检视意见](https://github.com/XPU-Forces/mojo_opset/pull/544#issuecomment-7607033690)

## 2026 年 12 月 23 日真机复验

三平台指定精度 **81/81**。任务书原版性能矩阵 **19/21 达标**，其余 2 项待验收方裁定。[社区任务](https://www.hiascend.com/activities/task-center/details/3e007e09740747338329cae8e0ee2696)

| 项目 | A2 · 910B4 | A3 · 910_9382 | 950 · 950PR_9579 |
| --- | ---: | ---: | ---: |
| [指定精度套件 #523](https://github.com/XPU-Forces/mojo_opset/pull/523) | 27/27 | 27/27 | 27/27 |
| 当前分支开发测试 | 96 通过，1 跳过 | 97/97 | 96 通过，1 跳过 |
| 指定与分支 pytest 性能测试 | 各 7/7 | 各 7/7 | 各 7/7 |
| 任务书性能矩阵 | 7/7 | 6/7 | 6/7 |
| 当轮 `fill_` 带宽，GB/s | 745.95 | 1476.66 | 1578.43 |

A3 一张物理板卡提供两个可见 NPU 设备，`test_weight_on_noncurrent_npu` 通过。A2 和 950 各有一个可见设备，跳过该项。A3 使用 `MOJO_ASCEND_ARCH=a2`。950 的 `npu-smi` 在本次采集时显示 `Critical`。

验收包另附的旧开发套件在三台各 86/88。两项失败均为 `test_detect_supported_soc` 模拟的 `Ascend910_9382` 和 `Ascend910_9391` 自动识别，测试会清除环境覆盖值。三台均通过 vLLM 与 vLLM-Ascend 插值组件 FP32、BF16 对比，另通过 72 组边界检查、5 组写回一致性及 5 组跨单图和批量路径的逐位检查，每组逐位检查重复 300 次。

## 性能与未达标项

每组预热 5 次、计时 30 次，设备耗时为全部 NPU kernel 的 Duration 之和除以 30。21 份 Triton CSV 各含 30 条 kernel 记录。MBU 按任务书逻辑字节数及当轮 `fill_` 带宽计算，因缓存复用可高于 100%。粗体标出低于门槛的项目。

| 配置 | 判据 | A2 | A3 | 950 |
| --- | --- | ---: | ---: | ---: |
| small 设备 | native → Triton，µs | 179.66 → 4.92 | 169.73 → 4.46 | 82.28 → 4.06 |
| small E2E | native → Triton，µs | 1244.35 → 389.27 | 649.06 → 214.68 | 280.20 → 106.44 |
| medium | ≥ 60% | 102.38%（11.59 µs） | 63.51%（9.43 µs） | 63.92%（8.77 µs） |
| large | ≥ 60% | 61.12%（35.90 µs） | **38.67%（28.67 µs）** | **54.16%（19.15 µs）** |
| short_video | ≥ 60% | 135.35%（7.01 µs） | 75.21%（6.37 µs） | 89.81%（4.99 µs） |
| large_video | ≥ 60% | 86.10%（972.57 µs） | 85.77%（493.16 µs） | 88.42%（447.56 µs） |
| multi_image | ≥ 60% | 134.67%（21.43 µs） | 80.88%（18.03 µs） | 92.35%（14.77 µs） |
| tail | ≥ 50% | 69.44%（64.49 µs） | 50.66%（44.66 µs） | 73.50%（28.80 µs） |

下表列出前一版 `8c103a7` 和本次提交在各自实测环境中的设备耗时。A3 和 950 更换了主机，本次代码改动集中在 A2/A3 内核与舍入测试。上限由本轮 `fill_` 标定与对应门槛反推。Vector 为 CSV 的 `aiv_vec_ratio` 均值，各流水线可重叠。

| 未达标项 | 前版 → 本次，µs | 达标上限，µs | 流水线占比 | 瓶颈与后续优化方向 |
| --- | ---: | ---: | ---: | --- |
| A3 · large | 56.99 → 28.67 | 18.47 | Vector 87.6% | 每组有四次邻点读取与 BF16 乘积舍入。双行复用和拆分通道均变慢，12 组调度设置实测 28.58–29.08 µs。后续可评估按源行流水预取，减少重复转换。 |
| 950 · large | 18.88 → 19.15 | 17.28 | Vector 94.0% | SIMT 路径复用相邻输入列。打包尺寸和改写坐标除法的公共入口定向复验最快 18.85 µs，仍超过上限。后续可结合寄存器占用和每核工作量调整通道展开。 |

## 复现命令

使用 CANN 9.2.2、PyTorch 2.10.0+cpu、torch-npu 2.10.0.post7、Triton-Ascend 3.6.0。在仓库根目录执行，A3 的 `Ascend910_9382` 先执行 `export MOJO_ASCEND_ARCH=a2`。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest tests/functions/test_vision_pos_embed_interp.py \
  tests/functions/test_vision_pos_embed_rounding.py tests/modules/test_vision_pos_embed_interp.py \
  --mojo-implementation triton -q -ra
python -m pytest tests/performance/functions/test_vision_pos_embed_interp.py \
  --mojo-implementation triton --perf-warmup 5 --perf-repeats 30 --perf-timers profiler,e2e -q
```

任务书性能矩阵使用验收包中的 `bench_vision_pos_embed_interp.py`，SHA-256 为 `3d1d3f7c3443220b15b3370d7dc900c2ff6cd45c9fd46b41acce417f927f9db7`。将 `BENCH` 指向该脚本后执行 `python "$BENCH" --output ./benchmark`。

在独立检出目录按指定提交覆盖以下三份文件，运行 #523 的精度和通用性能测试。

```bash
export PYTHONPATH="$PWD"
suite=cd2ed26c33ce8716d9d14b42b090e1e3dc8b50fb
for path in tests/functions/test_vision_pos_embed_interp.py \
  mojo_opset/kernels/torch/vision_pos_embed_interp.py \
  tests/performance/functions/test_vision_pos_embed_interp.py; do
  curl --fail --silent --show-error --location \
    "https://raw.githubusercontent.com/XPU-Forces/mojo_opset/$suite/$path" -o "$path" || exit 1
done
python -m pytest tests/functions/test_vision_pos_embed_interp.py --mojo-implementation triton -q
python -m pytest tests/performance/functions/test_vision_pos_embed_interp.py \
  --mojo-implementation triton --perf-warmup 5 --perf-repeats 30 --perf-timers profiler,e2e -q
```

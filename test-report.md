## 变更与检视整改

按 12 月 22 日的检视意见选择纯 Triton，基于 `master` 的 `7eea019` 整理为一个提交 `8c103a7`。原生构建产物曾使精度 CI 和性能 CI 运行不同的内核。本次移除了涉及 `PIPE_V` 同步的 CCE 源码、`.bc` 加载、私有 ABI、扩展注册以及 native 构建和打包改动，精度与性能均由 Triton provider 执行。[检视意见](https://github.com/XPU-Forces/mojo_opset/pull/544#issuecomment-7935340758)

- `mojo_opset.functions.__all__` 只新增 `vision_pos_embed_interp` 与 `vision_pos_embed_interp_batch`。保留按名称导入的七参数 vLLM 兼容函数 `triton_pos_embed_interpolate`。
- 单图尺寸和缩放系数在运行时传入。多图使用运行时元数据，单次启动完成双线性插值、空间重排与帧重复。A2/A3 按列限制右邻点索引，并将插值结果广播到多帧。950 在满足对齐条件的上采样中复用相邻像素的输入列。
- 按权重所在设备启动，保留 BF16 逐步舍入，修复 Torch 标杆的混合精度提升和舍入测试的实现分派。已补齐公共 CI 选例与标准 pytest 性能测试，移除外部补丁、个人脚本、独立 benchmark 及 `target.py` 改动。[12 月 11 日检视意见](https://github.com/XPU-Forces/mojo_opset/pull/544#issuecomment-7607033690)

## 2026 年 12 月 23 日真机复验

三平台指定精度共 81/81。按任务书的原版性能脚本，**16/21 达标，5 项待验收方裁定**。[社区任务](https://www.hiascend.com/activities/task-center/details/3e007e09740747338329cae8e0ee2696)

| 项目 | A2 · 910B4 | A3 · 910_9382 | 950 · 950PR_9579 |
| --- | ---: | ---: | ---: |
| [指定精度套件 #523](https://github.com/XPU-Forces/mojo_opset/pull/523) | 27/27 | 27/27 | 27/27 |
| 当前分支开发测试 | 89 通过，1 跳过 | 90/90 | 89 通过，1 跳过 |
| 指定与分支 pytest 性能测试 | 各 7/7 | 各 7/7 | 各 7/7 |
| 任务书性能矩阵 | 6/7 | 4/7 | 6/7 |
| 当轮 `fill_` 带宽，GB/s | 745.70 | 1479.02 | 1580.15 |

A3 为一张物理卡、两个可见 NPU 设备，`test_weight_on_noncurrent_npu` 通过。A2 和 950 各有一个可见设备，跳过该用例。A3 使用 `MOJO_ASCEND_ARCH=a2`。950 采集时 `npu-smi` 的 Health 为 `Critical`，上述用例均执行至结束。

验收包中的旧开发套件三台各 86/88。两项失败均为 `test_detect_supported_soc` 模拟的 `Ascend910_9382`、`Ascend910_9391` 自动识别，测试会清除环境覆盖值。三台均通过固定版本的 vLLM 与 vLLM-Ascend 插值组件 FP32、BF16 对比，以及 72 组边界和 5 种形状各 300 次的逐位一致性检查。

## 性能与未达标项

每组预热 5 次、计时 30 次，设备耗时为全部 NPU kernel 的 Duration 之和除以 30。21 组 Triton CSV 均为 30 次调用、30 条 kernel 记录。MBU 按任务书逻辑读写字节数及当轮 `fill_` 标定值计算，缓存复用时可超过 100%。粗体标出低于门槛的配置。

| 配置 | 判据 | A2 | A3 | 950 |
| --- | --- | ---: | ---: | ---: |
| small 设备 | native → Triton，µs | 187.39 → 4.88 | 169.98 → 4.57 | 82.39 → 3.80 |
| small E2E | native → Triton，µs | 1326.61 → 428.93 | 668.24 → 217.10 | 272.25 → 103.29 |
| medium | ≥ 60% | 82.14%（14.44 µs） | **48.14%（12.43 µs）** | 63.24%（8.85 µs） |
| large | ≥ 60% | **29.84%（73.55 µs）** | **19.42%（56.99 µs）** | **54.85%（18.88 µs）** |
| short_video | ≥ 60% | 134.12%（7.08 µs） | 75.39%（6.35 µs） | 88.38%（5.07 µs） |
| large_video | ≥ 60% | 85.79%（976.40 µs） | 85.68%（492.92 µs） | 88.18%（448.29 µs） |
| multi_image | ≥ 60% | 133.39%（21.64 µs） | 77.79%（18.71 µs） | 91.15%（14.95 µs） |
| tail | ≥ 50% | 57.48%（77.94 µs） | **37.21%（60.71 µs）** | 73.60%（28.73 µs） |

下表对比同日纯 Triton 调优前后的设备耗时。上限按本次实测带宽和各项门槛反推。Vector 是 CSV 中 `aiv_vec_ratio` 的均值，各流水线可重叠。

| 未达标项 | 调优前 → 本次，µs | 达标上限，µs | 流水线占比 | 瓶颈与后续优化方向 |
| --- | ---: | ---: | ---: | --- |
| A2 · large | 78.09 → 73.55 | 36.58 | Vector 90.6% | 向量计算占比高。继续评估跨行复用四邻点的代价，保留 BF16 逐步舍入。 |
| A3 · medium | 13.48 → 12.43 | 9.97 | Vector 71.3% | 等宽路径仍计算零权重邻点以保留 NaN 和零符号。继续评估相邻列加载与写回布局。 |
| A3 · large | 61.18 → 56.99 | 18.44 | Vector 90.0% | 向量计算和读入重叠。评估邻行复用和特征分块对向量转换次数的影响。 |
| A3 · tail | 70.75 → 60.71 | 45.18 | Vector 88.6% | 帧广播降低了写回压力，向量运算和读入仍占用较高。继续评估尾部对齐与邻点复用。 |
| 950 · large | 20.27 → 18.88 | 17.26 | Vector 93.8% | SIMT 向量计算占比高。继续评估共享邻点后转换指令数与寄存器占用的折中。 |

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

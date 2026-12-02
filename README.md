# PetVision × FlagOS（SpacemiT K1 真机）迁移验证

把结课项目 **PetVision** 的最终分类器（ResNet-50，37 类，256×256，raw FP32）
迁移到 RISC-V 真机 **SpacemiT K1 / X60**，并在同一台机器上验证 FlagGems
`spacemit` 后端的真实 JIT 执行、数值正确性与耗时。

> 原课设只读仓库：不复制代码、不写入、不改 Git 状态；模型权重只读打开，仓库内没有任何 `.pt/.pth` 或原图。

## 1. 结论（先看这里）

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| 原生 PyTorch 真机前向 | ✅ 2115.76 ms/前向；53 次 `aten::conv2d` | `results/k1/native_seed0.json` |
| 与 x86 参考 logits（seed 0） | ✅ max_abs_err `1.19e-06`，Top-1 都是 `leonberger` | 同上（`checks` 全过） |
| 真图 `Abyssinian_201.jpg` | ✅ `Abyssinian`，p=`0.997643857`，max_abs_err `1.05e-05` | `results/k1/native_image.json` |
| `aten._softmax` 厂商 kernel | ✅ 数值 `5.96e-08`，真实 kernel launch 1 次 | `results/k1/ops_softmax.json` |
| 真图 → 37 类概率（仅厂商 softmax） | ✅ 1 次 `softmax_kernel_spacemit`，概率差 `1.42e-14`，Top-1 一致 | `results/k1/flag_gems_softmax_image.json` |
| 厂商 `mean.dim`（ResNet 全局池化） | #7909 合并前快照与 #9773 均通过 K1 三项对照；上游已采用 #7909 实现 | [三路对照](results/k1/mean_dim_overlap.json) |
| 厂商 `conv2d` 备选实现 | [#9823](https://github.com/flagos-ai/FlagGems/pull/9823) 已关闭：单图通过，多批次静默错算 | [实测数据](results/k1/conv2d_pr_9823.json) |
| [#7909](https://github.com/flagos-ai/FlagGems/pull/7909) `conv2d` | 合并前快照通过双样本回归，PetVision 的 53 次卷积均走厂商路径；K1 热态前向约 `15.44 s`，同机原生约 `2.09 s` | [整模对照](results/k1/conv2d_pr_7909_model.json) |
| 通用 FlagGems `conv2d` | ✅ 数值 `9.54e-07`（旧基线，非最终路径） | `results/k1/conv2d_vendor_failure.json` |

旧版固定环境的真图结果启用厂商 `aten._softmax` 后处理。K1 日常推理仍推荐原生 PyTorch。

## 2. 环境（K1 真机实测）

| 项目 | 值 |
| --- | --- |
| 硬件 | SpacemiT K1 / X60，rv64imafdcv…zvfh…**ime**，8 核，约 15 GiB 可用 |
| 系统 | Bianbu 2.3，Linux 6.6.63-cloud，Python 3.12.3 |
| venv | `$HOME/petvision-k1/venv`（`--without-pip` + 官方 `get-pip.py`） |
| PyTorch | `2.8.0+spacemit.0`（cp312/linux_riscv64） |
| torchvision | `0.23.0`（cp312/linux_riscv64） |
| Triton | 初次部署记录：`3.6.0+spacemit.a5`；本轮热点复测：`3.6.0+spacemit.b1`。两者的 `triton.__version__` 均报 `3.6.0` |
| Triton 驱动 | `CPUDriver`，target `AICPUTarget(arch='spacemit-a60', core=4, ai_core=2, num_threads=2)` |
| FlagGems | 基线 commit `43c9cab402f7e286de9cbfc6238ea3e7bfe354cb`；Conv2d 修复 commit `5481b6a3e84d1a5a5bb4087cf9a9f28ae88d1335`（均为源码安装） |
| vendor | `GEMS_VENDOR=spacemit`，`flag_gems.device == "cpu"` |

厂商 wheel 缺少的共享库**没有装进系统**：用 `apt-get download` +
`dpkg -x` 解到 `$HOME/petvision-k1/libs/root`，只通过 `LD_LIBRARY_PATH` 生效：

| 库 | 版本 |
| --- | --- |
| `libsleef.so.3` | `libsleef3 3.6-1~exp1` |
| `libomp.so.5` | `libomp5-18 1:18.1.8-11bb4` |
| `libnuma.so.1` | `libnuma1 2.0.18-1build1` |

在 K1 上从本仓库根目录执行。共享库依赖 Bianbu 软件源提供的对应版本。此处保留
首次验证用的 a5 安装命令；复测本轮卷积结果使用 b1，不在原验收 venv 中换版本。

```bash
export PETVISION_K1="$HOME/petvision-k1"
mkdir -p "$PETVISION_K1/libs/root"
python3 -m venv --without-pip "$PETVISION_K1/venv"
k1_pip=$(mktemp)
curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$k1_pip"
"$PETVISION_K1/venv/bin/python" "$k1_pip" -q
rm -f -- "$k1_pip"
. "$PETVISION_K1/venv/bin/activate"
python -m pip install --index-url https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple \
  --extra-index-url https://pypi.org/simple \
  "torch==2.8.0+spacemit.0" "torchvision==0.23.0" "triton==3.6.0+spacemit.a5"
(
  cd "$PETVISION_K1/libs"
  apt-get download 'libsleef3=3.6-1~exp1' 'libomp5-18=1:18.1.8-11bb4' 'libnuma1=2.0.18-1build1'
  for deb in ./*.deb; do dpkg-deb -x "$deb" root; done
)
git clone https://github.com/flagos-ai/FlagGems.git "$PETVISION_K1/FlagGems"
git -C "$PETVISION_K1/FlagGems" checkout --detach "$(cat third_party/FLAGGEMS_COMMIT.txt)"
git -C "$PETVISION_K1/FlagGems" apply "$PWD/patches/0001-triton-libdevice-hypot-compat.patch" \
  "$PWD/patches/0002-tests-softmax-37-class-logits.patch"
python -m pip install 'packaging>=26.0' 'PyYAML==6.0.1' 'sqlalchemy==1.4.52' \
  'setuptools<77' 'setuptools-scm>=8,<10' 'wheel==0.46.2' pytest
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 python -m pip install --no-deps --no-build-isolation "$PETVISION_K1/FlagGems"
mkdir -p "$PETVISION_K1/app/scripts" "$PETVISION_K1/private"
cp petvision_forward.py flagos_env.py "$PETVISION_K1/app/"
cp scripts/k1_env.sh scripts/k1_ops_check.py scripts/k1_ab_model.py "$PETVISION_K1/app/scripts/"
```

**固定版导入兼容（仅隔离环境，不是上游已修复）**：SpacemiT 的
`triton.language.extra.cpu.libdevice`（a5 与 b1 都一样）只有 45 个符号，缺
`hypot`，而 FlagGems `_foreach_complex_math.py` 在导入期取
`tl_extra_shim.hypot`。部署树加了 `patches/0001-triton-libdevice-hypot-compat.patch`
（缺省回退到通用 `triton.language.extra.libdevice.hypot`），只影响未使用的复数
foreach 算子；这不是 PetVision 的性能/正确性结论。

## 3. 为什么选 `aten._softmax`

在 x86（torch 2.11）和 K1 上用 `TorchDispatchMode` 实测：

* `AdaptiveAvgPool2d(1)` 分解为 **1 次 `aten.mean.dim`**；
* ResNet-50 每前向 **53 次 `aten.convolution`**（53 个 Conv2d 前向钩子也计数为 53）；
* 37 类分类概率是 **1 次 `aten._softmax`**（`torch.softmax(logits, dim=1)`）。

固定版的 `mean.dim` 遇到第 5 节的故障，因此最初选择 `aten._softmax` 做真图验证。
注册名使用实现名 `softmax`（固定版 `only_enable` 的 include 语义），
`torch.softmax` 经 `aten._softmax` 派发到 `_spacemit.ops.softmax`。

## 4. 真机结果（原始 JSON 在 `results/k1/`）

### 4.1 完整 ResNet-50（同机、同权重）

| 输入 | 路径 | median | conv2d/前向 | max_abs_err vs x86 | Top-1 |
| --- | --- | --- | --- | --- | --- |
| seed 0，`randn(1,3,256,256)` | 原生 ATen | 2115.76 ms | 53 | `1.19e-06` | `leonberger` (p=0.050724) |
| `Abyssinian_201.jpg` | 原生 ATen | 2167.63 ms | 53 | `1.05e-05` | `Abyssinian` (p=0.997643857) |
| 同一张图 + 仅 `softmax` 注册（旧路径 artifact） | 前向仍是原生 ATen；后处理厂商 kernel | 2383.14 ms* | 53 | `1.05e-05` | `Abyssinian` (p=0.997643888) |

\* 上表最后一行的 2383.14 ms 来自旧路径 artifact，保留不改。当前
`--enable-ops softmax` 使用 **softmax-only 契约**：模型 logits 由原生路径产出，
不再执行/记录/重复计时 FlagGems 模型前向；只在概率计算时进入
`use_gems(include=["softmax"], record=False)`，模型时间取 `native_torch.timing`，
JSON 的 `flag_gems.model_path` 与 `flag_gems.timing.note` 会写明。
同一次交替 A/B 的结果见下表。真图→概率路径的厂商 kernel 计数为 **1**，
概率与原生差 `1.42e-14`。

计时：`time.perf_counter`，同进程、同 shape/dtype，`torch.set_num_threads(8)`，
CPU 亲和 0–7。seed 0 预热 3 次、测量 10 次。
真图: warmup 1 + repeat 5。派发 tracing 与计时分离。

**同一次交替 A/B（`scripts/k1_ab_model.py`，`results/k1/ab_image.json`）**：
同一模型/同一真图/8 线程，10 对，每对按奇偶交换 native/vendor 顺序，
`record=False`、无 hook、每对分别计时模型前向与 softmax：

| 指标 | native | vendor | 说明 |
| --- | --- | --- | --- |
| 模型前向 median | 2306.28 ms | 2255.56 ms | 两臂都使用原生 ATen 执行前向，无法将差值归因于 softmax |
| 模型前向加 softmax median | 2306.42 ms | 2257.36 ms | 对每轮两段耗时求和后取中位数 |
| 37 类 softmax median | 0.113 ms | 1.195 ms | 厂商 kernel 慢约 10.6×，不声称收益 |
| 概率 max_abs_diff | — | `1.42e-14` | Top-1 一致 |

`topk_summary*` 只展示 batch 的**第 0 张**（JSON 中 `sample: 0`）；`--batch > 1`
时 `logits_metrics` 的 `top1_*` 仍是旧的“flatten 后”语义，JSON 中写有
`batch_note`。`--image` 与 `--batch != 1` 会被明确拒绝。

### 4.2 单算子（`results/k1/ops_softmax.json`）

| 算子 | 原生 median | 厂商 median | 数值 | kernel launch |
| --- | --- | --- | --- | --- |
| `(1,37) FP32` softmax | 0.0353 ms | 0.5902 ms | max_abs `5.96e-08` | 1 |

厂商 softmax 慢约 16×（小 shape、libtuner 配置），**不声称性能收益**。

### 4.3 派发证据

* `impl.softmax_module == "_spacemit.ops.softmax"`；
* `probabilities.softmax_kernel_runs == 1`（`softmax_kernel_spacemit.run` 真实计数）；
* `TRITON_CACHE_DIR` 新增编译产物（JIT 执行）；
* `checks` 全为 true：`softmax_kernel_invoked_once`、`softmax_probs_match`、
  `softmax_top1_agree`、`reference_allclose`、`reference_top1_agree`。

## 5. 失败与未解决问题（不掩盖）

### 5.1 厂商 `conv2d` 历史方案：绕开编译故障，单图前向通过

固定版原实现把 im2col 和 GEMM 融合在一个 kernel 中，并调用
`smt.global_mbarrier`。K1 的 Triton semantic 层直接报：

```
NotImplementedError: global_mbarrier Not supported: The syntax is not currently
implemented in the lowering.
```

把 wheel 中已有但被 Python 层挡住的 builder 路径恢复后，预编译
`spine-opt` 又报 `custom op 'xsmt.global_mbarrier_init' is unknown`；这条路径需要
重建 FlagTree 编译器。此外，原融合 kernel 的 im2col 列布局与
`weight.reshape(OC, -1)` 不一致，不能只取消 `raise`。

[#9823](https://github.com/flagos-ai/FlagGems/pull/9823) 候选版改为两个顺序 kernel：

1. `im2col_kernel` 按 `[channel][kernel_h][kernel_w]` 写入临时 buffer；
2. `bmm_kernel` 使用 K 分块和 `smt.dot` 累加，再一次性加 bias。

两个 kernel 都限制为最多 512 个程序并用 grid-stride loop，覆盖 K1 的 stem 大网格；
尾部列和 bias 使用掩码。该候选版仅接受 FP32、`groups=1`、整数或二元组
stride/padding/dilation；训练调用保留通用 FlagGems autograd 路径，其他推理参数
显式抛出 `NotImplementedError`。这不是完整的 Conv2d 公共接口支持。

K1 直接调用与 `use_gems(include=["conv2d"])` 注册调用均通过；4 个算子用例和
256×256 ResNet stem 全部 finite、`allclose(1e-3)`，stem 对 FP64 的最大绝对误差
为 `3.05e-05`。上游 `tests/test_conv2d.py -k spacemit` 为 **5 passed,
72 deselected**。

固定 PetVision 权重和 `Abyssinian_201.jpg` 的 53 次卷积全部使用
`im2col_kernel`/`bmm_kernel`（各 53 次），没有 native Conv2d fallback；Top-1
仍为 `Abyssinian`，相对 x86 logits 最大误差 `7.63e-06`，相对 K1 原生路径
`3.81e-06`。同机完整模型 median 为原生 `2097.0 ms`、厂商 Conv2d
`4135.6 ms`；stem 为 `129.7 ms`、`142.1 ms`，因此不声称性能收益。

[上游 PR #9823 与复现命令](https://github.com/flagos-ai/FlagGems/pull/9823)；
修复前的原始失败仍保留在 `results/k1/conv2d_vendor_failure.json`。

K1 复测发现该候选版在 FP32、无梯度的 `N=2` 输入上静默错算：BMM 的 im2col
输入块指针将 batch 维大小写成 `1`，却用 `pid_b` 索引并检查该维边界。第二张图的
卷积贡献被屏蔽，无 bias 时结果全零，有 bias 时只剩 bias。隔离对照仅将
`shape=(1, GEMM_M, GEMM_K)` 改为 `shape=(NBATCH, GEMM_M, GEMM_K)`，第二张图
恢复与 FP64 参考一致；已验证的单图热点输出逐位不变。尚未替换验收环境中的候选版。
公共 `flag_gems.conv2d` 确实分派到厂商函数：`x=(2,3,9,7)`、`w=(4,3,3,3)`、
stride 2、padding 1、无 bias 时，第二张图对 FP64 参考的最大绝对误差为 `17.55`。
隔离修复后误差为 `2.8e-6`，修复前后两个 kernel 都各启动一次。
见 [公共入口复现](results/k1/bmm_stage_public_api.json) 和
[修复前后对照](results/k1/bmm_stage_batch.json)。

### 5.2 厂商 `mean.dim` 的固定版故障与上游修复

固定版原样（`(1,2048,8,8)`, `dim=[2,3]`, `keepdim=True`）在编译期失败：

```
AssertionError('Loop-carried variable _mean has initial type fp32 but is
re-assigned to fp64 in loop! Please make sure that the type stays consistent.')
```

`patches/0003-EXPERIMENTAL-spacemit-mean-dim-k1-does-not-fix.patch`
加入 `tl.sum(..., dtype=tl.float32)` 与 `padding_option="zero"` 后可以编译，
真实 launch 计数为 1，但输出为 **NaN**（`1×2048×8×8` 和 `1×2048×1×1` 都错），
与 fp64 参考 `allclose=false`。后续在 K1 上用独立的程序编号写出内核复现了调度问题。
512 个程序能写入全部输出，2048 个程序启动返回后，预填值全部保留。

上游补丁将单次启动限制在 512 个程序，并让每个程序按网格步长处理多行。归约使用
显式 FP32 向量累加和掩码加载，覆盖跨分块的 513 元素尾部。K1 真图前向调用一次厂商
均值内核。修复版单算子中位时间为 3.186 ms，同机 PyTorch 为 0.867 ms。
[#9773 的实现与复现命令](https://github.com/flagos-ai/FlagGems/pull/9773)

### 5.3 卷积为什么慢

同机 8 轮交替 A/B，PetVision 单图前向中位数为原生 `2072.8 ms`、#9823
`4089.0 ms`。另一次带探针的运行中，BMM 占前向约 `68.4%`，高于 im2col 的
`10.7%`；见 [上一轮剖析](results/k1/conv2d_analysis.json)。这是包括启动器的
墙钟耗时，不能当作内核内部的时间拆分。

与原生耗时差最大的形状为输入 `(1,256,16,16)`、权重 `(256,256,3,3)`、stride 1、padding 1，
在每次前向调用 5 次。BMM 只启动 32 个程序，不触及 512 的网格上限；生成的
LLVM IR 在 FP32 乘加归约中已调用 `llvm.riscv.vfmacc`，不是全标量路径。
预先把输入转为 K-major 的 BMM 候选，8 轮中位数从 `43.003 ms` 降至
`32.380 ms`，输出逐位一致；实测单次额外转置花 `15.619 ms`，不能把裸 BMM
的下降当成算子加速。该微基准使用 b1，不能直接与上一轮整模型的耗时相减。

随后让 im2col 直接写 K-major，再用相同数学的 BMM，避免额外转置。以下是同一进程
内 8 轮交替中位数，含张量准备、分配和两次 launch，单位 ms：

| 阶段 | #9823 原版 | im2col 直写 K-major |
| --- | ---: | ---: |
| 整个 Conv2d | 73.281 | 75.321 |
| im2col | 5.553 | 26.959 |
| BMM | 62.999 | 47.490 |

当前 im2col 按输出位置处理，在通道维上写。直写 K-major 后，相邻通道的写入间距
从 `9` 个 FP32 元素扩大到 `2304` 个；这与写入成本盖过 BMM 收益的实测一致。
候选只在 2/8 轮更快，未达到整算子中位下降至少 10%、且至少 7/8 轮更快的门槛；
没有替换 PetVision 路径或重测完整模型。
见 [分块与裸 BMM 对照](results/k1/bmm_stage_hotspot.json)、
[直写算子对照](results/k1/bmm_stage_candidate.json) 和 [LLVM IR 摘要](results/k1/bmm_stage_ir.json)。

### 5.4 其它

* 分割分支（U-Net / `ConvTranspose2d`）未移植、未运行；本报告只覆盖最终
  ResNet-50 分类路径。

## 6. 上游贡献与验收

| 改动 | 状态 | 证据或限制 |
| --- | --- | --- |
| `tests/test_softmax.py` | ✅ 可提交 | `patches/0002-tests-softmax-37-class-logits.patch`，确定性 FP32 `(1,37)` 前向用例。|
| [双样本卷积回归](patches/0004-tests-spacemit-conv2d-batched-inference.patch) | K1 两项通过；未随 #7909 合并 | 公共 `flag_gems.conv2d` 对照整批输出，覆盖无 bias 和有 bias。 |
| SpacemiT `mean_dim` 备选实现 | [#9773](https://github.com/flagos-ai/FlagGems/pull/9773#issuecomment-7339210066) 已关闭 | #7909 的已合并方案覆盖同一批 K1 回归用例。 |
| SpacemiT `conv2d` 备选实现 | [#9823](https://github.com/flagos-ai/FlagGems/pull/9823) 已关闭 | 保留 K1 单图验证和多批次错算证据；不与 #7909 重复推进实现。 |
| `patches/0001-triton-libdevice-hypot-compat.patch` | ⚠️ 环境兼容 | K1 上的固定版和 #7909 均依赖这项导入兼容处理；未证明其他后端需要。 |
| `patches/0003-EXPERIMENTAL-spacemit-mean-dim-k1-does-not-fix.patch` | ❌ 不可提交 | 能过编译但结果 NaN，保留为失败复现 |

固定版的失败记录在 `results/k1/ops_mean_k1_failure.json` 和
`results/k1/conv2d_vendor_failure.json`。两个已关闭 PR 的回归用例仍可在各自差异中查看；
PetVision 历史对照见 [#9773 数据](results/k1/mean_dim_pr_9773.json) 和
[#9823 数据](results/k1/conv2d_pr_9823.json)。

SpacemiT 的 [#7909](https://github.com/flagos-ai/FlagGems/pull/7909) 已合并
（[合并提交 `ec7835ee`](https://github.com/flagos-ai/FlagGems/commit/ec7835ee231c2bfbc9cec33b0b65a2c44c3a7b60)）。
该 PR 的卷积主要在 K3 上验证；本仓库的 K1 数据来自合并前快照 `093841066b595183b959be7664de788cd450ad21`。
原样导入因 CPU `libdevice` 没有 `hypot` 而失败；只给隔离副本打现有
[导入兼容补丁](patches/0001-triton-libdevice-hypot-compat.patch) 后，公共厂商入口
通过 `N=2` 及 PetVision `3×3` 热点的 FP64 对照，最大误差分别为 `9.89e-7` 和
`9.88e-5`。证据：[原样快照](results/k1/bmm_7909.json) ·
[仅修导入的快照](results/k1/bmm_7909_patched.json)。

#7909 的回归补丁适用于上述固定提交。针对不同样本的 FP32 批次，通过厂商 DEBUG
日志确认分派，再与原生 FP64 卷积参考比较两个样本；现有训练测试不会覆盖这条推理路径。
同一补丁在 #7909 上两项通过；用 `-o pythonpath=` 让 pytest 实际加载已安装的
#9823 对照版后，两项都因数值断言失败，分别有 `80/160` 个输出不匹配，最大误差约
`11.63`，都在第二个样本。该选择避免 pytest.ini 把快照 `src` 再插回导入路径。
见 [K1 回归记录](results/k1/conv2d_pr_7909_regression.json)。
补丁全文与 K1 实测已发到 [#7909 的讨论](https://github.com/flagos-ai/FlagGems/pull/7909#issuecomment-7095805058)，补丁未纳入合并提交。

**#7909 完整 PetVision：** 只替换 `conv2d`，其余运算保留原生。真实权重和测试图的
FP32 前向共执行 53 次厂商卷积：隐式 GEMM 20 次、1×1 BMM 33 次，未走通用或原生
卷积。Top-1 为 `Abyssinian`，37 类 logits 相对同机原生和 x86 的最大绝对误差分别为
`3.81e-6`、`7.63e-6`。

K1 上 8 线程、8 轮热态交替对照中，#7909 的中位耗时是原生的 **7.39 倍**，8 轮均
更慢。首次厂商前向含编译和调优约 460 秒，未纳入热态计时。仅验证了单图卷积范围，
这份结果不用于评价 #7909 的 K3 性能；K1 日常推理保留原生 PyTorch。

按 [FlagGems 贡献指南](https://github.com/flagos-ai/FlagGems/blob/master/docs/content/zh-cn/contribution/overview.md)
验收：回归测试调用公共 `flag_gems.conv2d`，以 `caplog` 校验厂商日志、以
`gems_assert_close` 校验整批输出；性能改动另外加 `benchmark/` 用例和同机基线。
再按 [PR 模板](https://github.com/flagos-ai/FlagGems/blob/master/.github/PULL_REQUEST_TEMPLATE.md)
如实附复现、测试和性能证据，通过规则检查及社区审查后再合并。

### `mean_dim` 的 K1 三路对照

在同一台 K1、同一套 Triton 和 PyTorch 上，分别用独立源码、进程和缓存执行公共
`flag_gems.mean_dim`。三路只应用同一 `hypot` 导入兼容补丁。日志和内核计数均确认
实际执行了 SpacemiT 的 Triton 内核；没有启用 #7909 的 RVISA 分支。
FP32 输入相同，与原生 FP64 逐元素对照（`atol=rtol=1e-5`）。

| 输入及归约维度 | 合并前主线不匹配元素 | #9773 最大绝对误差 | #7909 最大绝对误差 |
| --- | ---: | ---: | ---: |
| `(1, 2048, 8, 8)`，`[2, 3]` | 2048 / 2048 | `4.72e-8` | `4.72e-8` |
| `(2, 3, 513)`，`[2]` | 0 / 6 | `1.29e-8` | `1.66e-8` |
| `(513, 513)`，`[1]` | 513 / 513 | `2.11e-8` | `1.68e-8` |

两个 PR 在三个用例均有 0 个不匹配、0 个非有限值。合并前主线在 513 个输出行时
已错算，而只有 6 个输出行的长尾用例通过。#7909 在这套 K1 环境覆盖了 #9773 的
已验证修复范围；上游采用 #7909 的实现后，#9773 关闭，池化回归用例未随 #7909 合并。
三路源码版本、两次重复的结果和分派证据见 [原始记录](results/k1/mean_dim_overlap.json)。

从本仓库的 K1 副本根目录复现：

```bash
repo="$PWD"
work=$(mktemp -d)
mkdir "$work/src"
while read -r arm upstream head; do
  mkdir "$work/src/$arm"
  curl -fsSL "https://github.com/$upstream/archive/$head.tar.gz" -o "$work/src/$arm.tar.gz"
  tar -xzf "$work/src/$arm.tar.gz" -C "$work/src/$arm" --strip-components=1
done <<'REFS'
master flagos-ai/FlagGems 8376abdfe08bb0b28cab065ca2db6fdb6408d1c1
pr9773 LizhToGo/FlagGems cdb08f59d4e36510bf2c608f7aeac00f8c186830
pr7909 spacemit-com/spine-FlagGems 093841066b595183b959be7664de788cd450ad21
REFS
. "$HOME/petvision-k1/app/scripts/k1_env.sh"
python -B "$repo/scripts/k1_mean_dim_compare.py" --orchestrate --root "$work" \
  --patch "$repo/patches/0001-triton-libdevice-hypot-compat.patch" \
  --final "$work/mean_dim_overlap.json"
```

### 在 K1 复测历史卷积探针

从本仓库的 K1 副本根目录执行。以下命令用于已部署 #9823 与 Triton
`3.6.0+spacemit.b1` 的历史实验环境，临时输出和编译缓存写入新目录。

```bash
probes="$PWD/results/k1"
work=$(mktemp -d)
cd "$work"
. "$HOME/petvision-k1/app/scripts/k1_env.sh"
export TRITON_CACHE_DIR="$work/triton-cache" PYTHONDONTWRITEBYTECODE=1
python "$probes/k1_env_record.py"
python "$probes/bmm_stage_public_api.py"
python "$probes/bmm_stage_batch_probe.py"
TRITON_CACHE_DIR="$work/ir-cache" python "$probes/bmm_stage_ir.py"
python "$probes/bmm_stage_split.py"
python "$probes/bmm_stage_candidate.py"
```

复现 #7909 时，从其 [固定快照](https://github.com/spacemit-com/spine-FlagGems/archive/093841066b595183b959be7664de788cd450ad21.tar.gz)
解出源码，在新目录中运行 `PYTHONPATH="$snapshot/src:$PYTHONPATH" python "$probes/k1_7909_snapshot_probe.py"`，
其中 `snapshot` 是解压的源码目录。仅将 `patches/0001-triton-libdevice-hypot-compat.patch`
应用到另一份副本，再换一个工作目录重复同一命令，以分别保留原样和兼容版的结果。

### 在 K1 复测 #7909 回归与完整 PetVision

从本仓库的 K1 副本根目录执行。只读取已部署的权重、测试图和 x86 参考；
FlagGems 源码、调优数据库及编译缓存都留在本次临时目录。

```bash
repo="$PWD"
work=$(mktemp -d)
mkdir "$work/tmp"
head=093841066b595183b959be7664de788cd450ad21
curl -fsSL "https://github.com/spacemit-com/spine-FlagGems/archive/$head.tar.gz" \
  -o "$work/spine.tar.gz"
tar -xzf "$work/spine.tar.gz" -C "$work"
snapshot="$work/spine-FlagGems-$head"
patch -p1 -d "$snapshot" < "$repo/patches/0001-triton-libdevice-hypot-compat.patch"
patch -p1 -d "$snapshot" < "$repo/patches/0004-tests-spacemit-conv2d-batched-inference.patch"
. "$HOME/petvision-k1/app/scripts/k1_env.sh"
export PYTHONPATH="$snapshot/src:$PETVISION_K1/app" PYTHONDONTWRITEBYTECODE=1
export FLAGGEMS_CACHE_DIR="$work/flaggems-cache" TRITON_CACHE_DIR="$work/triton-cache"
export TMPDIR="$work/tmp"
unset FLAGGEMS_DB_URL
(
  cd "$snapshot"
  python -m pytest tests/test_conv2d.py -k batched_inference_spacemit -q -p no:cacheprovider
)
python "$repo/scripts/k1_conv2d_model_ab.py" --flaggems-src "$snapshot/src" \
  --threads 8 --warmup 2 --pairs 8 \
  --weights "$PETVISION_K1/private/best_slim.pt" \
  --image "$PETVISION_K1/private/Abyssinian_201.jpg" \
  --x86-logits "$PETVISION_K1/private/x86_image_logits.json" \
  --out "$work/conv2d_pr_7909_model.json"
```

### #7909 卷积热点：按真实输入形状计时

同一台 K1、Triton `3.6.0+spacemit.b1`、8 个 PyTorch 线程。用真实权重和同一张图做
一次原生前向，按形状、步幅、布局及卷积参数将 53 层分成 23 组，每组用一份真实
输入和权重做两次预热、四轮交替 A/B。23 组均追踪到与整模记录一致的厂商内核，
无卷积回退；输出均为有限 FP32，与同机原生的最大绝对误差为 `2.29e-5`。

| 路径 | 整模调用数 | 原生加权估算 | #7909 加权估算 | 占额外耗时 |
| --- | ---: | ---: | ---: | ---: |
| 隐式 GEMM | 20 | 0.868 s | 10.544 s | 79.2% |
| 1×1 BMM | 33 | 1.344 s | 3.884 s | 20.8% |

以上是每组中位数乘整模调用次数后求和的**仅卷积估算**，含单次调用的分配和启动，
不含编译、调优或模型其他算子；不能与上轮整模中位数直接相减。
首选优化形状是 `layer3` 重复 5 次的 3×3 隐式 GEMM：输入 `(1, 256, 16, 16)`、
权重 `(256, 256, 3, 3)`、stride 1、padding 1，单次 `19.60 ms → 433.26 ms`
（原生 → #7909），贡献约 `2.068 s` 的估算差值。单次差距最大的则是 7×7 stem，
`142.60 ms → 1645.32 ms`。本次未更改内核，也未验证新的性能优化。

延用上一节的隔离环境和 `snapshot`、`repo`、`work` 变量：

```bash
python -B "$repo/scripts/k1_conv2d_shape_ab.py" --flaggems-src "$snapshot/src" \
  --threads 8 --warmup 2 --pairs 4 \
  --weights "$PETVISION_K1/private/best_slim.pt" \
  --image "$PETVISION_K1/private/Abyssinian_201.jpg" \
  --model-evidence "$repo/results/k1/conv2d_pr_7909_model.json" \
  --out "$work/conv2d_pr_7909_shape_ab.json"
```

[逐组原始样本、分派与数值检查](results/k1/conv2d_pr_7909_shape_ab.json)。

## 7. K1 部署（保留，供验收）

部署目录为 `$HOME/petvision-k1`。

| 路径 | 内容 | 保留 |
| --- | --- | --- |
| `venv/` | 已装 torch/torchvision/triton/FlagGems | ✅ |
| `app/` | `petvision_forward.py`、`flagos_env.py`、`scripts/` | ✅ |
| `FlagGems/` | 固定版源码（含 hypot 兼容） | ✅ |
| `libs/root/usr/lib/riscv64-linux-gnu/` | sleef/openmp/numa | ✅ |
| `private/best_slim.pt` | 94,647,883 B，320 个 state 项，`weights_only=True` 可读 | ✅ |
| `private/Abyssinian_201.jpg` | 验收图（46,667 B，不入 Git） | ✅ |
| `private/x86_seed0_logits.json`、`private/x86_image_logits.json` | x86 参考 | ✅ |
| `triton-cache/` | JIT 缓存 | ✅ |
| `results/k1/` | 板端原始 JSON | ✅ |

从空环境复现时，先在 x86 的课设 PyTorch 环境中设置 `PETVISION_ORIGINAL_WEIGHTS`
和 `PETVISION_IMAGE`，分别指向本人训练的 `raw/best.pt` 和测试图 `Abyssinian_201.jpg`。
在本仓库根目录生成部署文件：

```bash
python - "$PETVISION_ORIGINAL_WEIGHTS" <<'PY'
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
fields = ("model_state", "class_names", "architecture", "image_size", "mode", "precision", "epoch")
torch.save({key: checkpoint[key] for key in fields}, "best_slim.pt")
PY
python petvision_forward.py --backend torch --threads 1 --weights best_slim.pt \
  --image "$PETVISION_IMAGE" --save-logits x86_image_logits.json --out results/x86_reference
```

将 `best_slim.pt`、测试图和 `x86_image_logits.json` 放入板端 `private/`。固定种子输入的参考值使用
本仓库的 `results/local_x86_cpu_20261122/model/logits.json`。

在板端准备验收脚本：

```bash
export PETVISION_K1="$HOME/petvision-k1"
export PETVISION_REPO="/path/to/petvision-flagos-riscv"
cp "$PETVISION_REPO/scripts/k1_ops_check.py" "$PETVISION_K1/app/scripts/k1_ops_check.py"
cp "$PETVISION_REPO/petvision_forward.py" "$PETVISION_K1/app/petvision_forward.py"

```

<details>
<summary>历史复现：已关闭的 #9823 单图实验</summary>

仅在专用实验部署中执行；这些命令会替换该环境的 FlagGems，且 #9823 多批次卷积已知错算。

```bash
git -C "$PETVISION_K1/FlagGems" fetch https://github.com/LizhToGo/FlagGems.git \
  spacemit-conv2d-two-kernel
git -C "$PETVISION_K1/FlagGems" checkout --detach \
  5481b6a3e84d1a5a5bb4087cf9a9f28ae88d1335
git -C "$PETVISION_K1/FlagGems" apply \
  "$PETVISION_REPO/patches/0001-triton-libdevice-hypot-compat.patch"
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 "$PETVISION_K1/venv/bin/python" -m pip install \
  --no-deps --no-build-isolation "$PETVISION_K1/FlagGems"

cd "$PETVISION_K1/app" && . scripts/k1_env.sh
python scripts/k1_ops_check.py --only conv2d --out /tmp/k1_conv2d_pr
cd "$PETVISION_K1/FlagGems" && python -m pytest tests/test_conv2d.py -k spacemit -q
cd "$PETVISION_K1/app"
python petvision_forward.py --backend flag_gems --enable-ops conv2d \
  --require-vendor spacemit --threads 8 --warmup 1 --repeat 3 \
  --weights ../private/best_slim.pt --image ../private/Abyssinian_201.jpg \
  --reference-logits ../private/x86_image_logits.json \
  --out /tmp/k1_petvision_conv2d_pr

```

</details>

在已部署环境中验收：对照原生 PyTorch 与仅启用厂商 softmax 的路径。

```bash
cd "$PETVISION_K1/app" && . scripts/k1_env.sh
python scripts/k1_ops_check.py --only softmax --out /tmp/k1_accept_ops
python petvision_forward.py --backend torch --threads 8 --warmup 1 --repeat 5 \
  --weights ../private/best_slim.pt --image ../private/Abyssinian_201.jpg \
  --reference-logits ../private/x86_image_logits.json \
  --out /tmp/k1_accept_native
python petvision_forward.py --backend flag_gems --enable-ops softmax --threads 8 \
  --warmup 1 --repeat 5 --weights ../private/best_slim.pt \
  --image ../private/Abyssinian_201.jpg \
  --reference-logits ../private/x86_image_logits.json \
  --out /tmp/k1_accept_softmax
python scripts/k1_ab_model.py --threads 8 --pairs 10 --weights ../private/best_slim.pt \
  --image ../private/Abyssinian_201.jpg --out /tmp/k1_ab_image.json
cd "$PETVISION_K1/FlagGems" && python -m pytest tests/test_softmax.py -k 37_class_logits -q
```

## 8. 验证范围

本次运行覆盖 PetVision 的最终 ResNet-50 分类路径。原始测量位于 `results/k1/`，
源权重和测试图由使用者在私有目录中提供。
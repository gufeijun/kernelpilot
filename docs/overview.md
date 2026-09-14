# KernelPilot 项目概览

![KernelPilot：从 Kernel 声明、自动调优到运行时分发](./assets/kernelpilot-overview.png)

KernelPilot（Python 包名为 `kpilot`）是一个面向 Triton、TileLang 等 Kernel DSL 的自动调优与运行时分发框架。项目希望让 Kernel 作者只需通过 `@kpilot.kernel` 声明静态参数、超参数、候选配置和分发维度，即可把配置搜索、结果持久化以及运行时选路交给框架处理。

> 当前项目处于早期开发阶段。声明与校验、Kernel 抽象、设备检测、benchmark、多进程调优和 dispatcher 主流程已经建立；backend、磁盘配置存储和规则索引仍待完成，因此暂不具备完整的端到端可用性。

## 项目背景

一个高性能 Kernel 通常包含许多不会直接改变计算语义、却会显著影响性能的超参数。例如矩阵乘 Kernel 中的 tile size、block size、warp 数量、pipeline stage 数量以及数据布局，都会改变并行度、访存模式、寄存器使用量和硬件利用率。

这些超参数之间相互影响，很难仅靠经验一次选出最优组合。工程上通常先定义一组候选配置，再针对具体输入和硬件反复 benchmark，通过搜索选出延迟最低的配置，也就是 autotune。问题在于，最优配置不只取决于 Kernel 本身，还取决于输入 shape、硬件平台、设备架构乃至具体设备型号。因此，“如何搜索配置”只是第一步，“如何描述、保存并在线选择配置”同样重要。

## 问题与挑战

### 1. Kernel 生态缺少统一的 autotune 与配置抽象

实际项目可能同时使用 Triton、TileLang、CUDA，以及不同加速器厂商提供的 Kernel 编程接口。它们的编译、launch 和 benchmark 方式各不相同，autotune 能力也不一致：有的框架内置了有限的搜索接口，有的需要开发者自己组织候选配置与测量流程。

这使得团队很难用一种直观、统一的方式表达“哪些是静态参数、哪些是待搜索超参数、候选配置有哪些、一个配置适用于什么输入”。每接入一种语言或硬件平台，都可能需要重新编写一套调优和配置管理代码。

KernelPilot 希望提供与具体 Kernel DSL 解耦的统一抽象：用 `KernelSpec` 描述 Kernel，用 `static args` 描述实例化条件，用 `hyper args` 描述待搜索配置，用 `dispatch rules` 描述配置的适用范围，再由 backend 适配 Triton、TileLang、CUDA 等不同实现。

### 2. 离线开发与线上部署使用两套代码

常见流程是开发阶段单独编写调优脚本，离线跑完一批 shape 后，把最优配置手工复制到线上代码，再写一组 `if/elif` dispatcher。调优程序和生产程序不是同一条执行路径，配置数据也被固化成业务代码，容易出现调优结果更新了、线上分支却没有同步的问题。

这种方式在异构硬件环境下尤其难维护。不同加速器需要不同配置；即使是同一种加速器，不同架构的最优超参数也可能完全不同；即使架构相同，不同设备型号仍可能因为计算单元、内存系统或容量差异而需要重新选择配置。最终，手写 dispatcher 会快速膨胀为硬件、型号、shape 和 Kernel 参数的多层条件组合，验证、更新和回滚都非常痛苦。

KernelPilot 希望让开发和部署共用同一个 Kernel 声明与 dispatcher：开发时由同一套代码产生调优结果并写入 `ConfigStore`，部署时再由同一套代码根据设备和输入读取配置。配置是可替换的数据，而不是写死在业务代码中的控制流。

### 3. 通用 shape 集合无法覆盖真实业务输入

预先提供一组“常见 shape”只能覆盖基准测试，未必符合具体业务的数据分布。不同业务的 batch size、sequence length、矩阵维度和边界 shape 都可能不同；即使两个业务调用相同的 Kernel，它们真正高频的输入区域也可能完全不重合。

因此，框架需要允许用户定义自己的 dispatch 维度和 shape 区间，而不能只接受一组框架预置的离散 shape。KernelPilot 使用 `ExactRule`、`RangeRule` 和 `AnyRule` 表达精确值、区间与兜底范围，并按照规则特异性选择配置。进一步地，项目希望能够根据真实输入分布和 benchmark 结果自动发现合理的区间边界，减少人工切分范围的负担；这部分目前仍属于规划能力。

### 4. CUDA Graph bucket 为业务特化带来断层

许多在线推理和训练场景会使用 CUDA Graph。一个 graph capture bucket 中的 `batch_size`、`sequence_length` 等维度通常是常量，这意味着 Kernel 理论上可以针对这些确定值进行编译期 specialize，并为每个 bucket 选择更合适的超参数。

但算子往往由基础设施或算子团队提前开发，真正的 bucket 划分却掌握在业务团队手中。要求业务团队按照底层 Kernel 的实例化变量重新组织部署并不现实；反过来，如果预开发的算子只能提供一份通用实现，就无法利用线上 bucket 已经固定的 shape 信息，最终性能可能不是最优。

KernelPilot 通过 `dispatch_key_fn` 从真实 launcher 参数中提取业务关心的维度，并将 `ExactRule` 对应的值暴露给 Kernel factory。这样，算子作者仍维护同一份 Kernel 声明，业务团队只需描述实际 bucket 或输入范围，框架即可在构建 launcher 时利用 specialize 信息，并为不同 bucket 选择各自的配置。

## KernelPilot 的处理方式

KernelPilot 将上述问题拆成四个相对独立的阶段：

1. **声明**：用装饰器描述 Kernel factory、参数角色和候选配置；
2. **调优**：为每个 dispatch case benchmark 候选配置，并选出最优项；
3. **存储**：按 Kernel、backend、设备、静态参数和 dispatch rule 保存配置；
4. **分发**：在运行时从输入提取 dispatch key，匹配规则并调用对应 launcher。

这四个阶段由同一份 Kernel 定义连接，使 autotune、配置持久化和线上 dispatch 不再是彼此独立的脚本。项目当前使用 Apache-2.0 许可证，目标是在课程协作完成后进一步整理为开源项目。

## 参数角色与生命周期

KernelPilot 把影响 Kernel 实例化和选择的值分为 `static param`、`dispatch param` 和 `hyper param`。三者最重要的区别不是 Python 类型，而是**值的来源、绑定时机和用途**。

| 参数角色 | 值由谁提供 | 绑定时机 | 是否是 Kernel factory 的形参 | 主要用途 |
| --- | --- | --- | --- | --- |
| `static param` | 用户或其默认值 | 创建 `KernelHandle` 时 | 是 | 描述一个长期不变的 Kernel 实例化条件 |
| `dispatch param` | `dispatch_key_fn` 从 launcher 的运行时输入中提取 | 每次调用 `KernelHandle` 时 | 否 | 匹配当前输入应使用的 dispatch rule 和 launcher |
| `hyper param` | 默认值、`ConfigStore` 或 autotune | 构建具体 launcher 时 | 是 | 控制 Kernel 实现策略，也是 autotune 的搜索目标 |

它们在一次调用中的关系如下：

```text
创建 handle                     调用 handle                         构建并执行 launcher
──────────────                  ───────────────────────             ─────────────────────
用户提供 static args  ───────▶  dispatch_key_fn(*args, **kwargs)  ─▶  根据 dispatch args
                                  提取 dispatch args                  选择 hyper args
static args 在 handle 内复用  ───────────────────────────────────▶  factory(static, hyper)
                                                                      │
运行时输入 *args/**kwargs  ─────────────────────────────────────────▶ launcher(*args, **kwargs)
```

代码中的 `Parameter` 表示参数定义（名称、类型和默认值），`Argument` 表示已经绑定的具体值。一个 Kernel factory 的全部形参必须且只能被归类为 static 或 hyper；dispatch param 在 `dispatch_meta` 中单独声明，并且不能与前两类参数重名。

### Static param：确定 Kernel 实例的稳定条件

Static param 是用户在调用 `KernelSpec`、创建 `KernelHandle` 时提供的参数。例如 GEMM 中的 `N`、`K`，或者数据类型、布局模式等在一个 handle 生命周期内不变的属性：

```python
kernel = gemm(N=4096, K=4096)
```

`N` 和 `K` 会被绑定到该 handle。后续多次执行 `kernel(a, b, out)` 时不再重复传入。它们会参与 `KernelHandle` 的缓存键，并在 Kernel factory 构建 launcher 时传入。

Static param 可以有默认值；没有默认值时，创建 handle 必须显式提供。这里的 “static” 表示它对当前 handle 保持稳定，并不自动等同于某种 DSL 中的 `constexpr`，最终如何使用仍由 Kernel factory 和 backend 决定。

### Dispatch param：描述当前运行时输入

Dispatch param 不出现在 Kernel factory 的参数列表中，也不是用户创建 handle 时显式传递的配置项。它由 `dispatch_key_fn` 在每次 launcher 调用时，从真实的 `*args` 和 `**kwargs` 中提取：

```python
dispatch_meta = (
    ("M", "B"),
    lambda x, weight, out: (x.shape[0], x.shape[1]),
)
```

这里 `dispatch_key_fn` 的参数签名与最终 launcher 相同，返回值顺序必须与 `("M", "B")` 一致。当前实现要求每个 dispatch value 都是严格的 `int`，不接受 `bool` 或其他 primitive 类型。

Dispatcher 使用这些值匹配 `ExactRule`、`RangeRule` 或 `AnyRule`，从而选择 launcher。参数顺序也参与规则优先级判断：当两个 case 的规则特异性相当时，排在前面的 dispatch param 具有更高优先级。

Dispatch param 通常只用于选择 launcher，不会直接传给 Kernel factory。如果某个值命中了 `ExactRule`，factory 可以在构建 launcher 时通过 `kpilot.get_specialized_value("M")` 读取这个确定值；没有精确 specialize 时返回 `None`。

### Hyper param：由框架选择的性能配置

Hyper param 是会改变 Kernel 实现方式和性能、但通常不改变计算语义的参数，例如 `BLOCK_M`、`BLOCK_N`、`num_warps`。它出现在 Kernel factory 的形参中，却不由最终用户在调用 launcher 时传入。

根据 `KPILOT_TUNE_MODE` 和 `KPILOT_TUNE_SAVE_MODE`，hyper args 可以来自以下三种途径：

1. `ConfigStore` 中与设备、static args 和 dispatch rule 对应的已有配置；
2. 对 `configs` 中的候选组合进行 autotune 得到的最优配置；
3. 无可用配置且允许回退时，每个 hyper param 的默认值。

每个 hyper param 都必须定义一个非 `None` 默认值，且每个候选 config 必须按声明顺序覆盖全部 hyper params。确定 hyper args 后，KernelPilot 调用 `factory(**static_args, **hyper_args)` 构建 launcher，用户最终只需要向 launcher 传入真实 tensor 或其他运行时输入。

以 GEMM 为例，三类参数可以这样理解：

```text
static:   N=4096, K=4096              创建 handle 时确定
dispatch: M=128                       每次从输入 a.shape[0] 提取
hyper:    BLOCK_M=64, BLOCK_N=32,     根据设备和 M 对应的规则选择
          BLOCK_K=32, num_warps=8
```

因此，`static param` 决定“这是哪个 Kernel 实例”，`dispatch param` 决定“这次输入应走哪条规则”，`hyper param` 决定“这条规则下采用哪种性能配置”。

## 使用案例

下面的示例展示目标 API 及当前已经确定的参数模型。由于 backend 和 `DiskConfigStore` 尚未实现，示例用于说明接口设计，暂时不能作为完整的可运行程序。

### 1. 声明 Kernel factory

推荐使用 `StaticVar` 和 `HyperVar` 标注参数角色：

```python
import kpilot as kp


@kp.kernel(
    name="triton_gemm",
    backend="triton",
    configs=(
        (32, 32, 32, 4),
        (64, 32, 32, 8),
        (64, 64, 32, 8),
    ),
    dispatch_meta=(("M",), lambda a, b, out: (a.shape[0],)),
)
def gemm(
    N: kp.StaticVar[int],
    K: kp.StaticVar[int],
    BLOCK_M: kp.HyperVar[int, 32],
    BLOCK_N: kp.HyperVar[int, 64],
    BLOCK_K: kp.HyperVar[int, 32],
    num_warps: kp.HyperVar[int, 4],
):
    # 在这里定义 Triton 或 TileLang kernel。
    # factory 接收静态参数和框架选出的超参数，返回真正面向运行时输入的 launcher。
    def launcher(a, b, out): ...

    return launcher
```

同一个 factory 也支持 primitive 风格，即使用普通的 `int`、`float`、`str`、`bool` 注解，并在装饰器中显式传入 `static_params` 与 `hyper_params`。两种风格不能混用；无论采用哪种写法，三类参数的绑定时机和职责都保持不变。

### 2. 预先声明 dispatch cases

已知需要支持的输入范围时，可以提前给出 dispatch cases。每个 case 同时提供匹配规则和一组用于调优的真实输入：

```python
from kpilot.dispatch.case import CallArgs
from kpilot.dispatch.rule import ExactRule, RangeRule


def inputs_for_small_m():
    return CallArgs(args=(a_small, b_small, out_small))


def inputs_for_large_m():
    return CallArgs(args=(a_large, b_large, out_large))


kernel = gemm(
    N=4096,
    K=4096,
    dispatch_cases=(
        kp.DispatchCase(
            rules={"M": ExactRule(128)},
            autotune_argument_provider=inputs_for_small_m,
        ),
        kp.DispatchCase(
            rules={"M": RangeRule(lower=129, upper=4096)},
            autotune_argument_provider=inputs_for_large_m,
        ),
    ),
)

kernel(a, b, out)
```

`PreloadedKernelDispatcher` 会先尝试从 `ConfigStore` 精确读取每个 case 的配置；缺失时是否调优由环境变量控制。获得配置后，框架为 case 构建 launcher 并加入内存索引，运行时不再访问配置存储。

### 3. 运行时按需匹配

如果创建 handle 时不提供 `dispatch_cases`，`CachingKernelDispatcher` 会在首次遇到一组 dispatch args 时调用 `ConfigStore.match()`：

```python
kernel = gemm(N=4096, K=4096)

# 首次遇到该类输入：访问 ConfigStore，并缓存匹配到的规则与 launcher。
kernel(a, b, out)

# 后续命中同一规则：直接从内存索引选择 launcher。
kernel(a2, b2, out2)
```

这种模式适合运行时输入范围无法提前枚举，但配置存储中已经存在相应规则的场景。当前设计中，该路径只负责 eager lookup 和缓存，不会触发自动调优。

### 4. 获取 specialize 值

当某个 dispatch 参数通过 `ExactRule` 精确匹配时，Kernel factory 可以在构建 launcher 的过程中读取 specialize 值：

```python
import kpilot as kp


specialized_m = kp.get_specialized_value("M")
if specialized_m is not None:
    # 为确定的 M 生成 specialize launcher。
    ...
```

对于 `RangeRule`、`AnyRule`，或者当前不在 specialization context 中时，该 API 返回 `None`。specialization context 使用线程局部状态，并明确禁止嵌套。

## 实现概览

```mermaid
flowchart LR
    U[用户定义 Kernel factory] --> A[@kpilot.kernel]
    A --> S[KernelSpec<br/>校验并固化声明]
    S --> H[KernelHandle<br/>绑定 static args]
    H -->|无 dispatch_key_fn| D[默认 hyper args launcher]
    H -->|提供 dispatch cases| P[PreloadedKernelDispatcher]
    H -->|未提供 dispatch cases| C[CachingKernelDispatcher]
    P --> G[ConfigStore.get]
    G -->|命中配置| I[DispatchIndexer]
    G -->|配置缺失且允许调优| T[多进程 Tuner]
    T --> B[Platform benchmark]
    T --> Q[ConfigStore.put]
    T --> I
    C --> M[ConfigStore.match]
    M --> I
    I --> L[Kernel launcher]
```

### API 与参数模型

- `kpilot/api.py` 实现 `@kpilot.kernel`，负责冻结用户输入、解析 postponed annotations，并校验参数分类、类型、默认值和候选配置。
- `kpilot/kernel/parameter.py` 定义 `Parameter` 与已经绑定值的 `Argument`，并严格区分 `bool` 和 `int`。
- `kpilot/type.py` 定义声明式的 `StaticVar[T]`、`StaticVar[T, default]` 和 `HyperVar[T, default]`。
- `kpilot/kernel/spec.py` 保存不可变的 Kernel 声明，绑定 static args，并按 static args 与 dispatch cases 缓存 `KernelHandle`。

Kernel factory 只接收 static args 和 hyper args，并返回接收实际 tensor/input 的 launcher。这样，用户调用 launcher 时不需要显式传递框架选出的 hyper args。

### Dispatch 规则与 launcher

- `ExactRule` 表示精确值；
- `RangeRule` 表示整数闭区间或开区间；
- `AnyRule` 是兜底规则；
- `DispatchCase` 把一组规则和 `autotune_argument_provider` 组合起来；
- `DispatchIndexer` 负责按规则特异性选择最佳 launcher。

计划中的匹配优先级是：`ExactRule` 高于 `RangeRule`，`RangeRule` 高于 `AnyRule`。多个参数无法全部精确匹配时，先比较 exact rule 的数量，再按 dispatch 参数顺序比较；仍相同时再以同样方式比较 range rule，最后使用插入顺序稳定决胜。

### 配置存储

`ConfigStore` 抽象出三个并发安全操作：

- `get()`：用一组明确的 dispatch rules 精确读取 hyper args；
- `put()`：保存调优结果及延迟、benchmark 方法等元数据；
- `match()`：用运行时 dispatch args 查找最佳规则和相应 hyper args。

默认实现规划为 `DiskConfigStore`，使用 JSON 文件持久化，并通过以下环境变量控制路径：

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `KPILOT_HOME` | `~/.kpilot` | KernelPilot 管理文件的根目录 |
| `KPILOT_CONFIG_PATH` | `$KPILOT_HOME/config` | 按顺序搜索配置的一个或多个目录 |
| `KPILOT_CONFIG_WRITE_DIR` | 与 `KPILOT_CONFIG_PATH` 相同 | 配置写出目录 |

用户也可以在第一次访问 store 前调用 `kpilot.setup_config_store()` 注入自定义实现。全局 store 只能初始化一次。

### 自动调优

预加载 dispatcher 根据下列环境变量决定缺失配置时的行为：

| 环境变量 | 可选值 | 行为 |
| --- | --- | --- |
| `KPILOT_TUNE_MODE` | `off` / `on_miss` / `force` | 从不调优、仅缺失时调优、无条件重新调优 |
| `KPILOT_TUNE_SAVE_MODE` | `off` / `create_only` / `overwrite` | 不保存、仅创建、允许覆盖已有配置 |
| `KPILOT_DISABLE_DEFAULT_HYPER_ARGS` | `true` / `false` | 缺少配置或规则时是否禁止回退到默认超参数 |

`tune_kernel()` 使用 `multiprocessing` 的 `spawn` 模式启动 worker，并通过共享任务队列分发 dispatch cases。worker 数量不超过当前设备数量，每个 worker 固定绑定一个 `device_id`，从而保证同一轮调优中一张设备只被一个 worker 独占。运行时输入先转移到 CPU 形成可传输状态，再由对应 worker 恢复到当前设备。

### 平台与 benchmark

平台注册表按照优先级探测运行环境，目前包含 CPU、NVIDIA GPU、AMD GPU、Intel XPU、华为 NPU、寒武纪 MLU、Google TPU、Apple GPU 和阿里 PPU 的平台描述。

根据平台能力，benchmark 支持四类计时路径：

- wall-clock：测量调用方观察到的端到端时间；
- device event：排除大部分 Python wall-clock 开销；
- graph replay：测量稳定状态下的 graph replay；
- XLA compile：用于 TPU 的编译执行路径。

## 当前限制与 TODO

### P0

- [ ] 实现 `DispatchIndexer.insert()` 与 `lookup()`，覆盖优先级、参数顺序和稳定 tie-break；
- [ ] 实现 JSON 格式的 `DiskConfigStore`，包括 `get()`、`put()`、`match()`、多目录读取和写出策略；
- [ ] DispatchIndexer、DiskConfigStore C++扩展性能优化，优化eager模式性能
- [ ] 针对triton+gpu调通最小案例

### P1

- [ ] 为 tuner worker 增加崩溃、挂起和提前退出检测，避免主进程永久等待结果；
- [ ] cuda jit
- [ ] 多卡算子autotune支持
- [ ] kpilot算子支持自动生成if/else dispatch代码(生成的代码不需要依赖kpilot)，这样eager模式kpilot开销可消除
- [ ] 支持运行一遍正常业务代码，自动获取业务的合适dispatch区间，并且tune
- [ ] tests/eaxmples支持
- [ ] sglang/vllm集成 + 端到端推理性能测试
- [ ] 多平台验证，GPU/TPU/XPU/NPU/MLU/PPU/APPLE

## 项目定位

KernelPilot 当前优先解决的是“用统一声明描述 Kernel 配置空间，并把配置选择从业务调用中移走”。它不会替代 Triton 或 TileLang，也不试图成为通用图编译器；backend 负责生成 Kernel，KernelPilot 负责围绕 Kernel 组织调优、配置管理和运行时分发。

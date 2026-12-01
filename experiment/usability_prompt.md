# KernelPilot 易用性对比实验 Prompt

请为 KernelPilot 制作一个用于学术 poster 的易用性对比实验。先阅读项目当前 API、examples 和配置管理实现，再完成可运行的对照代码、统计脚本和展示材料。

目标是展示：对于同一个 kernel，KernelPilot 可以统一离线 autotuning、配置持久化和运行时分发，减少用户需要手写和维护的代码。

目标用户是 kernel 开发者。衡量他们写完 GPU 计算代码后，为接入搜优与部署还需要维护多少代码，以及换一个 kernel 家族或 DSL 后能复用多少设施。

同时与 SGLang、vLLM 已有的搜优与配置管理机制比较易用性：重点验证 KernelPilot 能否把针对特定 kernel 家族的管理逻辑，统一为可复用的参数、搜优空间和分发声明。不要将对方已经提供的自动化能力当成缺失功能。

## 一、对照实验

使用同一份 Triton GEMM 计算实现，构建两个版本。

### Triton + manual launcher

- 离线对指定 shape 搜优。
- 获取并导出最佳配置。
- 运行时使用手写的配置表和分发逻辑。
- 支持 exact、range 和 fallback。
- 离线搜优和运行时部署是两个入口。
- 可以用脚本生成最佳配置常量，不要求人工复制；生成代码和生成脚本需要分别统计。

### KernelPilot

- 使用项目当前公开 API。
- 使用相同的候选配置、测试输入和分发规则。
- 离线搜优后自动保存，运行时加载并分发。
- 不手写最佳配置表。
- 沿用项目现有的离线搜优和运行时使用方式。

GEMM 的 M 是 dispatch 参数，N、K 是 static 参数。请根据实际 API 选择有效的 exact/range/any 声明，不要臆造接口。

### SGLang、vLLM 真实案例

除上述受控案例外，分别选择 SGLang、vLLM 中一个现有的 Triton kernel 搜优与部署流程，优先考虑 block-FP8 GEMM。固定上游 commit，阅读实际源码，记录 kernel、搜优脚本、配置格式和运行时加载入口。

对每个框架单独做原实现与 KernelPilot 接入后的成对比较，保留相同 GPU 计算实现、候选空间、输入和正确性标准。不要把三个框架中的不同 kernel 实现直接当成等价的代码量对照。

SGLang 的初始参考入口（实际路径需按固定版本核实）：

- [离线搜优脚本](https://github.com/sgl-project/sglang/blob/main/benchmark/kernels/quantization/tuning_block_wise_kernel.py)。
- [FP8 GEMM 与配置读取、选择逻辑](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/fp8_kernel.py)。
- [配置格式说明](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/configs/README.md)。

vLLM 的入口需独立核实，不预设它与 SGLang 完全相同。若固定版本没有所选 kernel 的完整离线搜优流程，如实报告，并选择另一个有代表性的现有案例；不要编造基线。

## 二、公平性要求

- 两边共享 GPU 计算代码，避免 kernel 实现差异。
- 两边使用相同的输入、候选空间、精度和正确性标准。
- 原生版本应简洁、合理：exact 可以用字典，range 可以用分支，不要故意堆砌低质量代码。
- 核实当前 Triton 的 autotune 缓存能力，不要声称 Triton 无法持久化配置，或者必须 hardcode。
- 明确本实验基线是“离线搜优 + 手写部署配置”的实现方式，不代表所有 Triton 用法。
- SGLang、vLLM 的真实案例必须尊重其已有的搜优、JSON 加载、共享工具和配置选择能力，不要为了比较而改为手工 hardcode。
- 区分已有代码的阅读或维护范围、实际需要修改的代码，以及全新接入代码。不能把对方所有现有基础设施行数算成用户新增成本，却完全忽略它们的复用能力。
- KernelPilot 的声明、包装和接入代码全部计入用户侧代码量。
- 不虚构测量数据。没有 GPU 时完成静态统计和可运行脚本，并明确哪些结果尚未验证。

## 三、实验内容

### A. 初始实现成本

分别统计：

- 共同的 GPU 计算代码。
- 搜优空间和测试输入代码。
- 离线搜优驱动代码。
- 配置导出、保存和读取代码。
- 运行时最佳配置与分发代码。
- 其他接入代码。

报告非空、非注释代码行数。共同代码单列，不计入主要的“用户侧管理代码”指标。手写源码、生成代码和配置数据分别统计，不要混为一个数字。所有本实验新增的辅助模块都必须计入，不能把代码移到工具文件后排除。

### B. Dispatch case 数量扩展

固定一组 (N, K)，构建包含 1、4、8、16 个有效 dispatch case 的版本。多个 case 的版本覆盖 exact、range 和 fallback；单 case 版本使用 fallback。两边使用语义相同的规则和匹配优先级。

统计随 case 数量变化的：

- 用户手写管理代码行数。
- 运行时 launcher 代码行数。
- 手工维护的最佳配置数量。
- 部署配置数据量。

KernelPilot 的 case 声明也必须计入。如果使用生成脚本构建这些版本，明确区分实验生成器与实际用户需要维护的代码。不要把自动生成的重复文本当成用户必须手写的代码。

### C. 维护成本

在初始版本上实际完成以下修改，并保留可审查的 diff：

1. 新增一个热点 exact shape，重新搜优并部署。
2. 保持规则不变，重新搜优得到新配置并部署。
3. 新增一组 static 参数 (N, K)，为该组合搜优并部署。

比较：

- 需要修改的源码位置。
- 手写代码增删行数。
- 是否需要修改运行时 launcher。
- 搜优结果如何进入部署。

重新搜优后的配置变化需要有实际结果支撑；如果当前环境无法搜优，可以用明确标记的示例配置演示更新流程，不能将其当成实测结果。

不要把执行命令次数等同于人工开发时间，也不要推断“开发效率提高几倍”。

### D. Static 参数组合数量扩展

以 GEMM 为例，M 是 dispatch 参数，N、K 是 static 参数。每组 (N, K) 使用相同的 M dispatch 规则，但独立搜优、保存和选择最佳配置。

固定每组 static 参数对应的 dispatch case 数量，分别测试 1、4、8、16 组 (N, K)。选择合理的模型投影维度，说明选择依据，并在两边使用相同的组合。

比较：

- 用户手写管理代码行数。
- 运行时配置选择代码行数。
- 最佳配置记录数量及配置数据量。
- 新增一组 (N, K) 时需要修改的源码位置和代码行数。
- 是否需要修改 launcher，才能正确加载该组合的搜优结果。

原生 Triton 基线允许用 (N, K) 索引嵌套字典或配置表，不要为每个组合机械复制 if/else。KernelPilot 使用已有的 static 参数配置隔离机制，不额外实现一套管理逻辑。

区分以下三类内容：

1. 用户维护的程序逻辑。
2. 用户声明的 static 参数组合和搜优输入。
3. 搜优自动生成的配置数据。

两边的最佳配置数据量通常都会随 static 组合数量增长。要验证的是 KernelPilot 是否减少了额外的配置组织、结果同步和运行时选择逻辑，而不是声称消除了配置数据增长。

### E. 两个维度同时扩展

增加一个交叉表：横轴为 static 参数组合数量 1、4、16，纵轴为每组对应的 dispatch case 数量 1、4、16。

每格报告两边的用户手写管理代码行数和最佳配置记录数。区分声明数据增长与程序逻辑增长，不要预设原生版本的手写代码一定按两个维度的乘积增长。

这些静态代码统计不要求每个组合都进行昂贵的 GPU 搜优。明确标记哪些组合实际验证了完整的“搜优 → 保存 → 新进程加载 → 正确执行”流程，哪些仅完成静态统计。

### F. 与 SGLang、vLLM 搜优机制的易用性对比

先追踪每个真实案例的完整流程：定义候选配置、生成输入、搜优、保存、加载、运行时选择以及 fallback。确认哪些逻辑是共享设施，哪些是 kernel 家族专用实现。结论限定于已检查的版本和案例，不将局部观察扩大为“所有 kernel 都要从零实现”。

在相同 kernel 上接入 KernelPilot，保留计算代码和候选空间，统计被替代的专用管理逻辑与新增的声明、适配代码。共享设施单列，接入所需的包装、custom op、编译和 CUDA Graph 适配代码也要计入。

分别实际完成以下维护任务，保留原实现和 KernelPilot 版本的 diff：

1. 增加一个搜优 M 点，并更新部署配置。
2. 增加一组 static 参数 (N, K)。
3. 增加一个明确的 exact 或 range 分发规则，包括优先级和 fallback。

原实现如果已有通用机制，则直接复用；任务能仅通过命令或配置完成时，源码修改量如实记为零。最近点选择与显式区间规则的语义不同，需要说明增加规则所需的适配，不能把二者直接当成同一种功能。

必须分别报告以下两个指标：

- **Kernel-specific management code**：原有 kernel 家族专用的候选空间、输入构造、搜优驱动、配置保存、加载、选择及 fallback 代码规模，展示其维护范围。按功能统计实际相关代码，不把整个文件的无关功能计入。
- **Incremental integration / maintenance code**：完成接入或修改任务实际新增、修改的代码，展示开发者的增量工作量。不能将上述全部已有代码称为用户新增代码。

KernelPilot 侧按相同分类统计声明、provider、launcher 和适配代码；两边共享工具与基础设施单列，并说明各自复用范围。计算代码与生成配置数据单列。

输出英文能力和维护成本对照表，覆盖：

- Existing offline tuning and persistence support。
- Reuse across kernel families / DSLs。
- User-defined exact / range / fallback rules。
- Code changes for a new tuning point or static shape。
- Kernel-specific tuning and deployment code replaced。
- KernelPilot declarations and integration code added。

这部分的目标是验证“统一抽象减少专用管理代码和接入负担”，而不是证明 SGLang、vLLM 没有自动化搜优或必须人工复制配置。

### G. 跨 kernel 家族与跨 DSL 的统一接入

这部分是正式的优势衡量与实验内容，不能只在文字中宣称支持多个 DSL。

区分“系统能执行不同 DSL 的 kernel”和“kernel 开发者能以同一套 API 完成搜优、持久化及分发”。核实 SGLang、vLLM 所选版本已有的多 DSL 支持，不得把它们描述成只支持 Triton；其管理设施是否统一，需要根据具体案例确认。

构建两个方向的接入案例：

1. **跨 kernel 家族**：在 Triton GEMM 之外，再接入一个不同家族，如 RMSNorm 或 attention。统计新增的专用管理逻辑，以及第一种接入中可以直接复用的设施。
2. **跨 DSL**：同一个操作使用 Triton 与另一种 DSL（优先 CuTe DSL 或 TileLang）实现，使用相同的逻辑参数、有效候选配置和 dispatch 规则。各 DSL 的实际候选参数可以不同，不强行使用不支持的超参数。计算实现不做代码量优劣比较，重点统计计算实现之外的管理与适配代码。

对 SGLang、vLLM 的各个实际可用案例分别做原有方式与 KernelPilot 的成对比较。不要求每个框架都有相同的 DSL/kernel 组合；缺少的组合标为未覆盖，不虚构原生接入方案。确实需要新增的支持，应将开发代码与已有能力分开报告。

每个案例验证“离线搜优 → 保存 → 新进程加载 → 运行时正确执行”，并记录：

- Kernel-specific management code，按搜优、持久化、加载和分发分类。
- Incremental integration code，以及修改文件和位置数量。
- 可复用与必须新增的管理组件，提供源码依据。
- 换 DSL 后参数声明、分发规则及离线/在线入口能否沿用。
- DSL 必需的 launcher、张量转换、资源创建、custom op 与 graph 适配代码，全部计入对应接入成本。

不为提高统计数字机械复制公共代码；如可自然提取共享设施，应允许原生基线复用，并计入该设施的一次实现成本。没有 GPU 验证的组合明确标为 static analysis / unverified，不作为已验证覆盖率。

产出英文对照矩阵：行是实际 kernel/DSL 案例，列是原有管理代码、KernelPilot 管理代码、增量接入成本、复用组件及端到端验证状态。另选两段简短接入代码并排展示，突出同一套声明如何用于不同 DSL，而不仅是支持能力的勾选表。

## 四、交付物

1. 受控 Triton 案例，以及 SGLang、vLLM 真实案例各自的原实现与 KernelPilot 接入对照，放在 experiment/ 下的独立子目录，不修改主库 API。记录上游版本和复现步骤。
2. 自动统计代码量的脚本，以及明确、可复现的统计口径。
3. 原始统计结果。
4. 英文 poster 表格和图：
   - 用户侧管理代码组成对比。
   - User-maintained code vs. number of dispatch cases。
   - User-maintained code vs. number of static parameter combinations。
   - Dispatch case 数量与 static 参数组合数量的交叉表。
   - 新增热点 shape 时，两边的精简代码 diff。
   - 新增一组 static 参数组合时，两边的精简代码 diff。
   - Offline tuning → deployment 工作流对比。
   - SGLang、vLLM 与 KernelPilot 的能力、接入和维护成本对比；区分已有支持与本实验新增实现。
   - Kernel-specific management code 与 incremental integration / maintenance code 分开的统计表。
   - 跨 kernel 家族、跨 DSL 的管理代码与复用能力矩阵，以及两种 DSL 的精简接入代码对照。
5. 一段简短的英文结果说明，只陈述实际得到的证据和限制。

优先突出：

> 用户只维护一份搜优与分发声明，搜优结果自动进入运行时，无需额外维护最佳配置表和对应的选择逻辑。

> KernelPilot 将 kernel 专用的搜优与部署管理逻辑统一为可复用的接口，降低接入新 kernel 和维护分发规则的成本。

> 同一套管理 API 可以用于不同 kernel 家族与 DSL；支持执行多个 DSL 与统一管理这些 DSL 的开发流程，是两个分别衡量的能力。

请先给出实验目录、两边最小案例的设计及统计口径，随后继续实现。最终展示真实结果；如果结果没有体现预期优势，如实分析原因，不要人为放大代码量差异。

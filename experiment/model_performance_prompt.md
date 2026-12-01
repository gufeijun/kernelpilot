# KernelPilot 模型性能实验 Prompt

请为 KernelPilot 实现用于学术 poster 的模型性能实验。先阅读当前项目 API、Triton 集成、搜优、配置加载和 exact 特化逻辑，再检查固定版本的 SGLang 实现，完成集成、运行脚本、测量及英文展示材料。

## 一、目标与范围

使用 **SGLang + Qwen/Qwen3-0.6B-FP8**，以文本 prefill 为主，比较现有 Triton kernel 在原有配置管理与 KernelPilot 管理下的性能，单独验证 exact 编译特化的收益。

- 模型使用官方 block-FP8 checkpoint，固定并记录 Hugging Face revision。
- 单卡、TP=1，不引入多卡通信、投机解码或模型质量评测。
- 第一阶段只接管 FP8 GEMM 的搜优与配置选择，其他算子保持相同；完成后可扩展接管 attention，不将其作为第一批数据的前提。
- 主体 GEMM 和 attention 选择 SGLang 已有 Triton 后端，不使用 KernelPilot examples 中另写的计算实现替代原 kernel。
- 不预设整个 backbone 全部使用 Triton。盘点实际后端、fallback 和未接管算子，如实命名为 SGLang with Triton GEMM/Attention。
- 不做 ViT、多模态或 Qwen3.5 实验。
- 不做 SGLang custom buckets，不修改其原有最近调优点选择语义。
- 不将离线搜优成本作为本次主结果或海报指标；内部仍需记录候选空间、调优 shape、测量设置和预算，以便公平复现。
- CPU dispatch/launch overhead 由 experiment/launch_overhead_prompt.md 单独覆盖，本实验不重复实现。

模型参考：[官方配置](https://huggingface.co/Qwen/Qwen3-0.6B-FP8/blob/main/config.json)。实际运行前核实目标 GPU 对所用 FP8 Triton 路径的支持，不能静默换成 BF16、Marlin、cuBLAS 或 DeepGEMM 后仍按原实验报告。

## 二、先核实基线

固定 SGLang release/commit 和依赖版本，检查实际源码，不依赖 main 的路径或参数名始终不变。

参考入口：

- [FP8 GEMM 与配置读取、选择逻辑](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/fp8_kernel.py)。
- [官方离线搜优脚本](https://github.com/sgl-project/sglang/blob/main/benchmark/kernels/quantization/tuning_block_wise_kernel.py)。
- [量化 GEMM 后端说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantization.mdx)。
- [Attention 后端说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/attention_backend.mdx)。

候选启动参数为 --fp8-gemm-backend triton 和 --attention-backend triton，按固定版本核实。日志与 profiler 确认实际选中的 kernel，而不只检查命令行。

列出 backbone 中真实的 GEMM (N, K)、输入/输出 dtype、量化粒度、stride/layout、候选超参数，以及原始 M/N/K 是否已被 Triton 特化。相同权重 shape 和调用约束复用配置，不按模型层机械重复搜优。

检查 SGLang 原有 JSON 是否覆盖当前 GPU 与各权重 shape，保留原始文件和选择结果。它已有离线搜优及配置加载能力，不要把它改造成手工 hardcode 基线。

## 三、核心比较组

### A. SGLang stock

- 使用该版本自带配置及其原有默认 fallback。
- 主体 GEMM/attention 指定 Triton，与其他组使用相同模型、dtype 和执行设置。
- 标明哪些 shape 有现成配置、哪些实际使用默认配置。

### B. SGLang tuned

- 使用官方脚本，在目标 GPU 上为模型实际的 (N, K) 和实验所需 M 离线搜优。
- 保留原生配置加载和最近调优点选择方式。
- 使用实际模型的输出 dtype；核实脚本默认值，不能默认用 FP16 调优结果代表 BF16 部署。
- 覆盖评估所需的实际 M，不只使用脚本默认的调优点列表。
- 这是与 KernelPilot 比较的主要强基线，A 仅表示开箱性能。

### C. KernelPilot exact / matched config

- 复用相同 SGLang Triton 计算实现。
- 从 B 导入相同超参数，对目标实际 M 声明 exact，并将相应参数正确映射为编译期值。
- 本组不重新搜优，用于隔离 exact 特化的收益。
- GEMM 的 dispatch 参数通常为展平后的 M，N、K 是 static 参数；dtype、layout 和量化格式等必要身份维度必须一致。
- 通过现有公开 API 接入；如必须对原 JIT 函数做适配，展示 diff，保留计算算法，并把这些代码计入易用性实验。

### D. KernelPilot exact / retuned

- 在 exact 特化后重新搜优，使用与 B 相同的有效候选空间、调优 shape 和可比的测量预算。
- 展示 KernelPilot 的最终性能。
- 如候选包含不同计算 kernel 变体，B 和 D 必须允许相同变体，不能把新算法或硬件专用实现只提供给一方。

比较关系：

- B vs A：目标机器重新搜优的收益。
- C vs B：沿用相同超参数后，exact 特化的收益。
- D vs C：特化后重新选配置的额外收益。
- D vs B：最终部署效果。

正式测量前做一次匹配检查：关闭额外 exact 特化，使用 B 的配置，通过 KernelPilot 调用同一 kernel，验证选择结果与数值正确性，确保集成没有改变计算路径。这是验证步骤，不要求增加第五组主图。

## 四、性能计时边界

主指标为 **Transformer Backbone Prefill Latency**：

input_ids → embedding → [Transformer layers + final norm] → LM head → sampling

仅计时方括号范围。使用预先准备的 hidden states、positions、attention metadata、KV cache 等，从真实 backbone 入口执行，不用简化的层循环代替模型实现。

- 排除 embedding/WTE、LM head、采样、tokenizer 和网络传输。
- 纳入 backbone 正常执行中的激活量化、Norm、RoPE、残差和必要的 KV cache 写入。
- 不为一组预计算或移出另一组仍计时的计算。
- 各组采用相同的输出分配、缓存准备和状态重置边界，明确说明是否有无法排除的额外操作。
- 通过调用边界与 profiler 确认 LM head 未被包含，不能仅凭函数名判断。

Backbone 主报告 GPU latency；CPU wall-clock 另列，不混为同一个指标。完整请求的 TTFT 和端到端 latency 是独立的必做实验，计时范围按第八节定义。

## 五、输入场景

### 场景 1：Prefill shape 矩阵

- Batch size：1、4、8。
- 每个请求的 prompt length：128、512、2048、8192。
- 12 个组合优先全部验证；若显存不足，明确标记 OOM，不在部分组中降低精度或改变配置。
- 输入使用固定种子生成的有效 token ID；各组使用相同输入。
- 固定批次、等长且无共享前缀，关闭 prefix cache 和其他可能复用先前计算的机制。
- 控制调度与 chunked prefill，使单次测量的实际计算 shape 与设计一致；直接 backbone 路径使用正确构造的 metadata。
- 记录实际 GEMM M，不能直接把请求长度当作 M。

输出每个组合的 backbone latency，以及 B、C、D 相对 A 和相对 B 的加速比。主张以相对 B 的结果为主。

### 场景 2：相同总 token 数，不同序列结构

例如：

- B=1, S=4096。
- B=4, S=1024。
- B=8, S=512。

这些输入的 GEMM 通常具有相同 M=4096，应能复用相同 exact 配置；attention 的序列结构与计算量不同。报告 GEMM 配置复用情况与 backbone latency，不声称相同 M 意味着整体模型工作量相同。

若接管 attention，其 dispatch key 依据真实接口设计；不要机械地给 GEMM 添加独立 B、S 参数，也不要从展平的 M 猜测其分解。

## 六、Eager 与 CUDA Graph

### Eager prefill

这是与 CUDA Graph 并列的主实验，不仅是调试或正确性验证步骤。A/B/C/D 全部关闭 backbone graph capture，在完整输入矩阵上完成编译、配置加载和 warmup 后测量。

- 测量 backbone GPU latency，比较 C vs B，验证 exact 特化在没有 CUDA Graph 时是否仍有效；比较 D vs B，展示最终性能。
- 另测同步到完成的 backbone wall-clock latency，包含正常 CPU 配置选择、提交和 GPU 执行。与 GPU latency 分开报告，不能将两者相减解释为精确的 dispatcher 耗时。
- 为 wall-clock 测量明确同步边界，避免把只提交异步工作的返回时间当作完整执行时间；各组同步方式与批次大小一致。
- 单独的 CPU dispatch/launch 成本继续由 experiment/launch_overhead_prompt.md 覆盖。
- Exact 是编译特化机制，不依赖 CUDA Graph 才能生效。其收益是否存在，需要检查原 kernel 的特化状态并实测，不预设结论。
- 检查配置与 profiler，确认没有部分路径仍在 replay graph。保留各组相同的其他编译和融合设置。

### CUDA Graph prefill

在固定版本支持的相同 prefill graph 模式下比较 A/B/C/D，不能把默认 decode graph 当作 prefill graph。

先确认集成不会在 capture 内启动搜优、读配置文件、创建新 dispatcher 或首次编译 kernel。提前完成所有调优、加载及预编译，再分别 capture。

各组保持相同的 capture shape、graph bucket、padding、attention 元数据和计时边界，测量稳态 replay。通过 profiler 确认真正 replay，且没有某一组意外 fallback 到 eager。

如果 SGLang 集成路径暂时不支持该 prefill graph 模式，可在相同 backbone 调用边界构建独立固定 shape CUDAGraph 对照，但必须明确标为 standalone backbone capture，不能冒充原生 serving graph。

### Exact 特化的约束与验证

- KernelPilot 特化的是 exact 规则匹配且由接入层正确映射的参数；不要声称它会自动将任意现有 Triton 函数的全部参数改为 constexpr。
- 区分 graph 的物理容量与请求的真实长度。固定物理 M 可以特化，存放在 GPU metadata 中且 replay 时变化的逻辑长度不能随意固化。
- B、S 只有在实际调用中可获得且对该 graph 确实固定时才可使用；不读取 GPU tensor 的值到 CPU 来构造分发 key。
- 审计基线中已有的 constexpr、Triton 自动特化和 torch.compile 常量传播。已有特化不能重复算成 KernelPilot 的贡献。
- 对代表性 GEMM 保留编译元数据、IR 或反汇编等证据，确认 exact 是否改变生成代码。没有额外特化收益时如实报告。
- 数值正确性验证包含重复 replay 时更新输入内容；若支持同一 graph 内改变合法 metadata，也应验证其行为，避免意外固化本应动态的值。
- Graph replay 不执行捕获时的 Python dispatcher；收益解释应归因于 GPU 代码或配置变化，不是 Python 分发更快。

先在短、中、长三个代表 shape 上完成图模式实验，再根据时间扩展全部矩阵。不新增调优成本、capture 时间或 graph 显存成本的主图。

## 七、解释性能来源

用 profiler 单独测量短、中、长三个代表场景，统计：

- FP8 GEMM。
- Attention。
- 激活量化。
- Norm、RoPE、残差及其他操作。

标明每类是否使用 Triton、是否由 KernelPilot 管理，以及 GPU 时间占比。Profiler 仅用于分解，主 latency 使用独立无 profiler 的运行。

### 必做：Exact 实例化后的单 kernel 性能

独立实验验证将 dispatch 参数绑定为编译期常量（exact 实例化 / specialization）是否改善 kernel 本身的 GPU 性能，不能只用 backbone 或端到端加速间接推断。这里的实例化不是创建 Python 对象，也不是仅预编译一个仍使用动态参数的 kernel。

覆盖模型中实际出现的主要 GEMM (N, K)，选择短、中、长 prefill 对应的 M，保留原实现的数据布局、输入/输出 dtype、量化方式、数学算法和调用约束。优先覆盖 QKV、attention 输出投影、MLP gate/up 和 down 的不同权重 shape；相同 shape 去重。

逐项比较：

1. **Original dynamic**：原 SGLang Triton kernel，使用 B 选出的配置。
2. **KernelPilot exact, matched config**：相同超参数，将可安全绑定的 dispatch 参数实例化为编译期常量。
3. **Manual constexpr, matched config**：手工实现相同特化，作为特化效果的参考，保持计算算法一致，提供最小 diff。
4. **KernelPilot exact, retuned**：实例化后重新搜优，展示最终性能，并与纯特化收益分开解释。

如果原 kernel 已被编译器等价特化，明确标为 already specialized；若没有新的代码变化或性能收益，不能将其作为实例化加速的正例，也不能刻意削弱基线来制造收益。

分别测 eager 和固定 shape CUDA Graph replay 的 GPU kernel latency。提前创建输入、输出、工作区并完成编译与 warmup，不包含搜优、输入构造、离线量化或无关分配。Graph 主要用于减少 CPU 提交空隙，不把 graph 相对 eager 的改善当成 exact 的收益。

报告每个 shape 的绝对延迟、相对 Original 的加速比和测量波动。对代表 shape 保存编译参数与代码生成证据，核查是否消除了动态计算、边界检查或改变资源使用；只报告实际观察到的变化，不预设一定发生。验证数值正确性。

明确单 kernel 测量是否包含 split-K reduction 等配套 kernel；如存在，完整算子时间必须纳入，核心 kernel 时间可以另列，不能通过遗漏辅助计算夸大收益。

输出完整 shape 表和性能图，包括无收益或回退的点，并将这些结果与 backbone 的耗时占比对应。不要求给整个 SGLang 增加手工特化系统，手写 constexpr 仅作为代表 kernel 的受控对照。

## 八、必做：完整端到端推理

在真实 SGLang 请求路径上测量已加载并预热后的完整推理，补充 backbone 实验。端到端包含 tokenizer、输入准备、embedding、backbone、LM head、采样与输出处理；服务模式还包含客户端可观察的传输和调度成本。明确具体计时边界。

- 不计模型下载、进程启动、权重加载、离线搜优、首次 JIT 或首次 graph capture。
- A/B/C/D 保持模型、输入、生成设置、服务配置及并发条件相同。
- 使用同一个客户端计时路径；如使用 HTTP 服务，预热连接并保持连接设置一致，使用 streaming 测量 TTFT。服务请求总时间与客户端总时间的口径分开说明。
- 关闭 prefix cache，避免重复请求复用之前的 prefill；关闭投机解码等本次不比较的机制。
- 固定实际输出 token 数，控制提前 EOS。核实固定版本的参数语义并保存实际输入、输出 token 数，不能把不同生成长度的请求直接比较。
- 确认 decode 的实际 shape 有正确的配置或 fallback，不能只覆盖 prefill exact 就宣称完整生成路径都已优化。明确 decode 是否被接管，未接管部分各组保持一致。

### 场景 3：Prefill 为主的完整请求

- Prompt length：128、512、2048、8192。
- 每个请求固定输出 1 token。
- 首先 concurrency=1，单个请求不与其他请求重叠，不引入排队干扰。
- 报告客户端 TTFT 与完整请求 latency，两者边界不同，不能当成同一个数。
- 使用实际 tokenizer 后的 token 数构造输入，而不是以字符串字符数代替 token 长度。

### 场景 4：完整生成

- Prompt length：512、2048。
- 每个请求固定输出 128 tokens。
- 首先 concurrency=1。
- 报告完整请求 latency、TTFT、TPOT，以及实际生成 token 数。TPOT 的计算口径明确，不能把 prefill 均摊后称作 decode latency。

### 可选：固定并发

完成上述必做场景后，可增加 concurrency=4、8。固定请求集合、到达方式及调度配置，报告整批请求完成的 makespan、输出 tokens/s 和请求延迟分布。不需要复杂在线流量或 SLO 压测。

各场景分别在 eager 与 CUDA Graph 部署模式下比较 A/B/C/D。记录 prefill 与 decode 实际各使用哪种执行模式，不能仅根据总开关推断；不支持的模式明确标为未覆盖，不静默 fallback 后按目标模式出图。

主报告稳态平均请求时间及跨轮波动，保留单请求记录；只有样本数量足够时才报告 p95 等分位数。将 backbone 与端到端结果并排展示，解释未优化的 LM head、tokenizer、调度与传输如何稀释收益，不预设端到端一定有可见加速。

## 九、正确性、公平性与测量

- 所有组固定模型权重、精度、attention 后端、KV cache dtype、融合策略和并行设置。
- 列出实际接管的 kernel 与未接管路径；不把 fallback 的结果标成目标后端结果。
- 候选配置包含非法值时采用一致过滤方式。保持相同量化尺度和输出 dtype。
- 使用适合 FP8 的误差指标与阈值，比较 backbone hidden states 和代表 kernel 输出；不要只检查生成文本是否相同，也不强求浮点计算 bitwise 一致。
- 各组先验证，再测量；提前完成加载、JIT、调优及 warmup。
- 固定每轮有效工作量与缓存状态。GPU cache 热度、KV 状态初始化、输出消费等处理保持一致。
- 使用 CUDA events 测量 GPU 时间；graph 模式可以批量 replay 后按次数归一化，并说明事件放置与调用间空隙。
- 自动校准迭代数，做多轮测量，各组顺序随机交错。报告平均 latency、跨轮波动和原始轮次数据，不混淆单次请求分位数与批量均值。
- 加速比先按 shape 计算；跨 shape 汇总使用几何平均，或对预先声明的 workload 频率计算加权总耗时，不任意平均加速比。
- 不根据结果挑选最有利的 shape，也不预设 KernelPilot 一定更快。
- 无 CUDA 环境时，只完成代码、静态核查与运行说明，明确未实测；不要以 CPU mock 或占位数据生成实测图。

## 十、交付物

放在 experiment/model_performance/，不修改主库公开 API，不自动提交或 push。

1. 固定依赖与版本说明、SGLang 最小集成 patch 或插件及运行命令。
2. 官方基线调优、KernelPilot 配置导入、exact 调优、正确性检查、eager/graph benchmark 和完整请求测试的可复现入口。
3. 模型权重 shape、实际 kernel/backend、配置命中、特化状态及接管覆盖情况清单。
4. 原始 JSON/CSV，记录版本、硬件、输入、配置、执行模式、各轮测量和失败状态。
5. 英文 poster 图表：
   - Backbone prefill latency / speedup，A/B/C/D，按 batch size 分面。
   - Eager 与 CUDA Graph 分开成图或分面，每种模式均报告 A/B/C/D，明确展示 eager 的 GPU latency 与同步 wall-clock latency。
   - Exact specialization under CUDA Graphs，突出 C vs B 和 D vs B。
   - Kernel specialization latency / speedup：原动态版本、KernelPilot exact、手写 constexpr、exact retuned，按 eager / graph 分别报告。
   - Kernel time breakdown and KernelPilot coverage。
   - End-to-end request latency and TTFT，展示 prefill 为主的完整请求与固定长度生成；完整生成另报 TPOT。
   - Backbone vs. end-to-end speedup，明确两种计时范围。
6. 简短英文结果说明，区分 stock 配置缺失、重新搜优、exact 特化与再次搜优的作用，说明实际限制。
7. 将专用搜优、保存、加载、分发代码被替代的范围，以及新增声明和适配代码清单，交给 experiment/usability_prompt.md 的统计流程，避免遗漏这项真实接入案例的易用性证据。

不要求 custom buckets、ViT、离线调优成本图或复杂在线 serving 压测。单 kernel 实例化对照与单请求端到端测试都是必做交付物，不能只完成 backbone 后省略。优先完成 SGLang baseline、matched config 的 exact 对照、KernelPilot retuned 和完整 eager prefill 主结果，再完成 CUDA Graph、单 kernel 特化、耗时分解及完整请求测试。Eager 与 graph 使用同一组输入点做模式内比较；不要把 KernelPilot graph 对 SGLang eager 的差距当成框架收益。

先检查目标 GPU、依赖和上游实现，给出最小集成方案，然后继续完成实现与可执行验证。所有结果以实测为准，不能预先写出性能提升结论。

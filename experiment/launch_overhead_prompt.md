# KernelPilot Launch Overhead 实验 Prompt

请为 KernelPilot 实现一个可复现的 kernel launch overhead 对比实验，用于学术 poster。先阅读当前 dispatcher、indexer、KernelHandle 和 Triton examples 的实现，再编写实验。不要修改主库 API。

## 一、比较策略

1. **Direct Triton**：提前选好相同的最佳配置，直接调用 Triton launcher，不做规则选择。
2. **Manual dispatch**：用户手写配置选择，然后调用相同 Triton launcher。少量规则可以使用 if/else；大量 exact 使用字典；混合规则使用合理的组合。不要故意使用线性扫描来放大差距。
3. **KernelPilot Caching**。
4. **KernelPilot Preloaded / interpreted**。
5. **KernelPilot Preloaded / compiled Python**。
6. **KernelPilot Preloaded / compiled C++**。

根据当前项目 API 实现这些策略，核实并明确实际启用的后端。没有 C++ 编译器时标记 unavailable，不允许静默回退后仍报告为 C++。

所有 KernelPilot 策略通过正常的 KernelHandle 调用；结果表中不需要显示“via KernelHandle”。

## 二、公平性要求

- 所有策略最终调用同一个 kernel、使用相同 config。
- 保持对外调用签名一致，从相同的真实 Tensor 参数中提取 dispatch key。
- Direct Triton 无须提取用于配置选择的 key，但仍保留真实 kernel launch 所需的 shape/grid 计算。
- Manual dispatch 与 KernelPilot 必须具有相同的规则语义、优先级和 fallback。
- 比较运行时稳态开销：提前完成配置加载、搜优、kernel 编译、dispatcher 编译和必要的 warmup。
- Caching 在稳态命中状态测量；冷启动和 miss 不混入主结果。
- 不把配置读取、代码生成或编译时间摊入每次调用。
- 所有 Tensor、输入序列和配置对象提前创建，计时过程中不分配测试输入。
- 不虚构测量结果。当前机器无法运行 CUDA 时，可完成 CPU 分发实验，真实 Triton launch 标为未验证。

## 三、规则场景

### A. 少量 case

单 dispatch 参数，约 4 条规则，包含 exact、range 和 any。

### B. 大量 exact

单 dispatch 参数，128 条 exact，加 range/fallback。可增加 16、64、256 条规则的扩展实验。

### C. 二维大量 mixed

两个 dispatch 参数，约 128 条规则，包含：

- exact + exact。
- exact + range。
- range + exact。
- range + range。
- exact/range + any。
- any + any。

规则应包含部分重叠，以验证实际优先级。使用确定性种子，保存规则和查询序列。

每个场景分别测：

- 重复命中同一个热点输入。
- 多个输入按固定随机序列交替出现。

混合查询需覆盖 exact、range 和 fallback，并报告各类命中比例。主结果不要只测最先匹配的规则或最有利的路径。

计时前验证所有实现对同一输入选择相同配置。使用可识别的配置或 launcher ID 验证，不依赖最终数值输出判断选中了哪条规则。

## 四、分两层测量

### A. CPU dispatch overhead

所有策略调用同一个空 Python launcher，测量：

- Direct call。
- Manual dispatch。
- 四种 KernelPilot 策略。

使用真实 Tensor 的 shape 提取 key，但不执行 GPU 操作。该实验衡量框架调用、参数提取、规则选择和 Python launcher 调用的总成本。不要将其称为真实 GPU kernel launch latency。

### B. Real Triton launch overhead

使用一个短小、预编译的 Triton kernel。所有策略的相同输入使用相同 config 和 grid，避免 GPU 实现差异。

测量 CPU 从调用入口到 launch 返回的平均耗时。每轮测量前排空 GPU 工作，计时区间内不逐次 synchronize，结束计时后再同步。

校准批次大小，检查大量异步提交是否造成队列背压；如果结果随批次大小明显变化，需要报告并调整。

另行通过 CUDA events 测量 GPU 执行时间，不与 CPU 提交耗时相加或混为一个指标。

CUDA Graph replay 不经过这些 Python dispatch 路径，因此不把 replay 时间用于比较 dispatcher 开销。本实验使用 eager launch。

## 五、统计方法

- 使用高精度 CPU 时钟，对批量调用计时。
- 多轮独立测量，各策略的测量顺序随机交错，避免温度、频率和系统漂移造成偏差。
- 对每轮报告平均 ns/call 或 μs/call；跨轮报告均值、标准差，并保留各轮原始数据。
- 说明循环、索引查询序列等公共测量成本。不要通过不稳定的空循环相减得到主结果。
- 主结果报告绝对时间；同时报告相对 Direct 的额外开销和相对 Manual 的差值。
- 不将一次平均调用时间称为 p95 单次调用延迟。
- 记录 CPU、GPU、OS、Python、Triton、PyTorch、编译器版本、规则数、查询分布、warmup 和迭代次数。

## 六、交付物

放在 experiment/ 下独立子目录，包括：

1. 可运行的 benchmark 和明确命令。
2. 可复现的规则、查询生成逻辑及正确性检查。
3. 原始结果 JSON/CSV。
4. 英文结果表：
   - Rows: Direct Triton, Manual dispatch, Caching, Preloaded interpreted, Compiled Python, Compiled C++。
   - Columns: Few cases, Many exact cases, 2D mixed cases。
   - CPU dispatch 和真实 Triton launch 分成两张表；CPU 表的直接调用基线标为 Direct call。
5. Dispatch 开销随规则数量变化的英文图。
6. 简短英文说明，明确实测条件和限制。

先检查现有 benchmark 是否可以复用，避免重复实现。所有结论以实际数据为准，不预设 compiled C++ 必然最快。

优先展示完整调用的绝对时间，以及相对 Manual dispatch 的额外开销。与 interpreted 的加速比可以作为补充，不能替代与直接调用、手写部署的比较。

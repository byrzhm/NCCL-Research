# NCCL 技术演进报告（v1.3 → v2.32，2016–2026）

> 资料来源：`releases/` 下 31 个版本的源码快照（每个 minor 的最后一个 patch），以及 `releases/notes/` 中全部 77 个 tag 的发布说明。文中“首次出现于 2.x”指该特性第一次写进发布说明的 minor 版本；量化数据由脚本直接统计源码得出。
> 统计时间：2026-11-27，最新版本为 v2.32.7-1。

---

## 1. 总览

NCCL（NVIDIA Collective Communications Library）十年间从一个**单机多卡、只有 Ring 算法的 5 个集合通信原语库**，变成了一个覆盖**集合通信、点对点、单边 RMA、设备端（kernel 内）通信 API、GPU 发起网络（GIN）、插件生态、RAS/诊断、多语言绑定**的通信平台。

可以把它的演进概括为四次大的转向：

| 转向 | 版本 | 本质 |
|---|---|---|
| ① 单机 → 多机 | 2.3（开源）/ 2.4 | 引入 bootstrap、网络传输（Socket/IB）、网络插件、Tree 算法 |
| ② 固定算法 → 拓扑感知 + 模型调优 | 2.5 / 2.6 | 拓扑探测与图搜索重写，(算法 × 协议) 的性能模型选择，LL128，CollNet(SHARP) |
| ③ 拿硬件做规约：NVSwitch / 多节点 NVLink | 2.17 – 2.27 | NVLS（NVLink SHARP）、MNNVL、用户 buffer 注册、对称内存窗口 |
| ④ 从“库调用”到“可编程通信” | 2.28 – 2.32 | Device API（LSA / Multimem / GIN）、Copy Engine 零 SM 集合通信、单边 RMA、Flow API、IR/Python/Rust 绑定 |

### 1.1 规模量化

| 版本 | 日期 | 源码行数* | 公共 API 数** | 算法 | 协议 | Net 插件 API |
|---|---|---:|---:|---|---|---|
| v1.3.4 | 2017-03 | 3.7k | 13 | Ring | — | — |
| v2.3.7 | 2018-10 | 11.4k | 17 | Ring | Simple/LL | 内置（无插件） |
| v2.4.8 | 2019-06 | 12.5k | 19 | Ring, Tree | Simple/LL | v2 |
| v2.5.7 | 2020-01 | 14.5k | 19 | Ring, Tree | +LL128 | v2 |
| v2.6.4 | 2020-03 | 16.7k | 19 | +CollNet | 3 种 | v3 |
| v2.8.4 | 2021-02 | 23.0k | 21 | Ring/Tree/CollNet | 3 种 | v4 |
| v2.12.12 | 2022-05 | 29.6k | 23 | 同上 | 3 种 | v5 |
| v2.14.3 | 2022-08 | 32.7k | 27 | CollNet 拆为 Direct/Chain | 3 种 | v6 |
| v2.17.1 | 2023-03 | 36.9k | 26 | +NVLS | 3 种 | v6 |
| v2.18.6 | 2023-10 | 38.6k | 27 | +NVLS_TREE | 3 种 | v6 |
| v2.20.5 | 2024-02 | 43.3k | 31 | 6 种 | 3 种 | v8 |
| v2.23.4 | 2024-09 | 52.6k | 33 | +PAT | 3 种 | v8 |
| v2.24.3 | 2025-01 | 61.7k | 34 | 7 种 | 3 种 | v9 |
| v2.27.7 | 2025-07 | 69.3k | 37 | 7 种 + 对称 kernel | 3 种 | v10 |
| v2.28.9 | 2025-11 | 102.3k | 41 | + Device API / CE 集合通信 | — | v11 |
| v2.29.7 | 2026-02 | 122.1k | 50 | + GIN 混合 kernel | — | v11 |
| v2.30.7 | 2026-06 | 141.4k | 56 | + 分层零 SM 集合通信 | — | v12 |
| v2.31.2 | 2026-08 | 169.2k | 64 | + PAT×NVLS 分层 | — | v12 |
| v2.32.7 | 2026-11 | 202.5k | 65 | + GENK（Flow API） | — | v12 |

\* `src/`（或 v1 根目录）下 `.cc/.cu/.h/.cuh/.c/.cpp/.py` 总行数，不含插件、contrib、bindings。
\*\* `nccl.h` 中去重后的 `ncclXxx(` 函数名数（v1 中被注释掉的 Gather/Scatter/AllToAll 不计）。

**两个拐点**：2.24（RAS、注册内存等加入，+9k 行）和 2.28（Device API、GIN、CE 集合通信加入，+33k 行）。2.28 之后每个 minor 增长 2–3 万行，增长主要来自设备端编程模型，经典的 Ring/Tree 路径改动不多。

### 1.2 源码目录结构演进

| 版本 | `src/` 子目录 | 顶层新增 |
|---|---|---|
| v1.3 | 扁平：每个集合通信一个 `.cu` | `test/`, `fortran/`, `debian/` |
| v2.3 | `collectives/ include/ misc/ transport/` | `pkg/`, `makefiles/`（测试移到 nccl-tests） |
| v2.4 | — | `ext-net/`（网络插件） |
| v2.5 | **+ `graph/`**（拓扑/图搜索/调优） | |
| v2.19 | `collectives/device` → **`device/`** | `ext-tuner/` |
| v2.23 | | `ext-profiler/` |
| v2.24 | **+ `ras/`、`register/`** | |
| v2.26 | + `plugin/`（插件加载代码统一） | |
| v2.28 | **+ `gin/`、`nccl_device/`、`scheduler/`** | `CMakeLists.txt`, `examples/` |
| v2.29 | + `rma/`, `os/` | `ext-*` → **`plugins/`**；**`bindings/`**（nccl4py、LLVM IR）；`docs/`；Apache 2.0 许可 |
| v2.30 | + `devcomm/`, `param/` | **`contrib/`**（自定义算法、权重传输等社区代码）、`maint/` |
| v2.31 | + `config/ diagnostics/ enqueue/ tuning/` | |

v2.32 的 `plugins/` 下已有 7 类插件：`net / tuner / profiler / env / gin / rma / mixed`。

---

## 2. 分阶段演进

### 阶段 0：NCCL 1.x —— 单机多卡 Ring（2015–2017）

- 只覆盖**单节点**任意数量 GPU，可单进程或多进程（MPI）。
- 5 个集合通信：AllReduce / AllGather / ReduceScatter / Reduce / Broadcast，**全部 Ring 算法**，主要为 PCIe 带宽优化。`nccl.h` 里 Gather、Scatter、AllToAll 被注释掉，直到 **2.28** 才作为正式 API 出现。
- 代码只有 3.7k 行：每个集合通信一个 `.cu`，加上 `primitives.h`、`copy_kernel.h`、`reduce_kernel.h`。“每个 GPU 一个 CUDA kernel、kernel 内部按 ring 收发拷贝和规约”的基本思路一直用到今天。
- 数据类型：char/int/half/float/double/int64/uint64；规约：sum/prod/max/min。

### 阶段 1：走向多机（2.3–2.4，2018–2019）

NCCL 2.0–2.2 只发布二进制，**2.3.5（2018-09）是 2.x 的第一个开源版本**。

- **2.3**：Socket 与 InfiniBand/RoCE 跨节点传输；**group 聚合**（`ncclGroupStart/End`，把多次调用合成一次 launch）；**LL（Low Latency）协议**调优；bootstrap 改进以支持大规模作业。测试代码移到独立仓库 nccl-tests。
- **2.4**：
  - **Tree 算法**（双二叉树 double binary tree），用于 AllReduce，在大规模节点数下把延迟从 O(N) 降到 O(log N)。
  - **容错原语起点**：`ncclCommAbort()`、`ncclCommGetAsyncError()`，网络出错时可以退出而不是卡死。
  - **`ext-net/`：网络插件机制（v2）**，第三方网络（AWS EFA、各家 RoCE 方案等）从此可以不改 NCCL 主体接入。
  - Socket 传输多连接、多线程，按 AWS NIC 自动调整（2.4.8）。

### 阶段 2：拓扑感知与模型化调优（2.5–2.7，2019–2020）

这一阶段的产物构成了 NCCL 至今的“大脑”。

- **2.5**：
  - 新增 **LL128 协议**：每 128 字节缓存行中 120 字节数据 + 8 字节 flag，在 NVLink 上同时拿到接近 Simple 的带宽和接近 LL 的延迟（LL 是 4B 数据 + 4B flag，带宽只有 50%）。
  - **重写拓扑检测和 Ring/Tree 构建**，新增 `src/graph/`：把 GPU/NVLink/PCIe 交换机/NIC/CPU 建成图，搜索最优通道（channel）。
  - **基于模型的调优**：对每种（算法 × 协议）按带宽和延迟模型估算耗时，自动选最快的组合。之后的 tuner 插件、cost model 都从这里扩展出来。
  - 容器内 P2P/SHM 检测改进；GCP 调优。
- **2.6**：
  - **CollNet**：网络内规约（Mellanox SHARP），把规约下放给 IB 交换机。
  - 拓扑 **XML dump/注入**（`NCCL_TOPO_FILE`），PCI/IB/以太网速率检测，ARM/AMD CPU 识别，IB 自适应路由；Net API v3。
- **2.7**：**A100 + CUDA 11**；**`ncclSend/ncclRecv` 点对点（beta）**。AllToAll、流水线并行等模式由此可以直接用 NCCL 表达。

### 阶段 3：P2P、CUDA Graph 与多 NIC（2.8–2.13，2020–2022）

- **2.8**：A100 Tree 优化；send/recv 并行度提高 8 倍（每个 warp 对一个 peer）；AllToAll 合并连接、改进节点内外调度；DGX-1 cubemesh 上的 NVLink 单跳转发；**NVTX 打点**；Net v4（异步 flush）。
- **2.9**：**支持 CUDA Graph 捕获**，训练循环可以用 graph replay 免掉 launch 开销。
- **2.10**：**bfloat16**、**`ncclAvg`**；`NCCL_NET` 指定网络；`NCCL_IB_QPS_PER_CONNECTION` 多 QP。
- **2.11**：`ncclRedOpCreatePreMulSum`（自定义“先乘标量再求和”规约）；CollNet 在 CUDA Graph 中用**用户 buffer 注册**（UB 注册首次出现）；`NCCL_NET_PLUGIN` 选择插件。
- **2.12**：**PXN（PCI × NVLink）**：经由 NVLink 把数据交给离目标 NIC 最近的那张 GPU 再发出，并可聚合多个本地 GPU 发往同一目的地的消息。从这一版起，“每 GPU 多 NIC / 轨道优化（rail-optimized）网络”拓扑能被很好地利用。Net v5（grouped receive + tag）；IB Relaxed Ordering。
- **2.13**：CUDA Graph launch 优化；Net v6 支持 **DMA-BUF**；`ncclGetLastError`、`ncclRemoteError`；按通信器指定 NCCL_NET。

### 阶段 4：Hopper 时代——容错、NVLS 与插件化（2.14–2.21，2022–2024）

- **2.14 —— 容错 API 成型**：非阻塞模式、`ncclCommInitRankConfig`（`ncclConfig_t`）、`ncclCommFinalize`。CollNet 拆为 **CollNet Direct / CollNet Chain**；节点内 P2P 默认使用 LL 协议。
- **2.15/2.16**：**H100（sm90）**，CUDA 12，放弃 Kepler；NDR 400G（CX7）。
- **2.17 —— NVLS 算法**：利用 Hopper NVSwitch 的 **NVLink SHARP（multicast + 交换机内规约）**做节点内 AllReduce；新配置项 `cgaClusterSize/minCTAs/maxCTAs/netName`，**开始控制 NCCL 占用多少 SM**。
- **2.18**：NVLS + IB SHARP、**NVLS_TREE** 算法；**cuMem\* 内存管理**（VMM，后续 IPC、注册、对称内存都依赖它）；**`ncclCommSplit`**（带资源共享选项）；多 NIC 发送/接收。
- **2.19**：NVLS **本地用户 buffer 注册**；**tuner 插件**（`ext-tuner/`）；Net v7（设备端包重排，为 GPUDirect TCPX 等设备侧 unpack 网络做准备）；RoCE ECE；C2C（Grace-Hopper）链路；设备代码迁到 `src/device`；大规模 AllToAll 连接分轮次建立（每轮 128 peer）避免端口耗尽。
- **2.20**：交替 Ring（跨 NIC 但不跨 rail）；网络 send/recv 的 UB 注册；**跨节点 NVLink（MNNVL）初步支持**；IB 端口融合；CollNet 支持 ReduceScatter/AllGather；Net v8。
- **2.21**：MNNVL + NVLS，多 clique；通过 NVML 发现 NVLS clique 并融合各节点拓扑 XML；IB 动态 GID；通信器 magic number 防止损坏的 comm 指针。

### 阶段 5：规模化初始化、可观测性与对称内存（2.22–2.27，2024–2025）

- **2.22 —— 核心重构**：
  - 为 **NVIDIA Trusted Computing（机密计算）**重写 work 结构：压缩 work struct、用满 4KB kernel 参数空间、单独的 `abortDevFlag`。
  - **惰性建连（lazy connection）**：buffer 和连接推迟到某算法第一次使用时再建，**缩短初始化时间，减少显存占用**。
  - 每 rank 只探测自己的 NVLink，再融合 XML；**初始化分阶段计时**（`NCCL_DEBUG_SUBSYS=PROFILE`）。
  - **成本估算 API** `ncclGroupSimulateEnd`；Abort/Destroy 支持放进 group；net/tuner 插件可静态链接。
- **2.23**：
  - **可扩展初始化** `ncclCommInitRankScalable`：多个 unique ID → 多个 bootstrap root，bootstrap 时间与规模无关（近似常数）。
  - **PAT 算法（Parallel Aggregated Trees）**：Bruck 算法的变体，小消息 AllGather/ReduceScatter 只需对数步网络通信（起初只支持每节点 1 rank）。
  - 节点内 UB 注册（零拷贝）；**profiler 插件 API**（`ext-profiler/`）；异步 graph 分配。
- **2.24**：
  - **网络零拷贝**：Ring/NVLS/CollNet 跨节点使用注册的用户 buffer。
  - **RAS 子系统**（`src/ras/` + `ncclras` 工具）：常驻线程跟踪所有通信器，可查询哪些 rank 卡住或失联。
  - **FP8**（e4m3/e5m2）；**NIC fusion**（同一 PCI 交换机下多 NIC 合成一个逻辑 NIC）；Socket/QP 建连失败重试。
  - `NCCL_ALGO/NCCL_PROTO` 支持按集合通信类型过滤且严格执行（不再悄悄回退到 Ring）；cuMem 主机内存默认开启。
- **2.25**：**Blackwell（sm100）**；MAXCHANNELS 提到 64；针对大 NVLink 域优化图搜索；IMEX 检查（MNNVL 依赖）。
- **2.26**：profiler 增强（kernel 起止事件、网络插件事件、按操作开关）；**隐式 launch 顺序**（多通信器同卡时按主机程序顺序排序，防死锁）；**PAT 计算与执行分到不同 warp**，最多 16 步并行；按通信器设置 QoS（`trafficClass`）；**ncclCommAbort 耗时降低两个数量级**；Net v10，放弃 v5。
- **2.27 —— 对称内存（Symmetric Memory）**：
  - 新 API `ncclCommWindowRegister/Deregister`：所有 rank 在同一 offset 注册的 VMM buffer 组成一个 **window**。
  - **对称 kernel**：已知所有 peer 的地址布局，可以直接做 load/store/multimem 规约，**中小消息延迟与带宽大幅改善**；规约统一用 fp32 累加，fp8/fp16 的精度更好。
  - **`ncclCommShrink`**：非集体调用，把失效 rank 剔除。
  - 多网络插件同时加载（`NCCL_NET_PLUGIN=a,b`）；DirectNIC（CX8）；GB200 改进：16 NIC 跨 MNNVL 域、**P2C（经 C2C 的 PXN）**；NVLS 初始化失败自动回退。

### 阶段 6：可编程通信平台（2.28–2.32，2025–2026）

这一阶段 NCCL 从“提供集合通信函数的库”变成“提供通信编程模型的平台”，同时在压缩通信占用的 SM。

- **2.28（2025-09）**
  - **Device API（实验）**：在用户自己的 CUDA kernel 里直接通信。
    - **LSA（Load/Store Access）**：通过 NVLink/PCIe P2P 直接读写 peer 内存（`ncclGetLsaPointer`、`ncclLsaBarrierSession`）。
    - **Multimem**：NVLS 硬件 multicast（`ncclGetLsaMultimemPointer`）。
    - **GIN（GPU-Initiated Networking）**：GPU 线程直接发起 RDMA put/signal/counter；2.28.7 落地，后端为 **DOCA GPUNetIO（GDAKI）**和 CPU Proxy。
    - `ncclDevCommCreate` 创建设备通信器；对称 kernel 用 Device API 重写。
  - 新 host API：**`ncclAlltoAll / ncclScatter / ncclGather`**（v1 注释掉的 3 个原语）。
  - **CE（Copy Engine）集合通信**：在 (MN)NVL 域内用 DMA 拷贝引擎做 AllGather/AlltoAll/Gather/Scatter，**不占 SM**（`NCCL_CTA_POLICY_ZERO`）。
  - Blackwell 默认最大 CTA 数 32 → 16，SM 开销减半。
  - **Inspector 插件**（常开的性能监控，输出 JSON）、CMake 构建、Net v11（per-comm 上下文、Multi-Request）、tuner 获得 NVL 域信息、**`ncclCommRevoke`**（停掉在途工作但不释放资源）、**env 插件**。
- **2.29（2025-12）**
  - **单边 host API**：`ncclPutSignal / ncclWaitSignal` 等，NVL 上走 CE、网络上走 CPU proxy，0 SM。
  - **nccl4py**（Python 绑定）与 **LLVM IR**：Device API 可被 JIT、DSL（如 CuTeDSL、Triton 类系统）调用。
  - **`ncclCommGrow`**：配合 Shrink 支持弹性扩缩容。
  - **混合 LSA+GIN 对称 kernel**（AllGather：NVLS multicast + Ring；2.29.7 增加 ReduceScatter）。
  - 多段（multi-segment）注册，适配 PyTorch expandable segments；可扩展 AllGatherV。
  - **`ncclCommSuspend/Resume`**：释放/恢复通信器显存（社区 inclusionAI Amem 项目贡献）。
  - IB 端口自动故障切换；Inspector 输出 Prometheus 格式；仓库重组（`plugins/`、`bindings/`、`docs/`），**许可证改为 Apache 2.0**。
- **2.30（2026-04）**
  - GIN：每上下文资源共享模式、超时、`gin.get`、弹性 buffer（部分在 GPU、部分在主机内存）。
  - **TMA** 用于对称 kernel 的大块拷贝/规约；IB **DDP（乱序接收、多路径）**；IB 端口恢复；跨 clique 合并 NVLink 域。
  - 参数查询 API（`ncclParamGet*`）；单边 API 支持 CUDA Graph。
  - **2.30.7**：**分层零 SM 集合通信**（节点间 RMA proxy + 节点内 CE）；GIN **GPI 后端**；**MLOPart**（MPS 下每物理 GPU 2 个 rank）；`contrib/`：权重传输 `nccl_xfer`、基于 Device API 的自定义 alltoall/allreduce、RMSNorm 计算通信融合示例。
- **2.31（2026-08）**
  - **CFT（Compute Fabric Transport）**：基于 CUDA logical endpoint 的设备侧 Put/Get/Red/NVLS（Blackwell + CUDA 13.3）。
  - **`ncclCollConfig_t` + `ncclXxxConfig` API**：**按单次集合通信**指定算法、CTA/CGA 大小、CTA 策略，以及 profiler `userTag`。
  - AWS 贡献 **EFA GDA** GIN 后端；PAT×NVLS 分层 kernel；**统一 cost model**（覆盖传统 kernel 和 Device-API kernel），Blackwell 上 TMA kernel 默认开启。
  - **主动诊断**（`NCCL_RUN_DIAGNOSTICS`、RAS Diagnostics：GPU 清单、驱动版本、ECC、NVLink 状态、环境变量一致性）；Profiler v7（kernel 内 sync/compute 分阶段）。
  - contrib：**PACE**（把布局/类型转换融合进集合通信 kernel）、`nccl4rust`、**NIIN**（基于 NCCL Device API 的 NVSHMEM 兼容头文件）。
- **2.32（2026-09 ~ 11）**
  - **Vera Rubin（sm107）、CX9**；基于流水线的 cost model 和 Rubin 调优数据。
  - **Flow API（实验）**：在 LSA/GIN 连接上用 Simple/LL/LL128 协议搭流水线 kernel；以此实现 **GENK（General Kernels）**。新增 `AlltoAll_LL` 对称 kernel。
  - 基于 Socket 的 GIN；NCCL 自有 socket 的 **TLS 加密**；ATTN 日志级别；GPU 常驻进度计数器 + watchdog，用于诊断卡死的 kernel；Windows NetworkDirect 传输与 Windows on Arm64；多 MIG 实例通信器。
  - Profiler v8，可同时加载两个 profiler 插件；GIN/RMA 插件接口 v15/v17。

---

## 3. 横向技术主线

### 3.1 算法：从软件 Ring 到硬件规约，再到用户可编程

```
Ring (1.x)
 └─ Tree / 双二叉树 (2.4)                     ← 大规模下降低延迟
     └─ CollNet = IB SHARP 网内规约 (2.6)       ← 规约下放给交换机
         └─ CollNet Direct / Chain (2.14)
 └─ NVLS = NVSwitch multicast+规约 (2.17)       ← 规约下放给 NVSwitch
     └─ NVLS_TREE、NVLS+IB SHARP (2.18)
 └─ PAT = 并行聚合树 / Bruck 变体 (2.23)         ← 小消息 AG/RS 对数步
     └─ PAT 计算/执行分 warp (2.26) → PAT×NVLS 分层 (2.31)
 └─ 对称内存 kernel (2.27)                       ← 基于已知地址布局的直接 load/store
     └─ LSA+GIN 混合分层 kernel (2.29) → TMA (2.30) → GENK/Flow (2.32)
 └─ CE 集合通信 (2.28) → 分层零 SM (2.30.7)       ← 用 DMA 引擎替代 SM
```

规律：**先在软件里把拓扑用好（Ring/Tree/PAT），再把计算下放给硬件（SHARP/NVLS/CE/TMA），最后把算法开放给用户写（Device API/Flow）**。`NCCL_ALGO` 的枚举从 2.23 起一直是 7 种（Ring、Tree、CollNetDirect、CollNetChain、NVLS、NVLSTree、PAT），后来的创新都放在“对称 kernel / Device API kernel”这条新路径上，不再扩充这个枚举。

### 3.2 协议

| 协议 | 引入 | 原理 | 适用 |
|---|---|---|---|
| Simple | 1.x | 大块数据 + 内存屏障 + flag 同步 | 大消息、带宽优先 |
| LL | 2.3 | 8 字节原子写（4B 数据 + 4B flag），无需屏障 | 小消息、延迟优先，带宽 ≤50% |
| LL128 | 2.5 | 128B 行中 120B 数据 + 8B flag，依赖 NVLink 写入有序 | 中等消息；2.14 扩展到 P2P，2.17 扩展到 PXN，2.27 扩展到 C2C |

后期变化：2.21 起每个连接可设不同 `stepSize`（NVLS 用 128K 以省显存）；2.32 的 Flow API 把这三种协议作为积木交给用户 kernel。

### 3.3 拓扑与调优

1. **2.5 之前**：Ring 顺序靠规则 / 环境变量（`NCCL_RINGS`）。
2. **2.5**：`src/graph/` 建图 + 搜索 + (算法 × 协议) 性能模型。
3. **2.6**：XML 导入/导出，方便云厂商注入虚拟化后看不到的真实拓扑。
4. **2.12 / 2.20**：PXN、交替 Ring，适配 rail-optimized 网络。
5. **2.19**：**tuner 插件**，调优策略可以外置（2.22 起插件拿到原始 cost table，2.28 拿到调优常量和 NVL 域信息，2.32 出 v7）。
6. **2.21 / 2.25 / 2.32**：MNNVL 下多节点 XML 融合、大 NVLink 域（NVL72、VR200 32–40 GPU）图搜索提速。
7. **2.31 统一 cost model → 2.32 流水线 cost model**：传统 kernel 和对称 / Device API kernel 放进同一个模型里比较。
8. **2.31 `ncclCollConfig_t`**：调优粒度从“全局环境变量”到“通信器 config”，再到“单次调用”。

### 3.4 网络传输与插件 API

| Net API | 版本 | 主要变化 |
|---|---|---|
| v2 | 2.4 | 插件机制诞生 |
| v3 | 2.6 | PCI 路径 + GPU 指针能力合并为属性结构 |
| v4 | 2.8 | 异步 flush，最大请求数 |
| v5 | 2.12 | grouped receive、tag（为 PXN 聚合） |
| v6 | 2.13 | DMA-BUF |
| v7 | 2.19 | 设备侧包重排（device unpack 网络） |
| v8 | 2.20 | `regIsGlobal`（注册不绑定单个 comm，用于 UB 注册） |
| v9 | 2.24 | `makeVDevice` 虚拟设备（NIC fusion）、`forceFlush`、size_t 长度、`maxP2pBytes/maxCollBytes` |
| v10 | 2.26 | 插件可上报 profiler 事件（`phandle`）、连接级 `trafficClass`（QoS） |
| v11 | 2.28 | per-comm 上下文、Multi-Request（`maxMultiRequestSize`）、app-aware |
| v12 | 2.30 | `railId/planeId`（rail/plane 识别）、通信器属性（并发 peer 数、每 peer flow 数） |

内置 IB 插件一路加了：多 QP、Relaxed Ordering、ECE、动态 GID、IB router、port fusion、DirectNIC、DDP 乱序接收、端口故障切换与恢复、事件驱动负载均衡。2.28 之后又出现两套与 Net 并列的新插件体系：**GIN 插件**（GDAKI/DOCA、Proxy、GPI、EFA GDA、Socket 后端，接口到 v15）和 **RMA 插件**（单边 host API，接口到 v17）。
`src/transport/` 从 2.3 的 5 个文件（p2p/shm/net/net_ib/net_socket）扩展为 v2.32 的 `coll_net / multicast(NVLS) / mc_arena / net_ib/ / net_socket/ / net_efa_gda/ / net_nd(Windows)` 等。

### 3.5 内存模型：从内部 buffer 到对称窗口

1. **内部 FIFO buffer + 拷贝**（1.x – 2.10）：每次通信都要“用户 buffer → NCCL buffer → 对端”。
2. **用户 buffer 注册（UB）**：CollNet(2.11) → NVLS(2.19) → 网络 P2P(2.20) → 节点内(2.23) → 网络集合通信(2.24)，目标是零拷贝，省下显存带宽和 SM。
3. **cuMem/VMM**（2.18 起，2.24 主机内存默认）：IPC 句柄、fabric 句柄（MNNVL）、multicast 对象都靠它。
4. **对称窗口**（2.27）：所有 rank 在相同 offset 注册，有了这个前提才能写 Device API 和对称 kernel。
5. **多段 / 弹性 / 可卸载**（2.29–2.30）：multi-segment 注册、GPU+主机混合的 elastic buffer、Suspend/Resume 显存卸载；2.29 起有显存开销统计（`ncclCommMemStats`）。

### 3.6 编程模型

| 阶段 | 形态 | 关键 API |
|---|---|---|
| 1.x | host 调用集合通信 | `ncclAllReduce` 等 5 个 |
| 2.3 | 批量聚合 | `ncclGroupStart/End` |
| 2.7 | 点对点 | `ncclSend/ncclRecv` |
| 2.9 | 图捕获 | CUDA Graph |
| 2.14 | 非阻塞 + 配置 | `ncclCommInitRankConfig`, `ncclCommFinalize` |
| 2.22 | 仿真 | `ncclGroupSimulateEnd` |
| 2.27 | 内存窗口 | `ncclCommWindowRegister` |
| 2.28 | **设备端通信** | `ncclDevCommCreate`, LSA/Multimem/GIN |
| 2.29 | **单边 RMA** | `ncclPutSignal/ncclWaitSignal/ncclSignal` |
| 2.29+ | 多语言 | nccl4py、LLVM IR/LTO IR、CuTeDSL、nccl4rust |
| 2.31 | 按调用配置 | `ncclAllReduceConfig` 等 `*Config` |
| 2.32 | 可组合流水线 | Flow API |

NCCL 最初只能当黑盒调用，现在它暴露的设备端 API、单边 API 和多语言绑定已经和 NVSHMEM 有不少重叠（contrib 里的 NIIN 直接提供了 NVSHMEM 兼容接口），可以被当成底层通信运行时来用。MoE 的 EP 通信、计算通信融合（RMSNorm 示例、PACE）都在这一层实现。

### 3.7 SM 占用

通信 kernel 和计算 kernel 抢 SM，这在大模型训练里越来越成为问题。NCCL 的应对：

- 2.17：`minCTAs/maxCTAs/cgaClusterSize` 让用户限制通信用的 CTA 数；
- 2.19+：UB 注册减少拷贝，NVLS/对称 kernel 用更少 CTA 跑满带宽（2.27 明确写了“减少所需 CTA 数”）；
- 2.28：Blackwell 上 CTA 上限 32 → 16；**CE 集合通信做到 0 SM**；
- 2.29–2.30：单边 RMA、分层零 SM 集合通信、TMA 卸载；
- 2.31：按调用指定 CTA 策略。

### 3.8 容错与弹性

```
Abort / GetAsyncError (2.4)
 → 非阻塞 + Finalize (2.14) → CommSplit (2.18) → comm magic 检测 (2.21)
 → Abort/Destroy 入 group (2.22) → RAS (2.24) → Abort 提速 100× (2.26)
 → CommShrink (2.27) → CommRevoke (2.28) → CommGrow + Suspend/Resume (2.29)
 → IB 端口 failover (2.29.7) / recovery (2.30) → 主动诊断 (2.31) → GPU watchdog (2.32)
```

方向是从“出错就报错”到“出错后能隔离故障 rank、重建通信器、在线扩缩容”，以支撑万卡级训练中的弹性与快速恢复。

### 3.9 可观测性

NVTX(2.8) → 线程命名与内部计时(2.12) → NVTX 带参数(2.16) → 初始化分阶段计时(2.22) → **profiler 插件 v1(2.23) … v8(2.32)** → RAS(2.24)、JSON(2.28.7)、实时监控(2.29) → **Inspector(2.28)** → Prometheus/Grafana(2.29/2.30) → 诊断子系统 DIAG、ATTN 日志级别(2.31/2.32)。

### 3.10 初始化可扩展性

万卡级作业的初始化时间是很实际的问题，NCCL 在这方面持续投入：bootstrap 改进(2.3.7) → 建连分轮(2.19.4) → **惰性建连**(2.22) → **多 root bootstrap**(2.23) → bootstrap 双向 allgather、CPU 优化(2.28.7，社区 PR) → 按实际长度分配拓扑路径(2.31) → 大 NVLink 域图搜索提速、跳过空闲 proxy 描述符扫描(2.32)。

### 3.11 硬件代际对应

| 硬件 | 版本 | NCCL 的对应工作 |
|---|---|---|
| Kepler–Pascal（PCIe） | 1.x | Ring over PCIe |
| Volta / DGX-1 / DGX-2 | 2.3–2.5 | NVLink 拓扑、LL128、cubemesh |
| **A100 / NVSwitch Gen2** | 2.7–2.12 | send/recv、PXN、CUDA Graph |
| **H100 / NVSwitch Gen3** | 2.15–2.21 | NVLS、NVLS_TREE、cuMem、MNNVL 起步、C2C |
| **GB200 / B200 (NVL72)** | 2.25–2.31 | sm100、MNNVL、DirectNIC(CX8)、P2C、TMA、CFT |
| **Vera Rubin (sm107) / CX9** | 2.32 | Rubin cost model、NVLS FIFO 布局优化 |

---

## 4. 总结

1. **硬件代际推动主版本节奏**。A100、H100、GB200、Rubin 各自对应一批新算法和新传输。随着 NVSwitch、SHARP、Copy Engine、TMA 这些硬件能力变多，NCCL 越来越像一个“硬件能力调度器”。
2. **规约从 SM 下放到硬件**：IB 交换机（SHARP）→ NVSwitch（NVLS）→ DMA 引擎（CE）→ TMA。目的都是减少通信占用的 SM，让计算和通信更好地重叠。
3. **从黑盒库变成可编程运行时**：Device API、GIN、单边 RMA、Flow、IR 绑定，再加上 contrib 中的 EP、checkpoint、FSDP 等社区实现，NCCL 正在变成更上层通信库的公共底座。
4. **可扩展性的重点从带宽转向控制面**：近几年的投入很多在初始化时间、显存占用、建连数、QP 数、文件描述符数、故障恢复上。
5. **开放程度提高**：插件从 1 类变成 7 类；许可证改为 Apache 2.0；接受社区 PR（AWS EFA 团队的 GDA 后端、社区开发者对 Device API 的改进、inclusionAI Amem 项目的显存卸载等），代码风格、CMake、文档、llms.txt 等工程化工作也在完善。

---

## 5. 阅读建议：按主题看哪个版本

| 想研究 | 推荐对比的版本 | 关注文件 |
|---|---|---|
| 最简 Ring 实现 | `v1.3.4-1` | `src/all_reduce.cu`, `src/primitives.h` |
| 多机、bootstrap、Net 传输起源 | `v2.3.7-1` | `src/bootstrap*`, `src/transport/net*.cu` |
| Tree 算法 | `v2.4.8-1` vs `v2.3.7-1` | `src/collectives/device/all_reduce.h` |
| 拓扑图搜索与调优模型 | `v2.5.7-1`（首版）, `v2.32.7-1`（最新） | `src/graph/{topo,search,paths,tuning}.cc`；v2.31 起调优移到 `src/tuning/`（含 `cost_model`、`pipeline_model`、`sym_model`） |
| LL / LL128 协议 | `v2.5.7-1` | `src/collectives/device/prims_ll*.h` |
| PXN | `v2.12.12-1` | `src/graph/paths.cc`, `src/transport/net.cc` |
| NVLS | `v2.17.1-1`, `v2.18.6-1` | `src/transport/nvls.cc`, `src/device/all_reduce.h` |
| PAT | `v2.23.4-1`, `v2.26.6-1` | `src/device/prims_simple.h`, `src/include/collectives.h` |
| 对称内存 / 窗口 | `v2.27.7-1` | `src/register/`, `src/device/symmetric/` |
| Device API / GIN | `v2.28.9-1` → `v2.32.7-1` | `src/include/nccl_device/`, `src/nccl_device/`, `src/gin/` |
| CE 集合通信 / 单边 RMA | `v2.29.7-1`, `v2.30.7-1` | `src/rma/`, `src/scheduler/` |
| 插件接口变迁 | `v2.4.8-1/ext-net` → `v2.32.7-1/plugins` | `plugins/*/include` |
| RAS / 诊断 | `v2.24.3-1`, `v2.32.7-1` | `src/ras/`, `src/diagnostics/` |

> 每个版本的完整发布说明见 `releases/notes/<tag>.md`。

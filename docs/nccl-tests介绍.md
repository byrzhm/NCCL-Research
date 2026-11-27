# nccl-tests 工具介绍

> 资料来源：[NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests) 当前的 `README.md` 与 `doc/PERFORMANCE.md`（2026-11，最新 tag v2.22.0）。本文未在本地实际编译运行。

## 1. 是什么

nccl-tests 是 NVIDIA 官方的 NCCL 测试工具，BSD 许可。它**同时测性能和正确性**：每种集合通信都有一个 `*_perf` 程序，按一系列消息大小测出带宽和延迟，并校验结果是否正确。

NCCL 从 2.3 起把自带的测试搬到了这个独立仓库（见 [NCCL技术演进报告](NCCL技术演进报告.md) 中的阶段 1）。

## 2. 主要组成

| 程序 | 用途 |
|---|---|
| `all_reduce_perf`、`all_gather_perf`、`reduce_scatter_perf`、`broadcast_perf`、`reduce_perf` | 经典集合通信 |
| `alltoall_perf`、`alltoallv_perf`、`gather_perf`、`scatter_perf` | 全交换与 root 类操作 |
| `sendrecv_perf`、`hypercube_perf` | 点对点通信模式 |
| `comm_ops_perf` | 通信器 init / split / shrink / grow 的延迟（对应 NCCL 2.27–2.29 的弹性 API；需要 `MPI=1`） |
| `device_api/gin` | GIN 设备端 put / get / signal 的延迟与带宽微基准（需要 `MPI=1`、NCCL ≥ 2.30.7、恰好 2 个 rank） |
| `device_api/dsl` | 用 Python CuTe DSL kernel 测 GIN put 和 LSACopy（需要 nccl4py、CuPy、MPI，2 个 rank） |

## 3. 编译

```bash
make -j CUDA_HOME=/usr/local/cuda NCCL_HOME=/path/to/nccl
```

需要多进程 / 多机时打开 MPI：

```bash
make -j MPI=1 MPI_HOME=/path/to/mpi CUDA_HOME=/usr/local/cuda NCCL_HOME=/path/to/nccl
```

- MPI 头文件不在 `$MPI_HOME/include` 时，用 `MPI_INCLUDE` 指定。
- `NAME_SUFFIX=_mpi` 可以给生成的程序加后缀（如 `all_reduce_perf_mpi`），方便同时保留 MPI 和非 MPI 两套程序。
- `NCCL_HOME` 可以指向 `releases/` 里任意一个版本编译出的 build 目录，用来对比不同版本的性能。

## 4. 运行方式

总 rank 数 = 进程数 × 每进程线程数（`-t`）× 每线程 GPU 数（`-g`）。

**单机 8 卡**，从 8B 扫到 128MB，每次大小翻倍：

```bash
./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8
```

**多机，用 MPI 启动**：8 个节点，每节点 8 个进程、每进程 1 卡：

```bash
mpirun -np 64 -N 8 ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1
```

**不用 MPI**：所有进程设置相同的 `NCCL_COMM_ID=host:port`（NCCL 原生 bootstrap 格式，IPv6 写成 `[addr]:port`），再用 `NCCL_TESTS_COMM_NRANKS` 和 `NCCL_TESTS_COMM_RANK` 指定进程数和本进程 rank：

```bash
NCCL_COMM_ID=node0:45678 NCCL_TESTS_COMM_NRANKS=2 NCCL_TESTS_COMM_RANK=0 NCCL_TESTS_COMM_LOCAL_RANK=0 ./build/all_reduce_perf -b 8 -e 128M -g 1
```

```bash
NCCL_COMM_ID=node0:45678 NCCL_TESTS_COMM_NRANKS=2 NCCL_TESTS_COMM_RANK=1 NCCL_TESTS_COMM_LOCAL_RANK=1 ./build/all_reduce_perf -b 8 -e 128M -g 1
```

- 设置了 `NCCL_COMM_ID` 后，也能直接读取常见启动器的变量：SLURM（`SLURM_PROCID`/`SLURM_NTASKS`）、PMI/PMIx、Open MPI、MVAPICH，以及 torchrun 风格的 `RANK`/`WORLD_SIZE`。本地 rank 可从 `LOCAL_RANK`、`SLURM_LOCALID` 等读取。
- 非 MPI 模式的限制：`NCCL_TESTS_SPLIT` 和 `-p` 只支持 MPI；`-I` 只报告所有 rank 中的最大迭代时间；`-J` 只在 rank 0 写 JSON。
- SLURM：`scripts/slurm-nccl-tests.sh` 既可以自己调用 `srun` 启动，也可以作为 `srun` 内部的包装脚本，会自动推导 bootstrap 地址和端口。
- Kubernetes：`examples/kubernetes.yaml` 提供了两节点 Indexed Job 示例。

## 5. 常用参数

| 类别 | 参数 | 说明 |
|---|---|---|
| GPU 数 | `-t` / `-g` | 每进程线程数 / 每线程 GPU 数，默认都是 1 |
| 消息大小 | `-b` / `-e` | 最小 / 最大字节数，默认都是 32M |
| | `-f` / `-i` | 倍增因子 / 固定步长（二选一） |
| 操作 | `-o` | 规约操作：sum / prod / min / max / avg / all |
| | `-d` | 数据类型，默认 float，可用 `all` |
| | `-r` | root rank（broadcast / reduce 等） |
| 计时 | `-n` / `-w` | 计时迭代次数（默认 20）/ 预热次数（默认 1） |
| | `-m` | 每次迭代聚合几个操作（测 group 聚合） |
| | `-N` | 重复运行的轮数，0 表示无限循环 |
| | `-a` | 跨 rank 汇总方式：0=rank0，1=平均（默认），2=最小，3=最大 |
| | `-I` / `-K` | 逐迭代计时（含 p99）/ 统计时跳过前 K 个样本 |
| | `-z` | 阻塞模式：0 非阻塞（默认），1–3 为不同的等待 / barrier 策略 |
| | `-C` | 报告 CPU 时间而不是延迟 |
| 正确性 | `-c` | 校验次数，默认 1（卡数很多时较慢） |
| | `-u` | 故意让 buffer 不对齐 |
| NCCL 新特性 | `-G` | 用 CUDA Graph 捕获后重放 N 次 |
| | `-R 1/2` | 本地注册 / 对称内存（window）注册 |
| | `-D` | 用 Device API 自定义实现（目前只有 all_reduce、alltoall；需要 `-R 2`） |
| | `-V` | Device API 实现使用的 CTA 数，默认 16 |
| | `-H` | 用单边 RMA（`ncclPutSignal`/`ncclWaitSignal`）代替内置集合通信；需要 `-R 2`，与 `-D` 互斥 |
| | `-U` | 打印 NCCL 选中的算法和协议（需要 NCCL ≥ 2.28；对称 kernel 信息需要 ≥ 2.31） |
| | `-p` | 多线程并行初始化 NCCL |
| 输出 | `-J` | 输出 JSON 文件 |
| | `-M` | 报告显存占用 |
| | `-S` | 每行加时间戳 |
| | `-T` | 每个测试的超时秒数 |

### 分组并行测试：`NCCL_TESTS_SPLIT`

按规则把 GPU 分成多组，同时各跑一份相同的测试（只支持 MPI 启动）。语法是 `<操作><值>`，操作可以是 `AND`/`OR`/`MOD`/`DIV`（或 `&`/`|`/`%`/`/`）。

| 设置（8 卡节点） | 效果 |
|---|---|
| `NCCL_TESTS_SPLIT="MOD 8"`（= `AND 0x7`） | 8 组，每组每节点只出 1 张卡，只测跨节点网络 |
| `NCCL_TESTS_SPLIT="DIV 8"`（= `OR 0x7`） | 每节点一组，只测节点内 |
| `NCCL_TESTS_SPLIT="MOD 2"`（= `AND 0x1`） | 2 组，隔一个 rank 取一个 |

报告的带宽是**单组**的，算总带宽时要乘以组数。

## 6. 怎么看结果：algbw 和 busbw

输出中最重要的是 `time`、`algbw`、`busbw` 三列，以及校验错误数 `#wrong`（应为 0）。

- **algbw = S / t**，即数据量除以耗时。它和 rank 数有关，不同规模之间没法直接比较。
- **busbw = algbw × 修正因子**，反映硬件链路实际跑出的带宽，与 rank 数无关，可以直接和 NVLink、网卡的理论带宽比较。

| 操作 | 修正因子 |
|---|---|
| AllReduce | 2(n−1)/n |
| AllGather / ReduceScatter / AlltoAll | (n−1)/n |
| Broadcast / Reduce | 1 |

以 AllReduce 为例：每个元素需要 n−1 次加法和 n 次赋值，共 2(n−1) 次传输，分摊到 n 条带宽为 B 的链路上，所以

```
t = S × 2(n−1) / (n × B)   ⇒   B = algbw × 2(n−1)/n
```

实践中通常看大消息下的 busbw 能否接近链路带宽，看小消息下的 `time` 判断延迟。

## 7. 与本仓库的结合

1. **对比版本**：用同一套 nccl-tests 链接 `releases/` 里不同版本的 NCCL，观察 LL128（2.5）、NVLS（2.17）、PAT（2.23）、对称 kernel（2.27）等特性带来的性能变化。
2. **确认 NCCL 的选择**：打开 `-U`，或者设置 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING`，就能看到 NCCL 为每个消息大小选了哪种算法和协议。也可以用 `NCCL_ALGO` / `NCCL_PROTO` 强制指定，逐个对比。
3. **测新特性**：

| nccl-tests 参数 | 对应 NCCL 特性 | 引入版本 |
|---|---|---|
| `-G` | CUDA Graph | 2.9 |
| `-R 1` | 用户 buffer 注册 | 2.19 起逐步完善 |
| `-R 2` | 对称内存窗口 | 2.27 |
| `-D` | Device API | 2.28 |
| `-H` | 单边 RMA | 2.29 |
| `comm_ops_perf` | Split / Shrink / Grow | 2.18 / 2.27 / 2.29 |
| `device_api/gin` | GIN | 2.28.7 起，基准需要 ≥ 2.30.7 |

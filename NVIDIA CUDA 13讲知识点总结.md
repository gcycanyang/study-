# NVIDIA × OLCF《CUDA 编程实战》13 讲 · 知识点总结

> 来源：B 站搬运的 NVIDIA 与 Oak Ridge 领导计算设施（OLCF）联合推出的 13 讲 CUDA 训练系列，主讲 Bob Crovella 等 NVIDIA 工程师，总时长约 20 小时。
> 说明：B 站页面只给了课程大纲与简介；每讲的详细知识点按这套课程的标准内容整理。"对应章节"一栏对照的是本仓库 `D:\c` 的第 1–25 章。

## 0. 整张地图

| 讲 | 主题 | 时长 | 本仓库状态 | 建议 |
|---|---|---|---|---|
| 1 | CUDA C 基础 | 1:25 | ✅ 已覆盖且远超 | 跳过 |
| 2 | 共享内存 | 1:11 | ✅ 已覆盖（ch13/14 更深） | 跳过 |
| 3 | 基础优化 part1 | 1:31 | ✅ 已覆盖（ch11/12） | 跳过 |
| 4 | 基础优化 part2 | 1:33 | ✅ 已覆盖（ch13/15/19） | 跳过 |
| 5 | 原子操作、归约、线程束洗牌 | 1:46 | ❌ **空白** | **第一个看** |
| 6 | 托管内存（Unified Memory） | 2:07 | ❌ 未碰 | 低优先，看前 40 分钟即可 |
| 7 | 并发（流 Stream） | 2:01 | ❌ 未碰 | **第二个看** |
| 8 | GPU 性能分析 | 1:48 | ⚠️ 一半（clock64 会了，nsys 没读） | 第三 |
| 9 | 协作组（Cooperative Groups） | 1:57 | ❌ 未碰 | 中优先 |
| 10 | 多线程主机 + CUDA 并发 | 0:26 | ❌ 未碰 | 看 L7 之后顺手 |
| 11 | 多进程服务（MPS） | 0:48 | ❌ 未碰 | 笔记本测不出，只看概念 |
| 12 | CUDA 调试 | 1:57 | ⚠️ 一半（自己做校验，没用 sanitizer） | **必看 compute-sanitizer 那段** |
| 13 | CUDA 图（Graphs） | 0:42 | ❌ 未碰 | 第四，对小核函数很值 |

**一句话**：前 4 讲你已经比它学得深了；它真正能补给你的，是 **L5（归约/洗牌）、L7（流）、L12（sanitizer）、L13（图）** 这四块——恰好全是"离开 GEMM 之后"要用的东西。

---

## 1. CUDA C 基础（L1）

**核心概念**

- 异构计算：主机（CPU，host）负责逻辑，设备（GPU，device）负责并行算；两边各有自己的内存。
- 三层线程层次：**Grid（网格）→ Block（线程块）→ Thread（线程）**。一个 kernel 启动 = 一个 Grid。
- 内置变量：`threadIdx`（块内编号）、`blockIdx`（块编号）、`blockDim`（块尺寸）、`gridDim`（网格尺寸）。全局编号 = `blockIdx.x * blockDim.x + threadIdx.x`。
- kernel 写法：`__global__` 修饰，返回 void，用 `<<<blocks, threads>>>` 启动；`__device__` 只能被 GPU 调，`__host__` 只能被 CPU 调。
- 内存管理四件套：`cudaMalloc` / `cudaMemcpy`（带 `cudaMemcpyHostToDevice` 方向）/ `cudaFree` / 错误检查（每个调用后看返回值）。
- 计时：`cudaEventRecord` + `cudaEventElapsedTime`，不能用 CPU 的 clock，因为 kernel 启动是异步的。

**动手**：向量加法、朴素矩阵乘法、`cudaGetDeviceProperties` 查设备参数。

**对应章节**：ch10 体检、ch13 朴素版 159.56 ms。你当时朴素版就是这一讲的水平，现在已到 4.78 ms。

---

## 2. 共享内存（L2）

**核心概念**

- 共享内存（Shared Memory）：每个 block 私有、片上、延迟约 20–30 周期，比全局内存（几百周期）快一个量级。
- 用 `__shared__` 声明，生命周期与 block 相同。
- **必须用 `__syncthreads()`** 保证"所有线程都写完了"再读——否则读到半张图（就是 ch19 那个竞态的来源）。
- **分块（Tiling）**：先把全局内存的一小块搬进共享内存，让块内线程反复用它，把"每个元素读 N 次"变成"每个元素读 1 次"。
- **Bank 冲突**：共享内存分 32 个 bank（存储体），每个 4 字节宽；同一周期多个线程访问同一 bank 的不同地址就会串行化。解法：补一列（PAD）或地址异或（swizzle）。

**动手**：用共享内存重写矩阵乘法、矩阵转置（先治合并访存，再治 bank 冲突）。

**对应章节**：ch13 分块、ch14 bank 冲突（你测出冲突倍数 = gcd(stride, 32)，比课上更深）、ch15 双缓冲。

---

## 3. 基础优化 part1（L3）

**核心概念**

- **合并访存（Coalescing）**：一个 warp 的 32 个线程访问的地址连续，硬件就合并成最少的 32 字节扇区事务；步长越大浪费越多。
- 内存层级：寄存器 → 共享内存/L1 → L2 → 全局内存，每层带宽差一个量级。
- **算术强度（Arithmetic Intensity）**：每读 1 字节能做多少次运算。它决定你是"内存受限"还是"计算受限"。
- **占用率（Occupancy）**：一个 SM 上实际活跃的 warp 数 ÷ 理论上限。受三样东西限制：寄存器、共享内存、每块线程数。占用率高 → 有更多 warp 可用来隐藏延迟。
- 用 `cudaFuncGetAttributes` 查寄存器数，用占用率计算器算每 SM 能放几块。

**对应章节**：ch11 合并访存（步长 1→32：248→30 GB/s）、ch12 占用率扫描、ch20 寄存器天平 `65536 ÷ (regs × threads)`、ch24 "blk/SM ≥ 2 才能赢"。

---

## 4. 基础优化 part2（L4）

**核心概念**

- **数据复用**：共享内存分块 + 寄存器块（每线程算一小片而不是一个元素）。
- **线程粗化（Thread Coarsening）**：让每个线程干更多活，减少块数和同步次数——但有上限，寄存器撑爆就掉块。
- **指令吞吐**：循环展开（unroll）、减少分支发散（同一 warp 走不同路径会串行执行两次）、减少整数地址计算。
- **ILP（指令级并行）**：一个线程里有多条互不依赖的指令可以同时发射，与 TLP（线程级并行）互补。

**对应章节**：ch13 reg8（159→26 ms）、ch19 形状扫描、ch21 消融（PAD 值 1.0 ms、swizzle 收益 0）、ch22 KSTEP（拍数减半只值 2–3%）。课上讲的是"这些手段有用"，你已经测出"什么时候没用"。

---

## 5. 原子操作、归约与线程束洗牌（L5）★ 空白

**核心概念**

- **原子操作（Atomics）**：`atomicAdd(&x, v)` 让多个线程安全地加同一个地址，不会互相覆盖。代价是**竞争**：同一地址上的原子操作会串行排队。
- 什么时候用：少量线程写少量地址（直方图、计数器）。什么时候别用：全网格往一个地址加（1024 个线程排 1024 次队）。
- **归约（Reduction）**：把 N 个数变成 1 个（求和、最大、最小）。经典做法是**树形折半**：
  1. 每个线程读一个数到共享内存；
  2. 步长减半，`s[i] += s[i + stride]`，每轮 `__syncthreads()`；
  3. 最后块内结果用原子操作或写到全局，再启动一个小 kernel 合并。
- 优化顺序：先解决**分支发散**（让连续线程活跃，而不是隔一个活跃一个）→ 解决**bank 冲突**（步长是 2 的幂会撞 bank）→ 最后一个 warp 改用**洗牌**（不需要共享内存和同步）。
- **线程束洗牌（Warp Shuffle）**：`__shfl_down_sync(mask, var, delta)` 让一个 warp 内的线程直接交换寄存器值，不经共享内存。warp 内本身是锁步的，所以连 `__syncthreads()` 都省了。
- 这套东西是 softmax、layer norm、attention 里"沿一行求 max / 求和"的原语。

**对应章节**：无。**这就是计划里 ch27「reduce / scan」的内容。**

---

## 6. 托管内存（L6）

**核心概念**

- **统一内存（Unified / Managed Memory）**：`cudaMallocManaged(&p, n)` 分配一块 CPU、GPU 都能访问的内存，底层由驱动按需迁移页面（page fault 触发）。
- 好处：代码简单，不用手写 `cudaMemcpy`；显存不够时可以超额使用（ oversubscription，把暂时不用的页换回主机内存）。
- 代价：第一次访问会触发页错误，延迟高。优化：`cudaMemPrefetchAsync` 预取、`cudaMemAdvise` 提示驱动"这块数据常驻 GPU"。
- 平台限制：Linux 支持最完整；Windows 上不支持超额使用，行为受限。

**对应章节**：无。你的工作流全是显式 `cudaMalloc` + `cudaMemcpy`，对性能实验更可控，这一讲看概念即可。

---

## 7. 并发：流（L7）★ 空白

**核心概念**

- **流（Stream）**：一串按顺序执行的 GPU 操作。不同流之间可以并发。
- 异步拷贝：`cudaMemcpyAsync(dst, src, n, dir, stream)` 立刻返回，拷贝在后台进行。
- **拷贝与计算重叠**：把数据分成两半，流 A 在算前一半时，流 B 在拷后一半。需要**页锁定内存（Pinned Memory，`cudaMallocHost`）**，否则异步拷贝会退化成同步。
- **多流并发 kernel**：多个小 kernel 在不同流上跑，可以同时占满 SM（前提是单个 kernel 占不满）。
- 事件（Event）：`cudaEventRecord(ev, stream)` + `cudaStreamWaitEvent(stream, ev)` 做流间依赖。
- **默认流陷阱**：传统默认流会隐式与其他所有流同步；编译加 `--default-stream per-thread` 可以改成每线程一个默认流。

**对应章节**：无。你的所有实验都是单流、单 kernel。真实工程里"拷贝和计算重叠"是第一波优化，比调 kernel 本身收益大。

---

## 8. GPU 性能分析（L8）⚠️ 一半

**核心概念**

- 工具：Nsight Systems（时间线，看 CPU/GPU/拷贝是否重叠）+ Nsight Compute（单 kernel 内部指标：吞吐、占用率、stall 原因、内存表）。
- **先判断是内存受限还是计算受限**：看 `Memory Throughput %` 和 `Compute Throughput %` 哪个先接近峰值。
- **Stall 原因**：warp 为什么没活干——等内存（Long Scoreboard）、等同步（Barrier）、等数学管线（Math Pipe Throttle）等。占比最大的那个就是瓶颈。
- 方法论：基线 → 找最大瓶颈 → 只改一处 → 重测 → 对比。一次改两处就不知道是谁的功劳。

**对应章节**：ch25 用 `clock64()` 手工做了 stall 分解（wait 2–4%、mma 54–63%）；Nsight Compute 2024.1 在本机崩溃，Nsight Systems 可用但没读。**这一讲的 nsys 部分可以直接在你机器上做。**

---

## 9. 协作组（L9）

**核心概念**

- **Cooperative Groups（CG）**：把"哪些线程可以互相同步"写成代码里的显式对象，而不是靠 `__syncthreads()` 隐式表达。
- 层级：`thread_block`（整块）、`tiled_partition<32>`（一个 warp）、`coalesced_threads`（同一分支里活跃的线程）。
- **Grid 级同步**：`cudaLaunchCooperativeKernel` 让所有块在某个点同步（普通 kernel 做不到，因为块不保证同时驻留）。需要块数 ≤ 每 SM 可驻留块数 × SM 数。
- 好处：编译器能看懂同步关系，少出 bug；warp 级操作可以用 `shuffle`、`sync` 而不用手写 mask。

**对应章节**：无。你用的是 `__syncthreads()` + wmma 的老式写法，功能等价，CG 是现代写法。

---

## 10. 多线程主机与 CUDA 并发（L10）

**核心概念**

- 一个 CPU 线程管一个流：`omp parallel for` 里每个线程创建/使用自己的流，各自启动 kernel。
- CUDA 运行时 API 是线程安全的，但**对象不安全**：同一个流、同一个事件被多线程同时操作要自己加锁。
- 每线程默认流（`--default-stream per-thread`）让多线程不互相阻塞。
- 典型场景：CPU 多线程做预处理，GPU 多流做计算，两边流水线重叠。

**对应章节**：无。与你后端兜底那条线（多线程、并发）直接重合。

---

## 11. 多进程服务 MPS（L11）

**核心概念**

- 问题：多个进程同时用一张卡，默认是**时间片轮转**——A 跑一会儿、B 跑一会儿，SM 利用率低。
- **MPS（Multi-Process Service）**：起一个服务进程，把多个客户端进程的 kernel 合并到同一个 GPU 上下文里，**真正同时**占用 SM。
- 收益最大：每个进程的 kernel 都很小、单个占不满 GPU 的场景（比如多个推理服务）。
- 限制：只在 Linux 和特定专业卡（Tesla/Quadro）上完整支持；消费级 Windows 笔记本上测不出来。

**对应章节**：无。看概念，知道有这回事即可。

---

## 12. CUDA 调试（L12）⚠️ 一半

**核心概念**

- **错误检查是第一道防线**：每个 CUDA 调用后 `cudaGetLastError()`，每个 kernel 后 `cudaDeviceSynchronize()` 再查。
- **cuda-gdb**：GPU 上的 gdb，可以单步进 kernel、看 `threadIdx` 对应的变量。
- **kernel 里 `printf`**：最朴素的打点，看单个线程的值（注意只在 warp 0 的 lane 0 打印，不然刷屏）。
- **compute-sanitizer**（以前叫 cuda-memcheck）：
  - `memcheck`：越界访问、未对齐；
  - `racecheck`：共享内存的读写竞态（**ch19 那个竞态它能直接抓出来**）；
  - `initcheck`：读未初始化的内存；
  - `synccheck`：`__syncthreads()` 用错（比如在发散分支里）。
- 代价：sanitizer 慢 10–100 倍，只用于小规模验证。

**对应章节**：你的 64 点 double 抽样校验是自建的"结果级"检查；sanitizer 是"过程级"检查，能告诉你哪一行越界/竞态，比抽样早得多。

---

## 13. CUDA 图（L13）

**核心概念**

- 问题：每次启动 kernel 都有 CPU 侧的开销（几微秒）。kernel 本身只跑几十微秒时，启动开销占比很大。
- **CUDA Graph**：把一串 kernel + 拷贝 + 事件录成一张图，之后**一次启动整张图**，CPU 开销从 N 次降到 1 次。
- 两种建法：显式 API（`cudaGraphAddKernelNode` 逐节点建）或**流捕获**（`cudaStreamBeginCapture` → 正常写代码 → `cudaStreamEndCapture`）。
- 适合：固定流程、重复 thousands 次的场景（推理、训练的每个 step）。不适合：每次结构都变的程序。

**对应章节**：无。你的 GEMM 是 5 ms 级别，启动开销可以忽略；但对 ch27 之后那些几十微秒的小 kernel，图能省 10–30%。

---

## 14. 这 13 讲与本仓库的对照结论

```
你已经比课程深的（前 4 讲）：
  合并访存   ch11  步长 1→32 实测阶梯
  共享内存   ch13/14 分块 + bank 冲突 gcd 规律
  占用率     ch12/20 扫描 + 寄存器天平
  优化手段   ch15–24 每种手段都测了"值多少"

课程能补你的（按优先级）：
  1. L5  归约 / 洗牌 / 原子   → ch27 reduce/scan，softmax 的地基
  2. L12 compute-sanitizer    → 半天就能学会，以后每次写 kernel 都用
  3. L7  流 + 拷贝计算重叠     → 真实工程第一波优化
  4. L13 CUDA 图              → 小 kernel 场景
  5. L8  nsys 读时间线         → 工具已装好，只差读
  6. L9/L10 协作组、多线程     → 顺手看
  7. L6/L11 托管内存、MPS      → 看概念
```

**判断**：这门课对你的价值不在"学 CUDA"，而在**补齐 GEMM 之外的原语和工程工具**。按上面顺序看，大约 8 小时能看完有效的部分。

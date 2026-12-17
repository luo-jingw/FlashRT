# CUDA graph 的 kernel 节点能否在实例化后切换 green context（先在 RTX 5090 上验证）

## 立项

1. **为什么做，和主线的关系。** 调度器的空间部分把规划器 decode 的 CUDA graph 放在 8 SM 的 green context 里。graph
   的 SM 集合在 capture 时就固定了（`../green_ctx/`），所以运行中改分区只能为每种分区各 capture 一份 graph。前沿模型
   （`../colocation_frontier_model/`）给出的调度规则要按余量在"让路"和"只划分"之间切换，有时还要在执行器窗口内把
   规划器缩到更小的分区。CUDA 13 的 `CUDA_KERNEL_NODE_PARAMS_v2/v3` 有 `ctx` 字段（kernel 在哪个上下文里运行），
   如果实例化后的 graph 能通过 `cuGraphExecKernelNodeSetParams` 改这个字段，就可以每步切换分区而不用重新 capture。
   头文件只写了"函数的所属上下文不能变"，没说执行上下文能不能变（`cuda.h` 13.2 中该函数的说明）。
2. **测量量与预先写好的判读。** 用记录 `%smid` 的 kernel：把节点 `ctx` 设为 green context A（8 SM）时实际用到的 SM；
   实例化后改成 green context B（其余 SM）再回放时用到的 SM；修改一次的耗时（µs，100 次平均）；`cuGraphExecUpdate`
   整图更新是否同样可行。机器 RTX 5090，CUDA 13.2。

   | 结果 | 说明什么 | 下一步 |
   |---|---|---|
   | 修改生效，SM 集合随之切换，耗时 ≤ 数十 µs | 实例化后的 graph 可以每步换分区 | Thor 上复测；规划器 decode 的节点在每步前按调度器决定的分区改 ctx |
   | 修改返回错误或不生效，但创建时设定的 ctx 生效 | 只能"每种分区一份 graph" | 维持多份 graph 的做法，并统计多份 graph 的显存代价 |
   | 创建时设定的 ctx 也不生效 | 节点级 ctx 不支持 green context | 只用 green stream capture |
3. **已有工作。** `../green_ctx/`：capture 在 green stream 上的 graph 不论在哪个 stream 回放都限在该分区。MuxWise 为每种
   分区和每个 batch 大小各 capture 一份 graph，显存多 6.2 %。未见公开的节点级 green context 切换结果（检索 CUDA 文档）。
4. **设置。** `graph_node_ctx_probe.cu`：driver API 建图，kernel 节点用 `cudaGetKernel` 得到的 `CUkernel`（与上下文
   无关，`ctx` 字段才生效），green context 由 `cuDevSmResourceSplitByCount` 切出。
5. **代价与停止。** 本地 30 分钟以内。
6. **结果。** （2026-12-16，RTX 5090，170 SM；A = 8 SM，B = 其余 162 SM）

   | 做法 | 结果 | 文件 |
   |---|---|---|
   | 创建节点时 `ctx` = A，在普通 stream 上回放 | 只用到 A 的 8 个 SM（0、1、22、23、44、45、66、67）| `results/probe_5090.txt` |
   | 实例化后 `cuGraphExecKernelNodeSetParams` 把 `ctx` 改成 B | `CUDA_ERROR_INVALID_VALUE` | 同上 |
   | `cuGraphExecUpdate` 换成 `ctx` = B 的同构图 | 失败，原因码 7（kernel 节点的函数以不支持的方式改变）| 同上 |
   | 同一图里两个节点分属 A、B | 可以实例化，两节点合起来用到全部 170 个 SM | `results/mixed_5090.txt` |
   | 一个 SWITCH 条件节点，两个分支分属 A、B | 实例化失败（`CUDA_ERROR_INVALID_VALUE`）| `results/switch_5090_instantiate_fails.txt` |
   | **两个 IF 条件节点，各自的条件句柄与分支都绑定在 A、B 上；前置的选择 kernel 从设备内存读取主机写入的选择** | **每次回放按选择只用 A 或只用 B，4 次交替全部正确；一次回放端到端约 20 µs（含约 10 µs 的探针 kernel 本身）** | `results/if_5090.txt`，`graph_if_probe.cu` |

   - 判读：第二行的情形（实例化后不能改 `ctx`），但找到了另一条路：把两种分区各放进一个 IF 条件节点，同一个
     实例化的 graph 每次回放前由主机写一个字（或由设备上的调度 kernel 写），就能选择在哪个分区上运行，不用重新
     capture，也不需要两份可执行图。代价是 graph 对象里多一份分支，张量与 KV 不复制。
   - 对调度器的意义：前沿模型的规则要求按余量逐步切换"让路 / 只划分 / 缩分区"。用 IF 分支，decode 每步的分区选择
     可以做成运行时的一个标志位，和 decode 让路的判断放在同一处。
   - capture 也能直接录进分支：在 A、B 各自的 green stream 上用 `cuStreamBeginCaptureToGraph` 把普通的 runtime launch
     （两个 kernel）录进对应 IF 分支，结果同样正确，一次回放约 28 µs（含两个探针 kernel）
     （`results/if_capture_5090.txt`，`graph_if_capture_probe.cu`）。规划器 decode 现在就是在 green stream 上 capture
     的，所以改成"每种分区录进一个分支"只需改 capture 的目标图。
   - Thor（sm_110，驱动 580 / CUDA 13.0，2026-12-16，`results/probe_thor.txt`、`results/if_capture_thor.txt`）：结论与
     5090 相同。实例化后改 `ctx` 同样失败；两个 IF 分支（A = 8 SM：4、5、10、11、16–19；B = 其余 12 SM）按选择交替
     运行全部正确，capture 录进分支也可行；一次回放端到端约 49 µs（含两个探针 kernel）。
   - 待验证：规划器整步 decode 的 graph 里有内存分配、事件等节点，
     录进条件分支后是否仍能实例化，需要在真实 decode 上试。

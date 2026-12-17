# libsmctrl 的 TPC 掩码能否替代 green context（先在 RTX 5090 上验证）

## 立项

1. **为什么做，和主线的关系。** 调度器的空间部分（按阶段给规划器划分 SM）目前用 CUDA green context：Thor 上
   最小分区 8 SM、对齐 8，20 个 SM 只能切成 8 / 16 两档，分区在创建时固定，CUDA graph 的 SM 集合在 capture 时
   固定（`../green_ctx/`）。Bullet（arXiv 2504.19516）用 libsmctrl（Bakita & Anderson，RTAS'23）按 TPC 设置
   掩码，每次重配 4.1 µs，并在每个 decode 步重新分配 SM。若 libsmctrl 在 Thor 上可用，规划器 decode 可以按
   2 SM（1 TPC）一档分配，且每步可调，让路（阶段 2）可以从"全停"变成"缩到很少的 SM"。不验证就无法决定阶段 2
   的机制用全停还是缩 SM。
2. **测量量与预先写好的判读。** 用记录 `%smid` 的 kernel（`../green_ctx/green_stream.cu` 的 `record_smid`）：
   每种掩码下实际用到的 SM 集合；掩码与 SM 的对应（TPC i 是否为 SM 2i、2i+1）；每次 launch 设置 next mask 的
   额外开销（1000 次 launch 的平均，µs）；CUDA graph 回放时掩码是否生效（capture 前设置、回放前设置两种）；
   per-stream 掩码在当前驱动上是否支持。机器 RTX 5090，驱动 595.99，CUDA 13.2；源码为 libsmctrl c250928
   （2025-05-05）。

   | 结果 | 说明什么 | 下一步 |
   |---|---|---|
   | global / next mask 生效，SM 集合与掩码一致，开销 ≤ 10 µs，graph 回放也生效 | 机制在 Blackwell 和 CUDA 13 上可用 | 明天在 Thor 上跑同一探针（10 分钟）；可行则阶段 2 增加"缩到 k 个 TPC"一臂 |
   | 普通 launch 生效，graph 回放不生效（或只在 capture 前设置时生效） | 掩码写在 graph 节点的 QMD 里，回放时不再经过回调 | 规划器 decode graph 要按每种掩码各 capture 一份（与 green context 同样的限制），粒度仍可到 1 TPC |
   | 回调订阅失败或掩码不生效 | 未公开的导出表 / QMD 布局在 CUDA 13 或 Blackwell 上变了 | 放弃 libsmctrl，空间部分保留 green context，阶段 2 只做时间上的让路 |
   | per-stream 掩码不支持（源码只到 CUDA 12.8） | 预期结果，不影响 next / global 掩码 | 不搜索偏移，只用 next / global 掩码 |
3. **已有工作。** libsmctrl README 与 RTAS'23 论文：在 Jetson（到 CUDA 12.6）和 x86（到 12.8）上测过；QMD V04
   （Hopper 起）路径存在但标注 "upper 64 TPCs disabled"。Bullet 在 A100 / H100 / H20 上用改造版 libsmctrl 的
   stream 掩码，重配 4.1 µs（其 Table 5）。未见在 Blackwell（sm_100 / sm_110 / sm_120）或 CUDA 13 上的公开结果
   （检索 libsmctrl 仓库提交记录与 Bullet 论文）。
4. **设置。** `smctrl_probe.cu`（链接 libsmctrl.a），`build_probe.sh`。每个测试 launch 足够多的块（每 SM 至少
   4 块）以覆盖所有允许的 SM。掩码按 TPC 位设置（位为 1 表示禁用，与 libsmctrl 约定一致，以源码为准）。
   5090 上同时驻留着别人的 vLLM 进程（不碰它），探针只占几 MB 显存，计时结果只取量级。
5. **代价与停止。** 本地约 1 小时。若回调订阅直接 abort，记录信息后停止，不尝试逆向新偏移。
6. **结果。** （`results/probe_5090.txt`，2026-12-16，RTX 5090，170 SM，驱动 CUDA 13.2）

   | 测试 | 结果 |
   |---|---|
   | 不设掩码 | 170 个 SM 全部用到（探针本身正常）|
   | global / next mask | 回调订阅成功，第一次 launch 时 libsmctrl 报 "TMD version 0000 is too old" 并退出：QMD 第 72 字节处的版本字段读出 0 |
   | CUDA graph | 同上，未能运行到掩码判断 |
   | per-stream mask | "Stream masking unsupported on this CUDA version (13020)"，与预期一致（源码只覆盖到 12.8）|
   | 每次 launch 的主机开销 | 只测到不设掩码时 1.4 µs / launch |

   - 对应判读第三行：未公开的导出表回调在 CUDA 13.2 上仍然存在（订阅和启用都成功），但 Blackwell 上 QMD 的布局
     和 libsmctrl 假定的 V04（Hopper）不同，版本字段不在原处，掩码无法写入。按立项的停止条件，不逆向新的 QMD 偏移。
   - Thor 是同代架构（sm_110）和 CUDA 13.0，大概率同样不可用（推断，未在 Thor 上验证）；明天在 Thor 上运行同一
     探针只需几分钟，可顺带确认。
   - 结论：空间部分保留 green context（8 / 16 两档），阶段 2 的让路按"全停"设计，不增加"缩到 k 个 TPC"一臂。
     Blackwell 的 QMD 定义可能在 NVIDIA 公开的类头文件（open-gpu-doc / open-gpu-kernel-modules）里，若以后需要
     1 TPC 粒度，可从那里找掩码字段，记入 `opportunities.md`。

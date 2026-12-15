# HPML · Scheduler CPU Overhead

用浏览器打开 HPML_Scheduler.html 查看交互图。实验以 Stable 12 req/s 的三条原始测试轨迹为基础，在同一块 GPU 上依次启动 6 个服务。每次运行 300 秒，重启后从空缓存开始。种子 1 和 3 先运行 LRU，种子 2 先运行 DF。启用计时会影响运行环境，性能主表仍应使用原来未启用计时的实验。

## 数据与复核

- measurements 下的 6 个 gzip JSON 文件保存原始逐步计时、实际配置、运行摘要、版本、输入轨迹哈希、到达请求签名和计时代码校验值。未包含模型或提示词。服务器保留完整日志，目录为项目下的 results/raw/phase8_scheduler。
- tables/runs.csv 记录各轮的顺序、硬件、运行规模、发送延迟、抢占和散列值。时间戳使用服务器本地时间。
- tables/timing_by_run.csv 给出各轮的时间分布。tables/paired_by_seed.csv 和 tables/summary.csv 分别给出配对结果和三次配对均值。us 表示微秒，ms 表示毫秒。delta 是 DF 减 LRU，delta_sd 是这三个差值的样本标准差。max_us 一行的汇总值是各轮最大值的平均，报告中的最长耗时取所有步骤的最大值。
- tables/tail_events.csv 保留线程 CPU 时间或实际经过时间超过 9 ms 的步骤。此处筛选的是绝对时间，不能直接解释为相对基线增加了 9 ms。
- tables/decode_batch_sizes.csv 与 tables/decode_adjusted.csv 给出按近似解码步的批次大小分层后，两种策略的均值、权重和覆盖率。
- tables/project_scheduler.json 使用项目原有分析器重新计算所有活跃步的统计量。verify_project.py 会先取计时记录的前四列，再对比两个实现计算的 78 项数值。

在压缩包解压目录内用 PowerShell 执行下列命令，生成独立复核目录。第一条只依赖 Python 3.10 以上版本的标准库，第二条另需 PyYAML。均不会连接服务器或启动模型。

~~~powershell
python -B -X utf8 analyze.py --input measurements --out recheck
python -B -X utf8 verify_project.py --input measurements --out recheck --repo .
~~~

## 计时口径

计时补丁 profile.patch 应用于固定版本 f13f857 的临时副本，原始 scheduler.py 的哈希在运行前后均验证一致。除计时外，额外记录批次结构。文件 configs/phase8_scheduler.yaml 保存实际运行的顺序、策略与负载配置。服务使用本机回环地址和独立端口，实际参数保存在每轮记录的 experiment.config 中。

每个 timing 字段是一份无表头 TSV，逐行记录以下七列。前四列保持项目评估脚本的语义。若直接读取服务器上的扩展 TSV，请使用前四列调用原版脚本。

| 列 | 含义 |
|---|---|
| 1 | 调用序号 |
| 2 | 调度的 token 总数 |
| 3 | 调度线程 CPU 时间，ns |
| 4 | 经过时间，ns，包含等待 |
| 5 | 获得调度的请求数 |
| 6 | 新调度请求列表长度 |
| 7 | 缓存请求中的恢复请求数 |

active 表示第二列大于零。decode_like 要求活跃、第二列等于第五列，并且第六列和第七列为零，近似表示无新接入且每条请求仅调度一个 token 的解码步。admission_or_multi 是其余活跃步。idle 是没有调度 token 的调用，未纳入主结果。p99 使用与项目一致的零基下标 floor(0.99 × (N − 1))，按每轮内部排序后取值。不同策略产生的调度步数量可能不同，不能直接逐步相减。

同批次分布的补充比较在每个种子内选择两种策略都观测到的请求数。分别将两种策略的分布在交集内归一化，取两个相对频率的算术平均作为该请求数的共同权重。用同一组权重计算两侧均值并相减，最后对三个种子等权平均。所有共同批次大小都参与复算，图形展示额外过滤低频批次以减少噪声。

## 适用范围

中期报告第 5 页根据早期 Nsight Systems 在同一类负载下的测量，估算解码步有约 9 ms 的额外 CPU 余量。该数值用于比较增量开销，未被设为请求的延迟目标。本次额外计时涵盖 Scheduler.schedule 的执行主体。时间测量本身带来少量开销，日志写入发生在计时结束后。结果不能代替全引擎的 CPU 和 GPU 时间线，也不能推断所有负载下的最坏开销。

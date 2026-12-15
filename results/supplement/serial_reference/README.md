# HPML 串行参考实验

使用浏览器打开 HPML_Serial_Reference.html。报告可以离线查看。核心结果是两个策略各自与同一份串行参考的比较。Stable 使用 12 req/s，One-off 使用 10 req/s、30% 一次性文档。每个场景都保留 1、2、3 三个种子。此次运行新增一份参考，沿用 Phase 7 的 12 份高负载运行。Burst 和 Drift 属于此前的性能实验，没有纳入这项输出比较。

## 文件

- tables/consistency.csv 给出各策略的完整匹配数、早期分歧数、合并统计、逐种子差异和补充分组。lru 和 df 分别与参考比较，between 表示两种策略彼此比较。cohort 为 all 时包含该组所有请求。其他分组是子集，不能与 all 相加。命中分组以是否存在已缓存的输入 token 为准，只用于描述。
- tables/paired_changes.csv 给出三次配对差值的等权平均和样本标准差，单位为百分点。tables/prefix_curve.csv 给出前 1 到 64 个 token 连续一致的请求比例。
- data/heldout_test.json 为项目评估脚本直接输出，包含两种策略各自相对参考的分数。first_diff_index_median 从 0 编号。CSV 文件中的 median_first_1based 从 1 编号，仅统计未完全一致的输出。
- data/paired_positions.csv 为每对请求的比较记录。lru_first、df_first 和 between_first 以 1 到 64 表示首次差异的位置，0 表示完整一致。early 指首次差异在第 1 到第 8 个 token 之间。百分比均以分组全部请求为分母，只有字段名包含 among_diffs 的结果以不一致请求为分母。
- data/serial_timing.csv 记录每条参考的发送时间、结束时间、输入输出长度、缓存字段和复用次数。缓存字段空白表示服务端未提供计数。data/validation.json 保留模型、软件版本、配置以及输入轨迹和历史日志的 SHA-256。
- 数据包未包含模型权重、原始输入文本或输入输出 token 序列。生成 ID 和完整服务日志保留在服务器原始结果目录。

## 复算汇总

在解压后的目录下执行以下 PowerShell 命令，仅使用 Python 3.10 以上版本的标准库。命令只复算已有比较数据，未启动模型。

~~~powershell
python -B -X utf8 summarize.py --input data --out recheck
~~~

如需在备份副本中刷新 HTML，执行以下两条命令。将保留 tables/findings.txt 中针对本批数据撰写的说明。

~~~powershell
python -B -X utf8 summarize.py
python -B -X utf8 report.py
~~~

## 从服务器原始日志复核

原始结果位于项目的 results/raw/phase8_consistency 目录下。目录中包含本轮的配置、独立工作进程脚本、串行轨迹和模型输出。可在保留相同目录结构的项目副本上运行以下命令。将 extract_pairs.py 复制至该项目根目录，并将命令中的 RUN_NAME 替换为 data/validation.json 中的 run_name。

~~~powershell
python -B -X utf8 extract_pairs.py --repo . --reference results/raw/phase8_consistency/RUN_NAME --out verified
~~~

参考按原始测试轨迹对全部输入去重，每个唯一输入串行运行一次，使用与历史结果相同的模型版本、温度 0、64 token、关闭前缀缓存、最多 1 条活跃序列。每次请求完成后才发送后续请求，计划间隔 1.5 秒。原始输出与补充的结束标记截断结果分别计算。每次出现的请求均计入主指标，重复输入间存在相关性，样本量不应解读为同等数量的独立问题。

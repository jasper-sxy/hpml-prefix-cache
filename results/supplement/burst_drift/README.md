# HPML · Burst 10、Burst 12、Drift 12

本包保存三组实验的本地复核资料。每组使用三个测试种子，同一条轨迹分别运行 LRU 和最终 DF，按种子改变先后顺序。模型、缓存预算、服务参数和测试文档与 Phase 7 对齐。每轮独立启动空缓存服务。实验目录使用服务器本地时间命名，原始时间戳按服务器记录保留。

## 阅读顺序

1. 在浏览器打开 HPML_Burst_Drift.html。选择达标率差、命中率差或首 token 等待时间 p99 差，展开逐种子明细。
2. tables/summary.csv 包含三种负载的全程和事件窗口平均值，tables/paired_by_seed.csv 保留配对差异、请求数与运行顺序，tables/runs.csv 记录 18 次独立运行的版本、时长、指标、抢占和校验值。
3. tables/project_windows.json 提供项目评估脚本的独立复算结果。config.yaml 是本次运行实际使用的配置。measurements/ 保留供本地复算的逐请求时间、缓存计数、请求标识、元数据和服务端汇总。未包含提示文本、模型权重和输出 token 序列。

## 结果口径

- 目标负载为平均到达率，每轮实际请求数随泊松到达和额外突发而变。有效吞吐使用达标请求数除以首次发送到末次完成的墙钟时间，单位为 req/s。数值可能略高于目标到达率。
- 达标要求 TTFT ≤ 300 ms，且 TPOT ≤ 35 ms。TPOT 使用端到端时长减去首 token 时间，再除以 63。每条请求生成 64 个 token。
- 有效吞吐增幅先在每个种子内计算 100 × (DF / LRU − 1)，再取三个种子的算术平均。SD 为三个配对增幅的样本标准差。全程和窗口的达标率、命中率、分位数先逐种子计算，再等权平均。未达标数和请求对数按种子求和。百分点差均为 DF 减 LRU。
- 窗口按相对第 150 秒的计划到达时刻分组，包含左端点，排除右端点。窗口中的 qualified_per_s 表示这些到达请求中最终达标的数量除以窗口秒数，不能用来表示该窗口内实际完成请求的速率。全程使用实际经过时间。
- all 为全部请求。Burst 额外报告 regular 和 injected，分别表示排除和仅保留第 150 至 155 秒内注入的 20 个一次性请求。Drift 在第 150 秒重排原有 80 篇文档的热度。
- hit_pct 为已缓存输入 token 数除以输入 token 总数，再乘 100。server_hit_fraction 为服务端计数器的比例，使用 0 至 1 表示。发生抢占时，两者可能不同。抢占是事件次数，同一请求可能多次被抢占。
- 控制实验使用 Qwen2.5-3B-Instruct，BF16，1,600 个块，每块 16 token，1,024 token 文档前缀，Zipf 0.9。DF 的半衰期为 30 秒，启用队列保护和继承。文档池校验值为 0274c44d8d4065e1。项目提交为 0e1807c，vLLM 分支提交为 f13f857。

## 离线复算

解压并在本目录打开 PowerShell。第一步和第二步仅需 Python 3.10 或更高版本的标准库。输出写入新的复核目录，不会启动 vLLM。

~~~powershell
python -B -X utf8 analyze_runs.py --input measurements --out recheck
python -B -X utf8 make_report.py recheck recheck/HPML_Burst_Drift.html
~~~

如环境中已有 NumPy，可进一步运行项目的原始窗口评估代码，与独立复算结果逐项对比。此步骤使用压缩包中的 eval/guardrail_windows.py 和 client/metrics.py。

~~~powershell
python -B -X utf8 verify_project.py --repo . --input measurements --out recheck
~~~

完整的原始实验、服务端日志和输入轨迹保留在 AutoDL 项目的 results/raw/phase8_guardrails/ 下。复算包内仅含此次分析所需的字段。原始 requests.jsonl 与输入轨迹的 SHA-256 已记录在 runs.csv 中，压缩文件另有独立的校验值。此次仅运行这三组 GPU 实验，未上传 W&B，也未写入 GitHub。

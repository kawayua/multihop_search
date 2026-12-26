# 知识图谱多跳搜索完整版

本仓库提供 MovieLens 知识图谱上的结构化多跳搜索实验，实现 BFS、A*、MCTS、GA 权重优化、路径价值分类器、专家规则、混合搜索和本地浏览器 Demo。系统接受预定义题目及关系模式，不提供任意自然语言解析。LLM 节点评分接口已实现但未真实调用，不纳入本次验收和实验结论。

## 环境和命令

仓库不包含 MovieLens 原始数据。请从 GroupLens 下载 `ml-latest-small.zip` 并解压到仓库外的同级目录 `../ml-latest-small`，确保其中存在 `movies.csv` 和 `ratings.csv`。也可通过 `--data` 显式指定解压目录。无需启动 Python 构建工具处理下载压缩包。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run.py --method split
python run.py --method compare --question q01463 --split test --trace
python demo.py --question q01463 --method mcts --split test
python web_demo.py
```

浏览器演示在本机启动，终端会显示访问地址。页面预选 `q01463` 与 MCTS，展示搜索答案和逐边图谱校验路径。需要指定 MovieLens 目录或端口时运行 `python web_demo.py --data PATH --port 8765`。

## 正式评测与烟测

`python run.py --method evaluate` 会重新按 seed=41 生成完整 train/valid/test 拆分，并把结果写入新的 `results/formal_<UTC时间>/` 目录；默认测试集为全量、每种方法重复 5 次、扩展预算 20,000、单次时间预算 2,000 ms、MCTS 迭代预算 1,500、LLM 每次运行最多 32 次调用。正式结果不覆盖旧烟测。

功能烟测可显式限制题数并写入独立目录：

```bash
python run.py --method evaluate --max-questions 6 --repeats 1 \
  --budget 200 --time-budget-ms 300 --mcts-iterations 50 \
  --result-dir results/formal_smoke_latest
```

正式评测建议使用 10 个分片。每个分片逐条写入 `records.jsonl`，完成后生成 `DONE`；进程中断时，用完全相同的参数和 `--resume` 继续，已完成记录不会重算。输出目录中的 `run_config.json` 会校验数据、图谱、源码和评测参数指纹，配置不一致时必须换用新的输出目录。

```bash
python -u run.py --method evaluate --shards 10 \
  --result-dir results/formal_20261222
python -u run.py --method evaluate --shards 10 --resume \
  --result-dir results/formal_20261222
```

每次运行目录包含 `run_metadata.json`、逐题 `per_question.csv`、`summary.json`、`ablations.csv`、GA 历史、分类器训练/验证/测试指标和图表。状态严格区分 `no_solution`、`expansion_budget_exhausted`、`iteration_budget_exhausted` 和 `time_budget_exhausted`。当前 [split_audit.json](data/split_audit.json) 显示完整拆分为 train 2555、valid 854、test 854，按用户起点无交叉，并覆盖 2/3/4 跳、多分支、类型负例和死路题。

## 正式评测结果

正式结果目录为 [results/formal_10shards_20261222](results/formal_10shards_20261222)。评测于 2026-12-22 完成，10 个分片全部完成并通过合并校验：

- 测试题：854 道；方法：10 种；重复：5 次；总记录：42,700 条。
- 每个分片包含 4,250 或 4,300 条记录，10 个分片均有 `DONE` 标记；合并后无重复、无缺失。
- 图谱包含 4,375 个实体和 115,406 条含逆关系三元组。
- 固定配置：扩展预算 20,000，单次搜索时间预算 2,000 ms，MCTS 迭代预算 1,500，评测 seed=17，数据拆分 seed=41。
- LLM 节点评分接口已实现，但本项目不进行真实网络调用；`llm_hybrid` 仅保留为本地回退和接口演示，不纳入本次验收，也不报告 LLM 性能增益、token 消耗或调用费用。

总体指标包含 4,270 条运行记录/方法，其中正题、类型约束负例和死路题混合统计。由于负例没有答案，方法比较应优先查看下面按题型拆分的指标：

| 方法 | 正题命中率 | 类型负例正确拒答率 | 死路正确拒答率 | 总体中位耗时 | 总体预算耗尽率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MCTS | **99.8%** | **100.0%** | **100.0%** | **16.2 ms** | **0.1%** |
| GA-A* | 85.8% | 92.3% | 92.1% | 370.3 ms | 10.5% |
| A* | 85.2% | 96.2% | 91.0% | **73.1 ms** | 9.3% |
| 分类器 | 83.2% | 89.7% | 74.4% | 372.5 ms | 15.1% |
| Hybrid | 76.5% | 89.6% | 75.4% | 493.9 ms | 17.8% |
| LLM Hybrid（本地回退） | 76.1% | 89.8% | 73.9% | 492.9 ms | 18.1% |
| BFS | 62.1% | 60.8% | 5.7% | 408.5 ms | 46.5% |
| A* h=0 | 61.9% | 59.8% | 5.7% | 434.5 ms | 47.0% |
| Expert Hard | 59.0% | 97.0% | 90.7% | 421.5 ms | 20.2% |
| Expert Soft | 57.8% | 93.1% | 91.0% | 583.1 ms | 22.4% |

正题命中率的分母是 `multi_branch` 题，共 1,830 条记录/方法；类型负例和死路题使用正确拒答率。MCTS 在当前结构化题集上表现最好；A* 的关系后缀可达性启发明显优于 BFS 和 `astar_zero`；GA-A* 的正题命中率略高于普通 A*，但耗时和预算消耗更高。

4 跳正题是主要难点：A* 命中率 55.7%，GA-A* 65.2%，分类器 56.4%，MCTS 约 99.8%；Hybrid 和本地回退 LLM Hybrid 分别为 41.5% 和 40.7%。时间预算耗尽是 4 跳方法命中率下降的主要原因。

模型验证结果见 [model_validation.json](results/formal_10shards_20261222/model_validation.json)：分类器训练、验证、测试集的 accuracy、precision、recall 均为 1.0，GA 的 3 个 seed 验证准确率和测试准确率也均为 1.0。这个结果需要谨慎解释，因为当前分类器特征中的 `completion_reachable` 与标签定义高度相关，不能单独作为独立泛化能力的证据。

正式结果文件：

- [per_question.csv](results/formal_10shards_20261222/per_question.csv)：42,700 条逐次运行记录。
- [summary.json](results/formal_10shards_20261222/summary.json)：按方法、跳数和题型分组的 100 组摘要。
- [ablations.csv](results/formal_10shards_20261222/ablations.csv)：重复 0 的正题消融记录。
- [run_metadata.json](results/formal_10shards_20261222/run_metadata.json)：运行配置、源码/数据指纹和完成状态。
- [figures](results/formal_10shards_20261222/figures)：准确率、扩展量和按跳数耗时图。

## 非 LLM 专项审计结果

非 LLM 专项结果目录为 [results/specialized/non_llm_audits_v1](results/specialized/non_llm_audits_v1)。本目录不包含真实 LLM 调用，且不覆盖正式全量基线。

- **MCTS 参数扫描**：在测试集抽取 30 道题，使用 3 个随机种子，扫描 100/300/1000/1500 次迭代、rollout 深度 1/2/4/8 和 50/200/1000/2000 ms 时间预算。90 条运行/配置的命中率从 34.4% 上升到 43.3%，预算耗尽率从 8.9% 降到 0%；结果见 `mcts_per_run.csv` 和 `mcts_summary.csv`，复核轨迹见 `mcts_traces/`。
- **GA 特征消融**：完整特征组在 5 个 seed 上 train/valid/test accuracy 均为 1.0；去除 `completion_reachable` 后三组准确率均约 0.7146，说明该特征与当前标签高度相关。去特征结果见 `ga_feature_ablation.csv`，不能把完整特征组的满分解释为独立泛化能力。
- **分类器专项评估**：已输出 accuracy、precision、recall、F1、specificity、混淆矩阵、特征 schema、泄漏指纹和误判案例。train/valid/test 的 F1 均为 1.0，但应结合 `completion_reachable` 泄漏风险解读。结果见 `classifier_metrics.json`、`leakage_audit.json` 和 `classifier_misclassified_cases.json`。
- **专家规则审计**：已记录关系模式不匹配、循环实体和无合法后缀三条规则的实际候选事件；规则触发汇总见 `rule_summary.csv`，逐条事件见 `rule_events.json`，金标路径误剪记录见 `overprune_cases.json`。当前金标路径没有被硬规则误剪。
- **Hybrid 模块消融**：已支持并运行无模块、GA-only、分类器-only、Expert Soft、Expert Hard、GA+分类器、GA+专家、分类器+专家和全非 LLM 组合。抽样 30 道题的逐题结果和汇总分别见 `hybrid_ablation_per_question.csv` 和 `hybrid_ablation_summary.csv`。

专项审计的抽样结果用于验证参数、指标和审计链路；正式性能结论仍以 854 道测试题、42,700 条记录的 [formal_10shards_20261222](results/formal_10shards_20261222) 为准。分类器、GA、专家规则和 Hybrid 的专项审计均未启用真实 LLM。

## 方法

- **状态与合法动作**：状态为当前实体、完整证据路径、已访问实体；候选动作是满足下一位置关系模板的图谱出边。终止条件是路径长度等于预期跳数且当前实体属于题目目标类型。状态预算、最大深度和 MCTS 模拟预算独立记录。
- **BFS/A***：BFS 按跳数扩展。A* 使用 `f=g+h`，`g` 为路径长度；`h` 对可完成关系后缀取剩余跳数下界，对不可完成后缀取无穷大并剪枝。该剪枝只依据图谱、关系模式和已访问状态，不使用金标答案。可达候选数量作为同 f 值的次序特征；A* `h=0` 保留作排序参照。
- **MCTS**：UCT 选择 `Q/N + sqrt(2)*sqrt(ln(parentN)/N)`；合法关系模板动作扩展，随机合法 rollout，精确目标到达奖励为 1、否则 0，逐节点回传。种子、迭代和时间预算可固定。
- **GA-A***：染色体是可达性、目标类型和分支潜力三个非负权重，归一化到和为 1。采用随机初始化、精英保留、均值交叉、高斯变异；只使用训练拆分拟合，验证拆分报告检查，测试拆分只做最终评价。
- **路径价值分类器**：用轻量逻辑回归估计合法前缀、实体类型、重复实体、后缀可达、目标类型匹配、归一化深度和历史成功等特征。使用训练集拟合，验证集评估；不把答案实体列表作为特征。
- **专家规则**：可检测关系模板不匹配、循环实体和无合法目标后缀。`expert` 软模式给候选惩罚并记录原因；`expert_hard` 硬模式剪掉关系模式不匹配分支，供独立消融比较，正确候选仍由本地图谱验证。
- **组合策略**：hybrid 使用 A* 关系后缀可行性剪枝作为主搜索；GA 权重合并手工潜力，分类器和可选 LLM 只作同优先级候选的 tie-break，专家规则软惩罚候选；任何方法均不能绕过图谱边校验。LLM 失败时分数回退为 0。

## LLM 配置

复制 `config/llm.example.json` 中的设置，并设置环境变量 `MULTIHOP_LLM_API_KEY`；也可以设置 `MULTIHOP_LLM_ENDPOINT` 和 `MULTIHOP_LLM_MODEL` 覆盖默认值。当前默认模型为 `测试deepseek-v4.1-flash-1214`，默认兼容接口基础地址为阿里云百炼提供的地址，适配器会自动补全 `/chat/completions`。API Key 不写入代码、配置、日志或结果文件，建议使用系统环境变量注入。调用、失败、token 和延迟会写入逐题记录；本地无密钥时不发送网络请求，记为未启用。价格依赖服务商实时计费，结果中标记未内置价格，不虚报成本。LLM 响应只解析 0—1 节点分数，不接受答案或边。

## 数据与评测

图谱由仓库内 MovieLens `ml-latest-small` 的电影、评分 CSV 重建，筛选标准为用户和电影评分数至少 5，评分 `>=4.0` 形成 LIKES，电影类型/年份形成 HAS_GENRE/RELEASED_IN，并加入明确标名的逆关系。题集包含 2—4 跳真实路径和目标类型不匹配的不可回答负例；按用户实体分组随机拆分 train/valid/test，种子为 41。金标只用于答案命中和路径验证，不用于搜索目标停止条件。当前源题规模有限，报告指标应视为课程级小样本结果。

逐题记录包括状态、答案、路径、扩展、步数、冗余比率、耗时、预算和专家拒绝原因；摘要按跳数与正负题型分组，报告中位数和 MAD。默认 CLI 为避免过长运行可自行调小预算；`run_experiments.py` 是固定一键实验入口。LLM 运行必须显式增加 `--llm`，并通过环境变量提供授权密钥。

## 本地浏览器演示

在本目录运行 `python web_demo.py`，然后打开终端显示的本机地址（默认 `http://127.0.0.1:8765/`）。端口被占用时可用 `python web_demo.py --port 8766`。结束演示时在终端按 `Ctrl+C`。

默认选择 3 跳正题 `q01463` 和 MCTS。可切换 4 跳正题、类型负例、死路负例，或选择正式测试集中的其他题目。页面直接运行现有搜索模块，展示答案、证据路径、搜索耗时与扩展节点数，并区分无解和预算耗尽。演示支持 MCTS、A*、BFS 和零启发 A*，不调用 LLM，不写入正式评测结果，也不需要额外安装前端依赖。

演示视频：[q01463_MCTS_Demo.mp4](presentation/q01463_MCTS_Demo.mp4)，时长 59 秒。

## 可视化

`python demo.py --question q0001 --method hybrid --split test` 输出 DOT 搜索轨迹和 JSON 记录。节点/拒绝事件来自真实算法 trace，最终证据路径以蓝色边标识。若本机安装 Graphviz，可自行渲染 DOT；JSON 产物可供其他可视化工具复核。

## 已知限制

- MovieLens 不是行业知识图谱，关系语义有限；“同类型电影年份”是课程结构化演示，不等同于真实业务问答。
- 小规模按用户拆分仍存在共享电影/关系模式的结构泄漏风险，且只有少量不同起点；不支持广泛泛化结论。
- 目标约束在基础题集由关系模式、跳数和目标类型表达。负例来自不匹配目标类型，不覆盖自然语言歧义。
- LLM 节点评分接口已实现但未实测；本项目不进行真实网络调用，LLM 不纳入本次验收，也不报告其性能增益、token 消耗或调用费用。
- 论文 Word、PPT、录屏视频和参考文献核验属于课程提交材料，尚未由本代码包自动生成。

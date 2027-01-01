# LAB4 V8 本地评测

基线为 Git 版本 `48c7bcc` 的 V7。V8 保留全部四个模型和原始超参数，只改推理和测试工具。当前目录中的改动位于本地分支 `perf/late-delivery`，未推送。

## 成绩

| 测试集 | 版本 | 同策略 | 已知图交叉协作 | 新图 | 本地 B |
| --- | --- | ---: | ---: | ---: | ---: |
| 规则队友，560 回合 | V7 | 12.5917 | 10.7208 | 9.7104 | 10.9667 |
| 规则队友，560 回合 | V8 | 12.8333 | 10.7319 | 9.8250 | 11.0732 |
| 换种子和队友，300 回合 | V7 | 12.6889 | 11.0778 | 10.4167 | 11.3492 |
| 换种子和队友，300 回合 | V8 | 12.8333 | 11.0389 | 10.4875 | 11.3940 |

两轮均使用本地 FastOvercookedEnv，每回合 400 步。每轮含 10 张公开图和每类 2 张生成图。每条件分别为 4 和 3 回合，交换角色，并按课程层级等权平均。第二轮用本地 port_weights_1 模型模拟学习型队友，温度 0.45。两轮都参与了版本选择。隐藏队友、地图、种子和官方 JaxMARL 的结果仍待验证。

第一轮净增 51 单，55 个回合提升、27 个下降。第二轮总订单持平，自协作增加 8 单，冻结队友少 8 单，规则队友持平。分层加权后两轮 B 都有小幅提升。另一版推迟路线压缩并收紧队友分类，两个 B 分别为 10.9982 和 11.3500，因此保留了当前方案。

## 改动与失败案例

- 自协作利用第二阶段规划的后续动作，对两人各自路径去除绕路和空等，用模拟器重放并核对交互、物品、锅状态及交付数。500 条随机计划中有 458 条缩短，另有一条等待出锅的专项测试。
- 在连通厨房持续跟踪队友与规则预测的吻合率。隔断图中，路径选择有限，沿用开局判断。传递侧缺少备用柜台时优先传盘，最后 22 步优先交付已经在煮或做好的汤。
- 让路时检查岔路是否通向死胡同。multiroom-3402 的 balanced 队友、角色 0、环境种子 3003、交换出生点、策略种子 4006、队友种子 8003，原策略退到走廊尽头后被堵，2 单。改后第 109 步向左让路，合计 10 单。
- 从 ZIP 独立加载，检查了根目录、依赖来源、重置、双角色合法动作和前 100 步批量 1 与 4 的首回合一致性。16 回合并行抽测 multiroom-3401，规则队友角色 0 和自协作的进程 CPU 时间分别约 18.34、47.03 秒，最大单次调用约 0.81、1.31 秒。未测正式容器的完整评测墙钟时间与峰值内存。

## 复测

从项目根目录执行。配对日志和 V7 快照保存在 `../submissions/lab4-v8/`。最后一项导航改动只能影响存在特定死胡同的地图，这两轮中符合条件的地图均为多房间图。最终日志已将全部多房间条件替换为改动后的重跑结果。

```powershell
python scripts/test_retiming.py
python scripts/compare_paired.py ../submissions/lab4-v8/base.jsonl ../submissions/lab4-v8/v8.jsonl
python scripts/compare_paired.py ../submissions/lab4-v8/check7.jsonl ../submissions/lab4-v8/v8-check.jsonl
python scripts/paired_eval.py --episodes 4 --output ../submissions/lab4-v8/retest.jsonl
python scripts/paired_eval.py --seed 7600 --styles self balanced frozen --episodes 3 --output ../submissions/lab4-v8/retest-check.jsonl
python -B scripts/package_and_verify.py --self-weights src/self_weights.npz --cross-weights src/cross_weights.npz --portfolio src/self_weights.npz src/port_weights_1.npz src/cross_weights.npz --cross-ensemble src/self_weights.npz src/cross_weights.npz src/ens_weights_2.npz --use-rollout --self-rollout --cross-rollout --rollout-horizon 30 --rollout-prior 0.25 --self-chunk-len 40 --self-lookahead 72 --self-samples 16 --fast-env --out ../submissions/lab4-v8/repacked.zip
```

重跑原版时在两条 paired_eval 命令中追加 `--src ../submissions/lab4-v8/v7/src` 并更换输出文件名。配好课程环境后，打包命令移除 `--fast-env` 即可用官方引擎做接口检查。完整开发评估使用 `python scripts/eval_bench.py --policy submission --episodes 16 --output runs/v8_16ep.json`。

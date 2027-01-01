# LAB4 V9 本地评测与复现

模型沿用 V8 的四份冻结 MAPPO 权重。新增公开训练图的轨迹搜索、可预测队友的短期搜索和堵路处理。没有使用隐藏编号、私人资料或跨回合记忆。

## V8 与 V9 的配对结果

每一对使用同一布局、环境种子、策略种子、队友种子和角色。每轮有 10 张公开图，另选 5 类各 2 张新图。每回合 400 步，交叉协作覆盖两个角色，B 按课程规定的层级加权。每个版本共 1,560 个回合。前三轮用于开发和修正，最后一轮在代码冻结后运行。不同轮次的队友和地图不同，仅比较同一行内的版本。

| 起始种子 | 队友 | 每条件回合 | 同策略 V8 → V9 | 交叉 V8 → V9 | 迁移 V8 → V9 | B V8 → V9 | 订单差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3000 | balanced、delivery、patient | 4 | 12.833 → 13.517 | 10.732 → 11.025 | 9.825 → 10.010 | 11.073 → 11.447 | +188 |
| 7600 | balanced、冻结策略 | 3 | 12.833 → 13.467 | 11.039 → 11.361 | 10.488 → 10.575 | 11.394 → 11.738 | +84 |
| 12600 | delivery、加噪策略 | 3 | 12.933 → 13.600 | 10.853 → 10.953 | 12.013 → 12.238 | 11.779 → 12.076 | +90 |
| 21500 | patient、加噪策略 | 4 | 12.733 → 13.567 | 10.858 → 11.033 | 10.622 → 10.525 | 11.326 → 11.612 | +20 |

使用 FastOvercookedEnv。冻结队友为本组 port_weights_1，温度 0.45。加噪队友使用 cross_weights，温度 0.7，另有 8% 随机动作。两者都是本地代理，未使用教师参数。正式 OJ 的种子、队友、时间和排名仍未知。第三轮发现死巷问题后重跑了第二、三轮中可能受影响的全部多房间新图，其他条件的几何结构不满足该修正的触发条件。

独立测试共 400 对，74 对提升、44 对退步。自协作多 31 单，加噪队友持平，patient 少 11 单。新图的瓶颈与环形布局仍有退步。建议进一步检查狭窄通路的路线预测和及时让路。

## 方法与取舍

1. 用训练好的三份自协作策略在 10 张公开训练图上每图生成 16 条轨迹。记录双人状态与动作，合并兼容转移，通过动态规划搜索交付较多且较早的路径，搜索过程中重新模拟锅计时。压缩后的公开图路线保存在 `src/routes.json`。实际运行依据观测到的地形、库存和锅状态寻找匹配点，用两名智能体的联合最短路径接入。任一玩家偏离位置、方向或持有物就退回在线策略。新图无法匹配时沿用 V8 的在线搜索。
2. 对行为可预测的规则型队友，用 11 条候选路径向前模拟最多 44 步，使用强化学习模型的首选目标作为先验。仅在预测状态匹配时沿用后续动作，最多沿用 11 步。隔断或取料、送餐路径过长时保留原来的模型规划。第一轮连通地图的 360 个交叉回合中，较窄的 7 路 34 步搜索较仅加入公开路线和解堵的版本多 48 单，11 路 44 步多 125 单，再按路程选择是否启用。
3. 反复对撞时错开行动。cramped_room 对冻结队友、角色 0、环境种子 3001、交换出生点时，原策略同抢一格，1 单变为 11 单。multiroom-13002 对 delivery、角色 1、环境种子 13600 时，死巷里缓存洋葱会吸引同伴堵住出口，修正后 0 单变为 10 单。
4. AI 辅助了代码编写、失败回合诊断、评测和记录整理。成员仍需核对结果并说明实际分工。

## 提交检查

`LAB4-v9.zip` 共 12 个根目录文件，约 7.10 MiB。SHA-256 为 `a5e0c73397b0e5b713112f4ea4b8e8a3f08c0881abbe29d18484212120c291f9`。已从独立进程加载并检查重置、动作类型、双角色和前 100 步批量大小 1 与 4 的首回合一致性。另做了 10 张公开图每图 16 回合的自协作测试。从 ZIP 解压抽测 6 个条件，每条件 16 回合，最大单次调用约 1.73 秒、单条件累计约 61.05 秒，均为本机进程 CPU 时间。未测 OJ 单核容器内的完整墙钟时间、峰值内存或实际成绩。

## 复测命令

在项目目录运行。训练图路线与冻结权重已在 src 下。重新搜索路线是可选步骤，默认写入项目旁的工作目录，核对后再替换 src/routes.json。原始 V8 快照和本次日志在 `../submissions/lab4-v9`，第一、二轮原始基线日志在 `../submissions/lab4-v8`。为防覆盖历史实验，以下输出采用单独文件名。

```powershell
python scripts/rollout_bank.py --seeds 16 --workers 12
python scripts/stitch_rollouts.py
python scripts/test_retiming.py
python scripts/paired_eval.py --episodes 4 --seed 21500 --styles self patient noisy --src ../submissions/lab4-v9/v8 --output ../submissions/lab4-v9/retest8.jsonl
python scripts/paired_eval.py --episodes 4 --seed 21500 --styles self patient noisy --output ../submissions/lab4-v9/retest9.jsonl
python scripts/compare_paired.py ../submissions/lab4-v9/retest8.jsonl ../submissions/lab4-v9/retest9.jsonl
python -B scripts/package_and_verify.py --self-weights src/self_weights.npz --cross-weights src/cross_weights.npz --portfolio src/self_weights.npz src/port_weights_1.npz src/cross_weights.npz --cross-ensemble src/self_weights.npz src/cross_weights.npz src/ens_weights_2.npz --use-rollout --self-rollout --cross-rollout --rollout-horizon 30 --rollout-prior 0.25 --self-chunk-len 40 --self-lookahead 72 --self-samples 16 --fast-env --out ../submissions/lab4-v9/v9-repacked.zip
```

安装课程指定 JaxMARL 后可去掉打包命令的 `--fast-env`，并用 `python scripts/eval_bench.py --policy submission --episodes 16 --output runs/v9_official_local.json` 运行课程模拟器开发评测。

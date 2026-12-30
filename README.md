# AI3002 LAB4：多智能体协作强化学习（Overcooked）

小组协作代码仓库，包含基于 **CTDE MAPPO + FCP + 程序化地图域随机化** 训练的循环 GRU 策略、纯 NumPy 零依赖推理框架、无通信自博弈束搜索与跨伙伴自适应 MPC 规划器、训练/评测脚本以及实验日志。

> 正式任务说明见 [lab4.pdf](lab4.pdf) / [README.txt](README.txt)，截止时间：**2027-01-04 06:00**。

## 当前进度与核心成绩

| 版本 | 说明 | 综合分 `B` | `self` | `cross` | `transfer` | 耗时 / 备注 |
|---|---|---:|---:|---:|---:|---|
| OJ `#203` (`v6`) | 真实 OJ 提交（120/120 条件） | **10.610** | 12.465 | 9.445 | 10.502 | `1694.159s`（上限 `1800s`） |
| 本地 `v7`（当前 `src/`） | 2-Stage Top-3 72 步纯缓存自博弈束搜索 + 严格贪心判定（MLP 误判率降至 `0.9%`）+ 跨伙伴礼让/防堵/急救援 | 本地 50 未见图 `10.634` (`weak/zero=0`) | **12.733**（16ep 官方 Engine） | 3 类贪心 `10.49–10.65` / 3 类 RL `10.52–11.41` (`zero=0%`) | 50 未见图 **10.634** | 预计 OJ 耗时大幅低于 `#203` |

当前 `src/*.npz` 包含 4 个冻结推理权重（合计约 `7.6 MiB`），克隆仓库后可直接运行评测与打包：

- `src/self_weights.npz`：`v3_full_s42/best_weights.npz`（128 维特征、256 隐层，通用强基座）
- `src/port_weights_1.npz`：`v4_self_spec/best_weights.npz`（自博弈专精）
- `src/cross_weights.npz`：`v4_cross_spec/ckpt_u200.npz`（跨伙伴专精）
- `src/ens_weights_2.npz`：`v6_robust_cross/best_weights.npz`（1200 张生成图 + 9 组 FCP + 含噪/慢速/专精/空闲伙伴微调）

## 目录结构

```text
LAB4/
├── src/                         # OJ 提交目录（纯 NumPy 推理，无 JAX/PyTorch 依赖）
│   ├── submission.py            # Agent 接口：模式切换、3 模型对数概率集成、严格回合独立
│   ├── kitchen_core.py          # 地图无关几何分析、128 维特征、16 宏观动作与伙伴感知导航
│   ├── nn_policy.py             # 纯 NumPy GRU Actor 推理 + 运行时 BLAS 单线程锁
│   ├── rl_rollout_planner.py    # Mode A 自博弈 2-Stage 束搜索 & Mode C 闭环 RL-MPC + 防死锁守卫
│   ├── config.json              # 推理与规划超参数配置
│   ├── *.npz                    # 当前冻结的 4 组推理权重
│   ├── policy_lib.py            # 官方提供的参考规则/PPO 辅助库
│   ├── dev_run.py               # 官方本地冒烟测试
│   └── arena/                   # 官方 JaxMARL 适配器与地图生成器
├── scripts/                     # 训练、压测、诊断与打包脚本
│   ├── train_rl.py              # 多进程 NumPy 采样 + JAX/Optax 静态形状 CTDE MAPPO 训练
│   ├── rollout_worker.py        # 并行采样 Worker
│   ├── partner_bots.py          # 多样化训练队友池（Greedy/Specialist/Idle/FCP）
│   ├── train_mlp_teachers.py    # 复现 OJ ReferenceAgent(mode='ppo') 的 2 层 tanh MLP 教师训练
│   ├── fast_env.py              # 与官方 JaxMARL Engine 对齐的纯 Python 快速模拟器
│   ├── eval_bench.py            # 官方 Engine 完整评测（16 回合/条件）
│   ├── stress_audit_oj.py       # 50 张未见生成图 + 11 类异质队友压力测试
│   ├── test_self_and_mlp.py     # 16ep 自博弈 + 真实 2 层 MLP 教师跨伙伴评测
│   ├── time_audit.py            # 1-CPU 耗时与 max_batch 审计
│   └── package_and_verify.py    # 打包 submission_bundle.zip 并做隔离环境与 B=1==B=4 独立性校验
├── runs/                        # 实验训练日志（*.jsonl）与官方评测 JSON（中间 *.npz 已 gitignore）
├── results/                     # 基准校验结果
├── public-maps.json             # 10 张公开已知地图
├── environment.yml              # Conda 环境定义
└── requirements-simulator.txt   # 模拟器依赖版本
```

## 环境配置（WSL2 / Linux）

```bash
conda env create -f environment.yml
conda activate ai3002-lab4
python -m pip install --no-deps git+https://github.com/bold-lab-ai/JaxMARL.git@200a9bd6df9217e7b30fc1e65337ad11c9de0f51
```

## 常用命令

```bash
# 1. 官方冒烟测试
python src/dev_run.py --map cramped_room --policy submission --partner greedy --role 0 --episodes 4

# 2. 1-CPU 耗时与 max_batch 审计（检查 5s/batch、120s/cond、30min 总时限）
python scripts/time_audit.py

# 3. 50 张未见生成图 + 11 类队友压力测试
python scripts/stress_audit_oj.py

# 4. 训练与评测同构 2 层 tanh MLP PPO 教师（约 6 分钟）
python scripts/train_mlp_teachers.py 101 180
python scripts/test_self_and_mlp.py

# 5. 官方 JaxMARL Engine 全量 16 回合评测
python scripts/eval_bench.py --policy submission --episodes 16 --output runs/official_engine_eval_v7_16ep.json

# 6. 训练示例（CTDE MAPPO）
python scripts/train_rl.py --mode robust_cross --seed 777 --updates 160 --workers 14 --out runs/my_exp

# 7. 打包 OJ 提交 ZIP 并执行隔离环境 + 严格回合独立性校验
python scripts/package_and_verify.py \
  --self-weights src/self_weights.npz \
  --cross-weights src/cross_weights.npz \
  --portfolio src/self_weights.npz src/port_weights_1.npz src/cross_weights.npz \
  --cross-ensemble src/self_weights.npz src/cross_weights.npz src/ens_weights_2.npz \
  --use-rollout --self-rollout --cross-rollout \
  --rollout-horizon 30 --rollout-prior 0.25 \
  --self-chunk-len 40 --self-lookahead 72 --self-samples 16 \
  --out submission_bundle.zip
```

## 小组协作规范

- 开发新改动建议基于 `main` 新建功能分支（如 `feat/cross-mlp-adapt`、`exp/self-beam`、`docs/report`），PR 合并前请至少通过 `src/dev_run.py` 与 `scripts/time_audit.py`。
- **不要提交** `*.zip`、`dev-result.json` 以及 `runs/**/*.npz` 中间权重；实验日志（`train_log.jsonl`、评测 `.json`）请保留在 `runs/` 中以便后续写报告和作图。
- 正式 OJ 推理严格限制：**1 CPU、2 GiB RAM、无网络、无 JAX、单批 ≤5s、单条件 ≤120s、总耗时 ≤30min、并行回合间严格独立无记忆交换**。

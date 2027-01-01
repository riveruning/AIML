# LAB4 V11 模型选择与限时核验

本轮优先保证完整评测能够结束，在此基础上提高综合平均订单。交付文件为 `../submissions/lab4-v11/LAB4-v11.zip`，大小 7,444,101 字节，根目录 12 个文件。SHA-256 为 `bb90733062af60bd9bdab98fada8661183bc2ae6d0063ea01cdda578189fcdff`。最终包在留出集评估前冻结。没有向 OJ 提交。

## 分数与评测方式

每轮 20 张图、120 个条件、每条件 16 回合、每回合 400 步，共 1,920 回合。10 张公开图各有 1 个自协作条件和 3 个陌生队友各 2 个角色。10 张生成图各有 1 个自协作条件和 2 个队友各 2 个角色。按角色、队友、地图、类别逐层等权，迁移赛道在各图按自协作与交叉协作各占一半，再用 2∶3∶2 加权。

| 评测集与版本 | 已知图自协作 | 陌生队友 | 迁移 | 本地 B | 总订单 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 快速模拟器开发集 V10.1 | 13.5417 | 11.1354 | 9.9984 | 11.4981 | 21,286 |
| 快速模拟器开发集 V11 | 14.0271 | 11.3059 | 10.0664 | 11.7292 | 21,529 |
| 快速模拟器留出集 V10.1 | 13.5667 | 11.0802 | 11.2406 | 11.8365 | 22,254 |
| 快速模拟器留出集 V11 | 14.0021 | 11.2722 | 11.3836 | 12.0840 | 22,565 |
| 课程引擎留出集 V11 | 14.0271 | 11.2701 | 11.3891 | **12.0918** | 22,578 |

开发集起始种子为 9100，额外开发种子为 41000。留出集起始种子为 58000，生成图种子为 58001、58002、58101、58102、58201、58202、58301、58302、58401、58402。公开图在全部评测中保留。留出集的生成布局及回合随机数未用于本轮调参。课程引擎与快速模拟器在同一批留出布局使用各自的随机数算法，不能按同一回合逐一比较。不能把不同测试集间的绝对分差全部归因于模型。

- 开发集较 V10.1 提升 0.2312，增加 243 单。留出集提升 0.2475，增加 311 单。留出回合里 434 局提升、173 局退步、1,313 局不变，其中自协作 115 局提升且没有退步。留出集上两个版本在加噪队友的总单数持平，冻结策略队友多 1 单。主要收益来自自协作和可预测队友，正式教师策略如果不同，收益会变化。
- 保持各条件不变，条件内配对重采样 1,000 次，随机数种子 1337。开发集 B 增量的 95% 区间约为 0.208 至 0.257，留出集约为 0.222 至 0.272。这只反映固定条件下的回合波动，不覆盖隐藏地图与教师的变化。
- 已知图使用 balanced、delivery、本组 port_weights_1 冻结策略（温度 0.45）。新图使用 delivery、本组 cross_weights 加噪策略（温度 0.7 和 8% 额外噪声）。两个学习型队友的权重也出现在本组组合策略中。未获得正式教师模型与隐藏清单。这些均为本机结果，不能据此承诺 OJ 分数或名次。

## 方案与取舍

1. **公开图离线搜索**。新增 Java 联合动作束搜索，用压缩状态比较位置、交互朝向、物品、锅和传递柜台。生成 200 条候选轨迹，结合原有 160 条强化学习轨迹，在兼容状态间转接。动态规划保留更多交付和更早完成的路径。每条路径回放核验后再选择。已知厨房第一步即可入轨，避免在第 400 步前少交一单。在线只根据可见地形与当前状态匹配，玩家偏离立即退出。ZIP 无需 Java。
2. **新图双路线对比**。第一次自协作规划后，从同一个模拟状态生成两条后续路线，逐步分摊到第 8 至 29 步。比较模拟交付量，并计入接入路线的时间余量。路线由静态地形和冻结参数决定。真实回合的随机数、动作历史、队友判断和神经网络记忆相互独立。一次只保留有限的候选，不恢复 V9 对每个实时状态反复做大搜索的做法。
3. **陌生队友**。当队友拿着盘子接近熟汤时，允许提前带洋葱去锅边。柜台交接同时考虑送出和接收两边的路程。用实际动作比较两种取盘偏好。保持每局搜索至多 44 次、每次至多 44 步、宽度 11 的限制。每次最多用 11 步，失配会丢弃后续计划。狭窄且隔开的通道替换第三个集成成员，沿用已训练权重。开放区域替换同一成员在额外开发集上收益不稳定，未采用。
4. **保留退步记录**。在开发集的已知瓶颈图，陌生队友场均少 0.25 单。在已知多房间图同一指标多约 0.865 单。在新图上直接对每段的候选重排导致额外开发集自协作从 12.494 降至 12.281，因此放弃。没有使用隐藏编号、私有队友或线上提交反馈选参。
5. **限线程**。原包在本机有环境变量已经显示 1 而实际 OpenBLAS 仍为 24 个线程的情况。V11 在导入 NumPy 前设置线程数，对宿主预加载的 NumPy 也尝试限制相应的已加载数值库。用 NumPy 2.2.6 将初始线程数人为设置为 8 后，先加载宿主或先加载提交均实测为 1。没有证据表明原服务器也采用相同线程数。

## 单核串行复核

使用课程的 `src/arena/engine.py` 和指定版本 JaxMARL。测试脚本在每个条件启动一个新的独立 Python 子进程，从 ZIP 解压目录导入模型。用 `-I -S -B` 禁用用户环境、站点包及字节码写入，子进程只额外加载独立的 NumPy 2.2.6。Windows CPU 亲和性限制并回读核实为一个逻辑核。自协作的两个实例在同一个子进程内顺序执行。宿主负责模拟器和本地队友，未对宿主限核。条件之间串行，使用 JSON 管道，子进程只接收角色、回合种子与公开观测。同一布局的环境对象由宿主复用，每个条件独立重置。

| 测量项 | V11 本机实测 | 课程上限 |
| --- | ---: | ---: |
| 完整串行墙钟时间（含模拟器启动及编译、队友、子进程、通信） | 479.941 秒 | 1,800 秒 |
| 最慢启动、权重加载与重置 | 0.948 秒 | 30 秒 |
| 最慢批量调用（含通信） | 0.381 秒 | 5 秒 |
| 单条件最大累计推理（含通信） | 4.899 秒 | 120 秒 |
| 学生进程峰值工作集 | 55.18 MiB | 2 GiB |

上述时间均通过本地限制检查。共 768,000 次联合动作，动作类型和范围全部通过检查。总推理含通信 234.97 秒，最慢整个条件约 8.465 秒。所有测试集均无零订单回合。课程引擎本地 B 为 12.0918，固定条件内回合重采样的 95% 区间约为 12.0674 至 12.1166。最弱条件是 handoff-58302 搭配 delivery 的角色 1，平均 6.5 单。这里的峰值是学生进程工作集，没有实际施加 2 GiB 硬限制。未复刻 OJ 的 Linux 容器、网络隔离、文件系统权限、教师环境或平台排队行为。

| 课程引擎地图类别 | 已知自协作 | 已知交叉 | 新图自协作 | 新图交叉 |
| --- | ---: | ---: | ---: | ---: |
| 开阔 | 12.469 | 10.354 | 13.969 | 12.438 |
| 环形 | 16.333 | 12.049 | 9.563 | 8.398 |
| 瓶颈 | 13.000 | 10.438 | 14.688 | 13.242 |
| 隔断 | 17.333 | 14.083 | 8.125 | 7.039 |
| 多房间 | 11.000 | 9.427 | 14.281 | 12.148 |

## 核验记录

- 五张额外生成图上，批量 1 与批量 16 中指定回合的 400 步动作一致，覆盖自协作、两种角色与规则队友。测试还检查重置、搜索复制隔离、角色互换后的同锅交互和搜索预算。
- 运行 `scripts/verify_fast_env.py`，10 张公开图各 2 回合使用相同初始状态与混合动作，课程引擎和快速模拟器的奖励、玩家、物体和锅格计时逐步一致。
- 对 ZIP 做了 CRC 检查及逐文件字节比较。所有脚本、路线与 4 个权重和当前源码一致，配置按 JSON 对象比较一致。最终目录 `../submissions/lab4-v11` 中的 `verification.json` 记录摘要，`course-v11.jsonl` 为课程引擎测试，`holdout-base.jsonl` 和 `holdout-v11.jsonl` 为快速模拟器留出集配对结果，`dev-final.jsonl` 为原开发集复测。V10.1 的开发集基准记录在 `../submissions/lab4-v10.1/after.jsonl`。

## 复测与训练产物

在独立仓库根目录执行。下列命令复用已经下载到工程旁的测试依赖，输出到独立目录。日志文件使用独占创建模式，重复运行时请使用新文件名。重新压缩的 ZIP 因时间戳变化可能有不同哈希。

```powershell
python -B scripts/package_and_verify.py --self-weights src/self_weights.npz --cross-weights src/cross_weights.npz --portfolio src/self_weights.npz src/port_weights_1.npz src/cross_weights.npz --cross-ensemble src/self_weights.npz src/cross_weights.npz src/ens_weights_2.npz --use-rollout --self-rollout --cross-rollout --rollout-horizon 44 --rollout-prior 0.25 --self-chunk-len 40 --self-lookahead 72 --self-samples 16 --fast-env --out ../submissions/lab4-verify11/LAB4-v11.zip
python -B -m zipfile -e ../submissions/lab4-verify11/LAB4-v11.zip ../submissions/lab4-verify11/v11
python -B scripts/test_runtime.py --src ../submissions/lab4-verify11/v11
python -I -S -B scripts/check_threads.py ../submissions/lab4-verify11/v11 --numpy-dir ../submissions/lab4-v11/ojlib --preload
python -B scripts/budget_eval.py --workers 9 --seed 58000 --src ../submissions/lab4-v10.1/v10.1 --output ../submissions/lab4-verify11/holdout-base.jsonl
python -B scripts/budget_eval.py --workers 9 --seed 58000 --src ../submissions/lab4-verify11/v11 --output ../submissions/lab4-verify11/holdout-v11.jsonl
python -B scripts/compare_paired.py ../submissions/lab4-verify11/holdout-base.jsonl ../submissions/lab4-verify11/holdout-v11.jsonl
$env:MPLCONFIGDIR = (Resolve-Path '../submissions/lab4-v11').Path + '\mpl'; python -I -B scripts/course_budget.py --src ../submissions/lab4-verify11/v11 --numpy-dir ../submissions/lab4-v11/ojlib --sim-path ../submissions/lab4-v11/simlib ../submissions/lab4-v11/simextra ../submissions/lab4-v11/JaxMARL --output ../submissions/lab4-verify11/course-v11.jsonl
```

本机 Python 3.13.1，JAX 和 jaxlib 均为 0.6.2，Flax 0.10.6。JaxMARL 仓库检出课程指定的 `200a9bd6df9217e7b30fc1e65337ad11c9de0f51`。仿真宿主和学生进程各用独立目录内的 NumPy 2.2.6。课程开发环境文件中的 NumPy 版本与评测推理版本不同，本次优先使用评测版。Windows Ubuntu 子系统无法启动，改在本机原生 Windows CPU 环境运行。依赖仅用于本地评测，不在提交包中。安装记录如下。

```powershell
python -m pip install --target ../submissions/lab4-v11/ojlib --no-deps --only-binary=:all: --disable-pip-version-check --retries 1 --timeout 12 numpy==2.2.6
python -m pip install --target ../submissions/lab4-v11/simlib --only-binary=:all: --disable-pip-version-check --retries 1 --timeout 20 --no-compile --quiet jax==0.6.2 jaxlib==0.6.2 numpy==2.2.6 flax==0.10.6 optax==0.2.5 chex==0.1.90 gymnax==0.0.9 safetensors
python -m pip install --target ../submissions/lab4-v11/simextra --only-binary=:all: --no-compile jaxtyping==0.3.11
git clone --no-checkout --filter=blob:none https://github.com/bold-lab-ai/JaxMARL.git ../submissions/lab4-v11/JaxMARL; if ($LASTEXITCODE -eq 0) { git -C ../submissions/lab4-v11/JaxMARL checkout --detach 200a9bd6df9217e7b30fc1e65337ad11c9de0f51 }
```

可选的离线重建依赖 JDK 21 和之前保存的 V9 训练候选（`../submissions/lab4-v9/rl_*.json`）。需要从头生成这 160 条轨迹时请使用 V10.1 版本的规划代码和 `scripts/rollout_bank.py --seeds 16`。下面命令写入搜索目录，预先保存的最终推理路线在 `src/routes.json`。两档动态规划结果与原始搜索候选复核后，选出的文件与提交包中的路线文件 SHA-256 相同。

```powershell
python -B scripts/plan_kitchens.py --java-home 'C:/Program Files/Java/jdk-21' --width 2500 --folder beam1 --variants 0 1 2 4 7 --workers 6
python -B scripts/plan_kitchens.py --java-home 'C:/Program Files/Java/jdk-21' --width 24000 --folder beam2 --variants 0 4 8 --workers 5
python -B scripts/plan_kitchens.py --java-home 'C:/Program Files/Java/jdk-21' --width 9000 --folder beam3 --variants 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 --workers 5 --maps known-open known-ring known-bottleneck known-handoff known-multiroom forced_coord coord_ring counter_circuit
python -B scripts/stitch_rollouts.py --folders ../submissions/lab4-v11/beam1 ../submissions/lab4-v11/beam2 ../submissions/lab4-v11/beam3 --beam 1000 --workers 5 --out ../submissions/lab4-v11/routesDP.json
python -B scripts/stitch_rollouts.py --folders ../submissions/lab4-v11/beam1 ../submissions/lab4-v11/beam2 ../submissions/lab4-v11/beam3 --beam 6000 --workers 5 --out ../submissions/lab4-v11/routesWide.json
python -B scripts/plan_kitchens.py --select ../submissions/lab4-v11/routesDP.json ../submissions/lab4-v11/routesWide.json --banks ../submissions/lab4-v11/beam1 ../submissions/lab4-v11/beam2 ../submissions/lab4-v11/beam3
Get-FileHash src/routes.json,../submissions/lab4-v11/selected.json
```

AI 辅助完成离线搜索、组合策略选择、部署排查、对照评测与记录。四份权重沿用上轮已训练的模型，本轮未从头训练神经网络。小组成员分工、提交编号与正式分数以实际记录为准。

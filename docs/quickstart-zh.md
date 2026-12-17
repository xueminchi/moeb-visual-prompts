# 视觉检索指令敏感性实验

[研究问题与英文入口](../README.md) · [实验细节](methods.md) · [验证范围](verification.md)

## 两轮 GEPA 搜索

[NoCaps 实验](../gepa-pilot/README.md)单独检验 GEPA 能否改进 EmbeddingGemma 2 的默认指令。两轮分别允许 1–12 个词和 1–3 个词。两个随机种子和手工候选池在两轮中都选回了 `search result`。两轮的留出图片不同，分数只在各轮内比较。查看[全部候选](../gepa-pilot/selection.csv)和[留出结果](../gepa-pilot/held.csv)。

## 先复核已分享的结果

在仓库根目录执行 **`sh reproduce.sh`**。需要 Python 3.12，首次运行会在仓库内创建专用环境并安装依赖。后续复核无需网络或 GPU，输出位于 `runs/replay/`。

如需自行管理环境，也可以分步执行。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m moeb replay
python -m moeb figures runs/replay
python -m moeb.prompt_search replay
```

第一条实验命令读取打乱顺序后的逐查询统计量，按目标聚类进行 10,000 次配对重采样，重建 12 张表并与参考值核对。第二条生成三张 PNG 和三份 PDF。最后一条单独核对两轮 GEPA 的选词记录、逐图得分和配对区间，输出 72 行候选记录和 17 行留出结果。结果写入 `runs/replay/`。只需快速检查文件时，用 `python -m moeb verify`。

| 想确认的问题 | 看哪一列 |
|---|---|
| [GitHub 留言](https://github.com/embeddings-benchmark/mteb/issues/5363#issuecomment-7757258068)中 COCO 的指令槽结果 | [task_answers.csv](../reference/task_answers.csv) 筛选 coco，查看 shift 和 gain |
| 同一句话直接加在查询前面 | [prefix_answers.csv](../reference/prefix_answers.csv) 筛选 coco、full，查看 gain |
| 更大的偏移是否带来更大收益 | [偏移和得分图](../figures/shift_gain.png)，以及 Mars 的 rank_by_shift 和 gain |
| 只改一个动词，哪些前十候选发生变化 | [检索稳定性图](../figures/retrieval.png) 和 [main.csv](../reference/main.csv) 中的 P2_change |
| 三种模型用相同正文前缀时的表现 | [正文前缀对照图](../figures/prefix_comparison.png) |

这里的 P0 保留空指令槽，D 为模型原生默认。Gemma 的 D 是 search result，Qwen 的 D 与 P1 实际输入相同。CLIP 的任务元数据不会改变编码文本。把任务指令直接拼入正文属于另一组对照。

## 从数据和模型重新运行

在具备 NVIDIA GPU 和 FFmpeg 动态库的 Linux 机器上，另建 Python 3.12 环境，按[英文入口](../README.md)安装锁定环境。使用 Hugging Face 下载前确认相应仓库的访问要求。本仓库不附带原数据和模型。

```sh
python -m moeb fetch clip flickr
python -m moeb run clip flickr
python -m moeb report runs/pilot --output runs/pilot-tables
```

默认只采样 32 个目标簇。完整跑单项时加 `--full`，对应汇总输入为 `runs/full`。全量矩阵用 `python -m moeb fetch all` 和 `python -m moeb matrix --full`，可以按已完成的模型和任务恢复。新实验采用独立输出目录。完整复跑可能受硬件、抽帧与浮点排序影响，原实验边界与实测范围见[验证记录](verification.md)。

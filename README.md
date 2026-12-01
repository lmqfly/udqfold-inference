# UDQFold 最小推理包

从蛋白质或 RNA 的三维骨架预测序列。目录只包含最终学生的推理权重、必要架构和结构读取代码；不包含教师模型、训练数据、优化器状态、训练日志或旧实验权重。

蛋白质和 RNA 使用同一个命令行，但分别使用各自的模型。默认采用对应任务的三个学生等权集成；也可以指定一个学生以减少推理耗时。

## 安装

建议使用 Python 3.10 或更新版本，并在独立环境中安装依赖：

```bash
python -m venv .venv
# Linux/macOS：source .venv/bin/activate
# Windows PowerShell：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

依赖为 PyTorch、NumPy 和 Biopython。无需 PyTorch Lightning、torch-scatter 或原始项目的训练环境。使用 NVIDIA GPU 时，应安装与本机驱动兼容的 PyTorch CUDA 发行包；CPU 也可推理。

## 最小命令

在本目录运行：

```bash
# 蛋白质：输入结构，输出 FASTA
python predict.py --task protein --input protein.pdb --output protein.fasta

# RNA：PDB 与 mmCIF 均可
python predict.py --task rna --input rna.cif --output rna.fasta
```

权重路径相对 `predict.py` 所在目录解析，不要求将本目录加入 Python 路径。也可以使用脚本的绝对路径，从其他目录运行。

只处理指定链、使用指定设备，并保存残基映射：

```bash
python predict.py --task protein --input complex.cif --chains A B --device cuda:0 --output designs.fasta --metadata designs.json
```

快速单学生推理：

```bash
python predict.py --task protein --input protein.pdb --member 45 --device cpu --output protein.fasta
python predict.py --task rna --input rna.pdb --member 8 --output rna.fasta
```

采样多个候选序列：

```bash
python predict.py --task rna --input rna.pdb --temperature 0.5 --num-sequences 5 --seed 42 --output candidates.fasta
```

## 参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--task` | 必填 | `protein` 或 `rna` |
| `--input` | 必填 | 本地 `.pdb`、`.cif` 或 `.mmcif` 结构文件 |
| `--output` | `-` | FASTA 输出路径；`-` 表示标准输出 |
| `--chains` | 所有匹配任务的链 | 空格分隔的链 ID，例如 `--chains A B` |
| `--device` | `auto` | 自动选择 CUDA/CPU；也可指定 `cpu` 或 `cuda:0` |
| `--member` | `all` | 全部三个学生；蛋白质可选 `43`、`44`、`45`，RNA 可选 `6`、`7`、`8` |
| `--temperature` | `0` | `0` 为逐位置取最大分数；正数为按温度采样 |
| `--num-sequences` | `1` | 每条链生成的序列数量；生成多样候选时使用正温度 |
| `--seed` | `42` | 采样随机种子 |
| `--skip-missing` | 关闭 | 显式跳过缺少必要原子的残基；否则遇到缺失时终止并提示 |
| `--metadata` | 不写入 | 可选 JSON 输出，记录链、残基映射、跳过残基和推理设置 |
| `--threads` | `4` | PyTorch CPU 线程数 |

## 输入与输出约定

- 仅读取结构文件的第一个模型。多条链分别推理、分别输出 FASTA 记录；模型不建模链间界面，也不将混合蛋白质/RNA 复合物联合设计。
- 蛋白质每个残基需要 `N`、`CA`、`C`、`O` 四个骨架原子。
- RNA 每个残基需要 `P`、`O5'`、`C5'`、`C4'`、`C3'`、`O3'` 六个骨架原子；`O5*` 等星号原子名会规范化为撇号形式。本包用于 RNA，不支持 DNA 序列设计。
- 序列预测只使用结构坐标。读取残基类型用于识别目标聚合物，不将原生序列作为模型输入。
- 缺原子默认报错，避免输出与输入残基静默错位。若使用 `--skip-missing`，输出序列只对应保留下来的残基；建议同时使用 `--metadata` 保存原始残基编号、插入码和跳过信息。
- 只读取实际坐标记录，不利用 SEQRES 补全完全未解析的残基。核苷酸配体可能被识别为 RNA；复合物输入建议用 `--chains` 明确指定目标链。
- 非自回归预测逐位置生成字符；正温度用于增加候选多样性，不保证生成序列具有实验可行性。
- RNA 输出限制为 `A/U/G/C`，对应模型 33 类输出头中的第 20–23 类；蛋白质输出为20种标准氨基酸。RNA 历史评估曾对完整33类取最大值，因此若其他类别获胜，规范化输出策略可能与历史统计略有差异。

## 包含的最终模型

| 任务 | 架构 | 学生种子 | 默认集成 |
|---|---|---|---|
| 蛋白质 | VA5-DQMP | 43、44、45 | 三学生原始 logits 等权平均 |
| RNA | `aligned_full` | 6、7、8 | 三学生原始 logits 等权平均 |

保留的是每个学生按验证集标准选定的最终 checkpoint：蛋白质按逐分子恢复率中位数选择，RNA 按全残基 pooled recovery 选择。没有包含另行按测试集挑选的替代 checkpoint。

权重已从训练 checkpoint 中导出，只保存模型配置及模型参数；通过严格参数匹配加载。`weights/manifest.json` 记录文件哈希、学生种子和导出来源。默认 KNN：蛋白质 `k=30`、无自环；RNA `k=29`、有自环，与对应恢复实验一致。

模型记录的参考测试中位数为：蛋白质三学生集成 **54.77%**（CATH4.3，1,864个样本），RNA 三学生集成 **50.00%**（RDesign 测试集，223个样本）。这些成绩限于对应实验数据与评估流程。蛋白质学生上游的教师权重经过测试集调参，属于探索性结果，不能当作独立测试结论；RNA 本轮没有用测试集调整教师或学生集成权重。

## 文件结构

```text
udqfold_inference/
├── predict.py                 统一命令行入口
├── requirements.txt           推理依赖
├── README.md
├── udqfold/                   推理、结构解析与必要架构
│   └── architecture/
└── weights/
    ├── manifest.json
    ├── protein_s43.pt
    ├── protein_s44.pt
    ├── protein_s45.pt
    ├── rna_s6.pt
    ├── rna_s7.pt
    └── rna_s8.pt
```

原始训练目录不是运行依赖。复制整个文件夹并安装依赖后即可使用。

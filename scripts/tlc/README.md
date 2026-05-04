# TLC Batch Eval (Windows / PowerShell)

这个目录提供一个最小可复用的批量评测入口，便于你做 ablation 并记录结果。

默认参数按 **RTX 4060 一类 8 GB 显存** 调校：**4bit 量化 + 较短 `MaxNewTokens`**，避免 7B 全精度或过长生成 OOM。

## 1) 准备数据

- 图片放到一个文件夹，例如：
  - `playground/data/my_eval/images`
- 问题文件用 jsonl（每行一个样本），可从模板复制：
  - `scripts/tlc/questions_template.jsonl`

字段要求：
- `question_id`: 整数或字符串ID
- `image`: 图片文件名（相对 `--image-folder`）
- `text`: 问题文本

依赖：`conda` 环境中需安装 **`bitsandbytes`**（4bit 用）、并已缓存视觉塔（可用 `scripts/tlc/download_clip_cache.py`）。

## 2) 运行批量评测

在仓库根目录执行（**默认已开启 `-Load4bit`，默认 `-MaxNewTokens 64`**）：

```powershell
.\scripts\tlc\run_batch_eval.ps1 `
  -ModelPath ".\checkpoints\llava-v1.5-7b" `
  -ImageFolder "D:\code\TLV-Attention\LLaVA_TLC\playground\data\my_eval\images" `
  -QuestionFile "D:\code\TLV-Attention\LLaVA_TLC\scripts\tlc\questions_template.jsonl" `
  -AnswersFile "D:\code\TLV-Attention\LLaVA_TLC\playground\data\my_eval\answers_smoke.jsonl" `
  -ConvMode "llava_v1" `
  -Temperature 0 `
  -NumBeams 1
```

- **大显存（如 ≥24 GB）想用 fp16、更快推理**：关闭 4bit  
  `-Load4bit:$false`，并可把 `-MaxNewTokens` 调到 `128`。
- **勿传空的** `-ModelBase ""`（整条删掉即可）；仅在加载 LoRA/合并权重等特殊路径时再填 `-ModelBase`。

等价手动调用：

```text
python -m llava.eval.model_vqa_loader ... --load-4bit
```

## 3) 输出位置

结果保存在你传入的 `-AnswersFile` 路径，每行包含：
- `question_id`
- `prompt`
- `text`（模型输出）

## 4) Ablation 建议

同一批图片 + 同一问题 + 同一解码参数下，分别跑不同超参组合，
把每次输出写到不同文件名（例如带上 a/b/g 三个参数），方便横向对比。

## 5) 一次跑完超参网格

脚本：`scripts/tlc/run_ablation_grid.ps1`（同样默认 **`Load4bit=$true`、`MaxNewTokens=64`**）

```powershell
.\scripts\tlc\run_ablation_grid.ps1 `
  -ModelPath ".\checkpoints\你的checkpoint目录名" `
  -ImageFolder "D:\code\TLV-Attention\LLaVA_TLC\playground\data\my_eval\images" `
  -QuestionFile "D:\code\TLV-Attention\LLaVA_TLC\scripts\tlc\questions_template.jsonl" `
  -OutputDir "D:\code\TLV-Attention\LLaVA_TLC\playground\data\my_eval\ablation_runs" `
  -AlphaList "0.8,1.5,2.5" `
  -BetaList "0.0,0.3,0.6" `
  -GammaList "0.0,0.2,0.4" `
  -Temperature 0 `
  -NumBeams 1 `
  -MaxNewTokens 64
```

脚本会自动：
- 输出每组的 `answers_*.jsonl`
- 生成一个汇总文件：`ablation_summary_时间戳.csv`

### 重要说明

当前仓库的推理入口不会在命令行直接接收 `alpha/beta/gamma` 并动态改模型内部参数；
因此该脚本主要用于**系统化命名和记录**，以及对不同 checkpoint 的一致化评测。

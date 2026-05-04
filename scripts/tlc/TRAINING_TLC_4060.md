# TLC 训练落地文档（RTX 4060 8G / Windows）

本文档汇总当前仓库内，使用 `TLC` 虚拟环境进行训练所需的文件、路径与命令。

## 1. 你当前已准备好的数据文件

> 若本仓库中无 `POPE-main/output/...`，请从 [POPE 官方仓库](https://github.com/AoiDragon/POPE) 或你本地切分流程生成问题与标签文件，并将下文路径改为你实际存放的目录（只要与 `--data_path` / 评测脚本一致即可）。

### 1.1 POPE 切分产物（已生成）

- 目录示例：`POPE-main/output/custom_split_20260426`（可替换为任意本地路径）
- 切分文件：
  - `POPE-main/output/custom_split_20260426/coco_train_seg.jsonl`
  - `POPE-main/output/custom_split_20260426/coco_test_seg.jsonl`
- 训练/测试 POPE 问题文件（示例）：
  - `POPE-main/output/custom_split_20260426/coco_train/coco_train_pope_random.json`
  - `POPE-main/output/custom_split_20260426/coco_test/coco_test_pope_random.json`

### 1.2 LLaVA 训练格式文件（已生成）

- 文件：`playground/data/pope_train_llava.json`
- 说明：该文件已转换为 LLaVA 训练所需格式（`image + conversations`），可直接用于 `train.py / train_tlc.py`。

## 2. 训练必备路径说明

训练时至少需要以下三个核心路径：

1. `--data_path`  
   使用：`.\playground\data\pope_train_llava.json`

2. `--image_folder`  
   必须是 COCO 图片实际目录（例如包含 `COCO_val2014_*.jpg` 的文件夹）。  
   当前已确认可用：`D:\datasets\val2014`

3. `--output_dir`  
   建议放 D 盘（完全可行）。  
   例：`D:\code\TLV-Attention\LLaVA_TLC\checkpoints\llava-v1.5-7b-tlc-pope`

## 3. 虚拟环境与前置检查

在 PowerShell 中执行：

```powershell
conda activate TLC
python -V
```

建议先检查图片路径是否可用（把路径改成你的真实目录）：

```powershell
Test-Path "D:\datasets\val2014\COCO_val2014_000000264110.jpg"
```

返回 `True` 再开始训练。

## 4. 4060 8G 推荐训练命令（TLC）

> 说明：以下配置针对 8G 显存稳定性优先（4bit + batch=1 + grad checkpoint）。

```powershell
deepspeed .\llava\train\train_tlc.py `
  --deepspeed .\scripts\zero2.json `
  --model_name_or_path .\checkpoints\llava-v1.5-7b `
  --version v1 `
  --data_path .\playground\data\pope_train_llava.json `
  --image_folder "D:\datasets\val2014" `
  --vision_tower openai/clip-vit-large-patch14-336 `
  --mm_projector_type mlp2x_gelu `
  --mm_vision_select_layer -2 `
  --mm_use_im_start_end False `
  --mm_use_im_patch_token False `
  --image_aspect_ratio pad `
  --group_by_modality_length True `
  --lora_enable True --lora_r 64 --lora_alpha 16 --lora_dropout 0.05 `
  --bits 4 --fp16 True `
  --tlc_alpha 2.0 --tlc_comp_beta 0.6 --tlc_res_gamma 0.4 `
  --output_dir "D:\code\TLV-Attention\LLaVA_TLC\checkpoints\llava-v1.5-7b-tlc-pope" `
  --num_train_epochs 1 `
  --per_device_train_batch_size 1 `
  --gradient_accumulation_steps 16 `
  --learning_rate 2e-4 `
  --weight_decay 0. `
  --warmup_ratio 0.03 `
  --lr_scheduler_type cosine `
  --logging_steps 10 `
  --save_strategy steps --save_steps 200 --save_total_limit 2 `
  --model_max_length 1024 `
  --gradient_checkpointing True `
  --dataloader_num_workers 0 `
  --lazy_preprocess True
```

## 5. 训练输出会生成什么

在 `--output_dir` 下通常会看到：

- LoRA 相关权重文件
- `non_lora_trainables.bin`
- `tlc_trainables.bin`（TLC 可训练参数）
- `checkpoint-*` 中间保存点
- config/tokenizer 等训练产物

## 6. 常见报错与处理

1. `FileNotFoundError`（找不到图片）
   - 原因：`--image_folder` 不正确或图片未下载。
   - 处理：确认该目录下存在 `COCO_val2014_*.jpg`。

2. CUDA OOM（显存不足）
   - 保持 `--bits 4`、`--per_device_train_batch_size 1`、`--model_max_length 1024`。
   - 仍 OOM 可降低 `--model_max_length` 到 `768`。

3. Deepspeed/依赖问题
   - 确认命令在 `TLC` 环境中执行。
   - 优先使用当前仓库内已验证过的参数组合，不要一次性改太多项。

## 7. 数据转换复用命令（可选）

如需把其他 POPE 文件再转为 LLaVA 训练格式，可复用：

```powershell
python .\scripts\tlc\convert_pope_to_llava.py `
  --input ".\POPE-main\output\custom_split_20260426\coco_train\coco_train_pope_popular.json" `
  --output ".\playground\data\pope_train_llava_popular.json"
```


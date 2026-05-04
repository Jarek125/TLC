param(
    [string]$ImageFolder = "D:\datasets\val2014",
    [string]$OutputDir = "D:\code\TLV-Attention\LLaVA_TLC\playground\data\my_eval\pope_test_compare_20260427",
    [int]$MaxNewTokens = 16
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

$repoRoot = "D:\code\TLV-Attention\LLaVA_TLC"
$questionRoot = Join-Path $repoRoot "POPE-main\output\custom_split_20260426\coco_test"
$baseModel = Join-Path $repoRoot "checkpoints\llava-v1.5-7b"
$tlcModel = Join-Path $repoRoot "checkpoints\llava-v1.5-7b-tlc-pope-lora"
$tlcTarget = Join-Path $repoRoot "checkpoints\llava-v1.5-7b-tlc-pope"

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

if (-not (Test-Path $tlcModel)) {
    cmd /c mklink /J "$tlcModel" "$tlcTarget" | Out-Null
}

$sets = @("random", "popular", "adversarial")
$runs = @(
    @{ Name = "baseline"; ModelPath = $baseModel; ModelBase = "" },
    @{ Name = "tlc"; ModelPath = $tlcModel; ModelBase = $baseModel }
)

foreach ($run in $runs) {
    foreach ($set in $sets) {
        $questionFile = Join-Path $questionRoot "coco_test_pope_$set.json"
        $answersFile = Join-Path $OutputDir "$($run.Name)_$set.jsonl"
        $metricsFile = Join-Path $OutputDir "$($run.Name)_$set.metrics.txt"

        Write-Host "=== Running $($run.Name) / $set ==="

        $args = @(
            "-m", "llava.eval.model_vqa_loader",
            "--model-path", $run.ModelPath,
            "--image-folder", $ImageFolder,
            "--question-file", $questionFile,
            "--answers-file", $answersFile,
            "--conv-mode", "llava_v1",
            "--temperature", "0",
            "--num_beams", "1",
            "--max_new_tokens", "$MaxNewTokens",
            "--load-4bit"
        )

        if ($run.ModelBase -ne "") {
            $args += @("--model-base", $run.ModelBase)
        }

        conda run -n TLC python @args
        if ($LASTEXITCODE -ne 0) {
            throw "Generation failed for $($run.Name) / $set"
        }

        $evalCode = "import json; from llava.eval.eval_pope import eval_pope; answers=[json.loads(x) for x in open(r'$answersFile', encoding='utf-8')]; eval_pope(answers, r'$questionFile')"
        conda run -n TLC python -c $evalCode | Tee-Object -FilePath $metricsFile
        if ($LASTEXITCODE -ne 0) {
            throw "Metric evaluation failed for $($run.Name) / $set"
        }
    }
}

Write-Host "All POPE test comparisons completed."
Write-Host "OutputDir: $OutputDir"

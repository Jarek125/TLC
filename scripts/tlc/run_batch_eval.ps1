param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,

    [Parameter(Mandatory = $false)]
    [string]$ModelBase = "",

    [Parameter(Mandatory = $true)]
    [string]$ImageFolder,

    [Parameter(Mandatory = $true)]
    [string]$QuestionFile,

    [Parameter(Mandatory = $true)]
    [string]$AnswersFile,

    [Parameter(Mandatory = $false)]
    [string]$ConvMode = "llava_v1",

    [Parameter(Mandatory = $false)]
    [double]$Temperature = 0,

    [Parameter(Mandatory = $false)]
    [int]$NumBeams = 1,

    # Shorter default helps 8 GB VRAM (e.g. RTX 4060); raise if you have headroom.
    [Parameter(Mandatory = $false)]
    [int]$MaxNewTokens = 64,

    # Default on for ~8 GB GPUs; use -Load4bit:$false for fp16 on large VRAM cards.
    [Parameter(Mandatory = $false)]
    [bool]$Load4bit = $true
)

# Batch evaluation entry for ablation experiments.
# This wraps `llava.eval.model_vqa_loader` so each run writes one jsonl
# that is easy to compare across different hyper-parameter settings.

$args = @(
    "-m", "llava.eval.model_vqa_loader",
    "--model-path", $ModelPath,
    "--image-folder", $ImageFolder,
    "--question-file", $QuestionFile,
    "--answers-file", $AnswersFile,
    "--conv-mode", $ConvMode,
    "--temperature", "$Temperature",
    "--num_beams", "$NumBeams",
    "--max_new_tokens", "$MaxNewTokens"
)

if ($ModelBase -ne "") {
    $args += @("--model-base", $ModelBase)
}
if ($Load4bit) {
    $args += @("--load-4bit")
}

Write-Host "Running batch eval..."
Write-Host "model-path   : $ModelPath"
Write-Host "image-folder : $ImageFolder"
Write-Host "question-file: $QuestionFile"
Write-Host "answers-file : $AnswersFile"
Write-Host "load-4bit    : $Load4bit"

python @args

if ($LASTEXITCODE -ne 0) {
    Write-Error "Batch eval failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Host "Batch eval done. Output:"
Write-Host $AnswersFile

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
    [string]$OutputDir,

    [Parameter(Mandatory = $false)]
    [string]$ConvMode = "llava_v1",

    [Parameter(Mandatory = $false)]
    [double]$Temperature = 0,

    [Parameter(Mandatory = $false)]
    [int]$NumBeams = 1,

    [Parameter(Mandatory = $false)]
    [int]$MaxNewTokens = 64,

    [Parameter(Mandatory = $false)]
    [bool]$Load4bit = $true,

    # Comma-separated values, e.g. "0.8,1.5,2.5"
    [Parameter(Mandatory = $false)]
    [string]$AlphaList = "0.8,1.5,2.5",

    [Parameter(Mandatory = $false)]
    [string]$BetaList = "0.0,0.3,0.6",

    [Parameter(Mandatory = $false)]
    [string]$GammaList = "0.0,0.2,0.4"
)

# Grid ablation runner for TLC hyper-parameters:
# tlc_alpha / tlc_comp_beta / tlc_res_gamma
#
# This script assumes your model checkpoints are already trained.
# It runs batch inference repeatedly and stores one jsonl per config.

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Parse-NumberList {
    param([string]$Text)
    return ($Text.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
}

function To-Tag {
    param([string]$Value)
    # 1.5 -> 1p5, 0.0 -> 0p0 (safe for filenames)
    return $Value.Replace(".", "p")
}

$alphas = Parse-NumberList -Text $AlphaList
$betas = Parse-NumberList -Text $BetaList
$gammas = Parse-NumberList -Text $GammaList

if (-not (Test-Path $OutputDir)) {
    New-Item -ItemType Directory -Path $OutputDir | Out-Null
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$summaryFile = Join-Path $OutputDir "ablation_summary_$timestamp.csv"
"run_id,alpha,beta,gamma,status,answers_file" | Out-File -FilePath $summaryFile -Encoding utf8

$runId = 0
$total = $alphas.Count * $betas.Count * $gammas.Count

Write-Host "Starting TLC grid ablation..."
Write-Host "Total runs: $total"
Write-Host "Summary CSV: $summaryFile"

foreach ($a in $alphas) {
    foreach ($b in $betas) {
        foreach ($g in $gammas) {
            $runId += 1
            $tag = "a$(To-Tag $a)_b$(To-Tag $b)_g$(To-Tag $g)"
            $answersFile = Join-Path $OutputDir "answers_$tag.jsonl"

            Write-Host ""
            Write-Host "[$runId/$total] Running $tag"

            try {
                # NOTE:
                # The current repository batch eval loader (`llava.eval.model_vqa_loader`)
                # does not accept alpha/beta/gamma as runtime CLI args; those are set
                # when you train/save each checkpoint. This grid script is therefore for:
                # 1) evaluating multiple checkpoints, OR
                # 2) re-running a fixed checkpoint on a fixed eval set with systematic naming.
                #
                # If you plan to evaluate different trained checkpoints, call this script
                # separately per checkpoint (or adapt it to map tag -> model path).
                $args = @(
                    "-m", "llava.eval.model_vqa_loader",
                    "--model-path", $ModelPath,
                    "--image-folder", $ImageFolder,
                    "--question-file", $QuestionFile,
                    "--answers-file", $answersFile,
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

                python @args

                if ($LASTEXITCODE -ne 0) {
                    throw "python exited with code $LASTEXITCODE"
                }

                "$runId,$a,$b,$g,ok,$answersFile" | Out-File -FilePath $summaryFile -Append -Encoding utf8
            }
            catch {
                Write-Warning "Run failed: $tag"
                "$runId,$a,$b,$g,failed,$answersFile" | Out-File -FilePath $summaryFile -Append -Encoding utf8
            }
        }
    }
}

Write-Host ""
Write-Host "All runs finished."
Write-Host "See summary: $summaryFile"

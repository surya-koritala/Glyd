# The model from Hugging Face (no account needed), glyd/Qwen3.8-Flash-Next-hummingbird: glyd pull qwen3.8-flash-next:MODE. It fetches model\ (Qwen's
# tokenizer and configs, and the weights outside the experts, 37 GB) and the experts for one mode: precise-v2\ (45 GB, the default), with -Fast fast\
# (31 GB), with -Best best-v2\ (53 GB). The files go to the Hugging Face cache (~\.cache\huggingface, or $env:HF_HUB_CACHE), which other tools share, and
# glyd finds them there by the model's name. It resumes if it stops; what is there already is not downloaded again.
#   powershell -ExecutionPolicy Bypass -File tools\download.ps1 [-Fast | -Best]
param([switch]$Fast, [switch]$Best, [string]$Dir = '')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1'); Need-Modes
$mode = if ($Fast) { 'fast' } elseif ($Best) { 'best' } else { 'precise' }
if ($Dir) { Alias-Note "the folder $Dir is not used: the model is kept in the Hugging Face cache, where glyd finds it by its name" }
& $Glyd pull "${Model}:$mode"
exit $LASTEXITCODE

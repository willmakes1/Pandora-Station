param([string]$AppRoot = (Split-Path -Parent $PSScriptRoot), [switch]$ApproveDownload)
$ErrorActionPreference = 'Stop'
$AppRoot = [IO.Path]::GetFullPath($AppRoot)
$basePython = Join-Path $AppRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $basePython)) { throw 'Install Pandora first.' }
Write-Host 'Optional stock English voice software. No custom voices, recordings, cloning or training data.'
Write-Host 'This installs an isolated CPU Torch/Kokoro environment (several hundred MB of software).'
Write-Host 'The English NLP package en_core_web_sm 3.8.0 is 12,806,118 downloaded bytes.'
Write-Host 'Kokoro model/stock voice files are separately approved in Models: 341,870,408 bytes.'
if (-not $ApproveDownload) {
    $answer = Read-Host 'Approve the CPU software and the 12,806,118-byte English NLP package? Type INSTALL STOCK VOICE'
    if ($answer -cne 'INSTALL STOCK VOICE') { throw 'No optional voice downloads approved.' }
}
Set-Location -LiteralPath $AppRoot
$environment = Join-Path $AppRoot '.venv-kokoro'
$python = Join-Path $environment 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & $basePython -m venv $environment
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the isolated stock-voice environment.' }
}
# Independent from all global/user Python packages; no --system-site-packages.
& $python -m pip install 'torch==2.7.1' --index-url 'https://download.pytorch.org/whl/cpu'
if ($LASTEXITCODE -ne 0) { throw 'CPU Torch installation failed.' }
& $python -m pip install 'transformers==4.57.3' 'scipy==1.16.3' 'huggingface-hub==0.36.0' `
    'loguru==0.7.3' 'addict==2.4.0' 'num2words==0.5.14' 'spacy==3.8.18' `
    'phonemizer-fork==3.3.2' 'espeakng-loader==0.2.4' 'soundfile==0.13.1' `
    --prefer-binary '--only-binary=spacy,thinc,blis,cymem,preshed,murmurhash,srsly'
if ($LASTEXITCODE -ne 0) { throw 'Stock English voice dependencies failed.' }
& $python -m pip install --no-deps `
    'kokoro @ https://github.com/hexgrad/kokoro/archive/dfb907a02bba8152ca444717ca5d78747ccb4bec.zip' `
    'misaki @ https://github.com/hexgrad/misaki/archive/fba1236595f2d2bf21d414ba6e57d25256afada3.zip' `
    'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
if ($LASTEXITCODE -ne 0) { throw 'Pinned stock voice/NLP package installation failed.' }
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $python -c 'import spacy; from misaki.espeak import EspeakFallback; assert spacy.util.is_package("en_core_web_sm"); EspeakFallback(british=False); from kokoro import KModel,KPipeline; print("Offline CPU stock voice software ready.")'
if ($LASTEXITCODE -ne 0) { throw 'Offline stock runtime check failed.' }
Write-Host 'Software ready. Reopen Pandora, enable speech, download Kokoro in Models, and choose stock voice af_heart.'
Write-Host 'Pandora discovers .venv-kokoro automatically. Speech stays disabled until you enable it.'

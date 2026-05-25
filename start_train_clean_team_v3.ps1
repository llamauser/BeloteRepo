$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"

New-Item -ItemType Directory -Force -Path "runs\training_logs" | Out-Null
New-Item -ItemType Directory -Force -Path "runs\belote_clean_team_v3" | Out-Null

$training = @"
Set-Location '$PSScriptRoot'
`$env:PYTHONUTF8 = '1'
python -u train_maskable_ppo.py --timesteps 10000000 --n-envs 16 --n-steps 2048 --device cuda --amp --team-env --controlled-team 0 --reward-profile conservative --eval-freq 200000 --eval-episodes 128 --checkpoint-freq 500000 --out-dir runs\belote_clean_team_v3 --tensorboard-log runs\tensorboard *> runs\training_logs\belote_clean_team_v3.combined.log
"@

$process = Start-Process `
    -FilePath powershell.exe `
    -ArgumentList @("-NoProfile", "-Command", $training) `
    -WorkingDirectory $PSScriptRoot `
    -WindowStyle Hidden `
    -PassThru

"PID=$($process.Id)"

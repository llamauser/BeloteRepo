@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

if not exist "runs\training_logs" mkdir "runs\training_logs"
if not exist "runs\belote_maskable_ppo_rules_v3" mkdir "runs\belote_maskable_ppo_rules_v3"

set RESUME_ARGS=
for /f "delims=" %%F in ('dir /b /a-d /o:-d "runs\belote_maskable_ppo_rules_v3\checkpoints\*.zip" 2^>nul') do (
  set RESUME_ARGS=--resume "runs\belote_maskable_ppo_rules_v3\checkpoints\%%F"
  goto :resume_found
)
:resume_found

python -u train_maskable_ppo.py ^
  --timesteps 10000000 ^
  --n-envs 16 ^
  --n-steps 2048 ^
  --device cuda ^
  --amp ^
  --eval-freq 200000 ^
  --eval-episodes 64 ^
  --checkpoint-freq 500000 ^
  --out-dir runs\belote_maskable_ppo_rules_v3 ^
  --tensorboard-log runs\tensorboard ^
  %RESUME_ARGS% ^
  > runs\training_logs\belote_rules_v3.out.log 2> runs\training_logs\belote_rules_v3.err.log

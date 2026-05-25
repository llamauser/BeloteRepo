@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

if not exist "runs\training_logs" mkdir "runs\training_logs"
if not exist "runs\belote_clean_team_v1" mkdir "runs\belote_clean_team_v1"

python -u train_maskable_ppo.py ^
  --timesteps 10000000 ^
  --n-envs 16 ^
  --n-steps 2048 ^
  --device cuda ^
  --amp ^
  --team-env ^
  --controlled-team 0 ^
  --reward-profile conservative ^
  --eval-freq 200000 ^
  --eval-episodes 128 ^
  --checkpoint-freq 500000 ^
  --out-dir runs\belote_clean_team_v1 ^
  --tensorboard-log runs\tensorboard ^
  > runs\training_logs\belote_clean_team_v1.out.log 2> runs\training_logs\belote_clean_team_v1.err.log

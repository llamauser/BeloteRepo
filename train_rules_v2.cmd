@echo off
setlocal
cd /d "%~dp0"

if not exist "runs\training_logs" mkdir "runs\training_logs"
if not exist "runs\belote_maskable_ppo_rules_v2" mkdir "runs\belote_maskable_ppo_rules_v2"

python -u train_maskable_ppo.py ^
  --timesteps 10000000 ^
  --n-envs 12 ^
  --device cuda ^
  --eval-freq 200000 ^
  --eval-episodes 64 ^
  --checkpoint-freq 500000 ^
  --out-dir runs\belote_maskable_ppo_rules_v2 ^
  --tensorboard-log runs\tensorboard ^
  > runs\training_logs\belote_rules_v2.out.log 2> runs\training_logs\belote_rules_v2.err.log

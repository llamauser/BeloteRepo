@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

if not exist "runs\training_logs" mkdir "runs\training_logs"
if not exist "runs\belote_maskable_ppo_rules_v4" mkdir "runs\belote_maskable_ppo_rules_v4"

:: ── v4 (fresh start) ────────────────────────────────────────────────────────
::  core.py : contre bug fixed (_start_surcontre_window after contre)
::  env.py  : trick_win_scale=0.1  (7 intermediate reward signals per ep)
::  train   : target_kl 0.02->0.03, vf_coef 0.8->0.5, clip_range end 0.05->0.1
::  eval    : eval-episodes 64->128
::  resume  : only resumes from v4 checkpoints (fresh start, no v3 fallback)
:: ──────────────────────────────────────────────────────────────────────────

set RESUME_ARGS=

:: Resume from the latest v4 checkpoint if one exists (future re-runs)
for /f "delims=" %%F in ('dir /b /a-d /o:-d "runs\belote_maskable_ppo_rules_v4\checkpoints\*.zip" 2^>nul') do (
  set RESUME_ARGS=--resume "runs\belote_maskable_ppo_rules_v4\checkpoints\%%F"
  goto :resume_found
)

:resume_found

python -u train_maskable_ppo.py ^
  --timesteps 20000000 ^
  --n-envs 16 ^
  --n-steps 2048 ^
  --device cuda ^
  --amp ^
  --eval-freq 200000 ^
  --eval-episodes 128 ^
  --checkpoint-freq 500000 ^
  --out-dir runs\belote_maskable_ppo_rules_v4 ^
  --tensorboard-log runs\tensorboard ^
  %RESUME_ARGS% ^
  > runs\training_logs\belote_rules_v4.out.log 2> runs\training_logs\belote_rules_v4.err.log

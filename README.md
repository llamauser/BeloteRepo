# BeloteRL

Headless reinforcement learning environment and MaskablePPO training pipeline
for a 4-player Tunisian Belote variant.

## Files

- `beloterl/core.py`: pure card-game state machine, trick evaluator, bidding rules, scoring.
- `beloterl/env.py`: Gymnasium `Env` with flat observations and `action_masks()`.
- `train_maskable_ppo.py`: CUDA-aware `sb3-contrib` MaskablePPO training script.
- `play_web.py`: local website for human-vs-model and model self-play.

There is no rendering, GUI, image, or graphics code.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Install the CUDA-enabled PyTorch wheel that matches your local CUDA setup if
the default `pip install torch` does not pick it automatically.

## Train

```powershell
python train_maskable_ppo.py --timesteps 2000000 --n-envs 12 --device cuda
```

For a quick smoke run:

```powershell
python train_maskable_ppo.py --timesteps 10000 --n-envs 1 --dummy-vec
```

For the current fixed-rule team-training generation run:

```powershell
.\train_clean_team_v3.cmd
```

This trains from scratch into `runs/belote_clean_team_v3` because older
checkpoints used previous auction behavior.

## Play In Browser

```powershell
python play_web.py
```

Then open `http://127.0.0.1:8765`.

Human mode lets you control North and South. East and West are controlled by
the trained policy. Self-play mode lets the policy control all four seats.

## Action Space

- `0..31`: play a specific card id.
- `32`: pass.
- `33`: contre.
- `34`: surcontre.
- `35`: surmanche.
- `36..71`: bid value and trump suit combinations for `90, 100, 110, 120, 130, 140, 150, 160, Capot`.
- `72`: announce Belote-Rebelote.

The environment exposes `action_masks()` as a boolean array of length `73`.

Opening bids follow the updated conventions in `beloterl/core.py`: `90` only
requires two aces, `100` is unrestricted, `110/120/130` require Tunisian signal
shape, and `140+` require the estimated ceiling. A Tunisian signal accepts the
top-four trump shape, `J-9-A` with at least five trumps, or `J-9` with at least
six trumps. After a first bid, auction bidding becomes a simple ladder: every
higher numeric bid in any trump is legal, and announced Capot is unrestricted.

After a numeric bid, normal clockwise bidding resumes with the next player.
Three consecutive normal passes after the current high bid close the auction and
start play. `Contre` opens a short `surcontre` response window for the bidding
team. `Surmanche` is only available to the defending team over a `160` contract.

## Observation

The flat observation contains the current player's hand, public played cards,
current trick, trump and contract state, dealer/opening/current/next order
features, points, legal action mask, exact bid/trump calls by player, exact
cards played by player, Belote declarations, full encoded auction history, and
full encoded play history. Hidden opponent hands are not leaked.

## Reward

Round rewards are terminal-only: the bidding team receives a positive reward on
contract success and a negative reward on failure, with the defending team
receiving the opposite sign. Reward magnitude scales with the contract value
and contre/surcontre multiplier, then is capped for stability. Surmanche uses
the fixed 1000-point settlement for scoring, while rewards still use the same
capped scaling.

Unannounced Capot is scored as `250`. Announced Capot is a `500` contract.
Belote-Rebelote only scores when the player explicitly announces it before
playing the trump king/queen pair.

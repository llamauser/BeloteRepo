"""Local web UI for playing or watching the trained Tunisian Belote model."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import os
import random
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import zipfile

import numpy as np

from beloterl.core import (
    ACTION_SPACE_SIZE,
    BELOTE_ACTION,
    BID_ACTION_OFFSET,
    BID_VALUES,
    CAPOT_VALUE,
    CONTRE_ACTION,
    NUM_CARDS,
    NUM_PLAYERS,
    PASS_ACTION,
    PLAYERS,
    Phase,
    SUITS,
    SURMANCHE_ACTION,
    SURCONTRE_ACTION,
    TEAM_OF_PLAYER,
    action_to_string,
    card_name,
    count_suit,
    decode_bid_action,
    rank_of,
    suit_of,
)
from beloterl.env import OBS_SIZE, TunisianBeloteEnv


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "web_static"
RUNS_ROOT = ROOT / "runs"
DEFAULT_RUNS_DIR = RUNS_ROOT / "belote_maskable_ppo"
HUMAN_PLAYERS = {0, 2}
MAX_AUTO_STEPS = 256
LEGACY_OBS_SIZE = 296
LEGACY_BID_VALUES = (90, 100, 110, 120, 130, 140, 150, 160, 250)
LEGACY_BID_ACTION_OFFSET = NUM_CARDS + 3
LEGACY_ACTION_SPACE_SIZE = LEGACY_BID_ACTION_OFFSET + len(LEGACY_BID_VALUES) * len(SUITS)


def json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


class BeloteSession:
    def __init__(self) -> None:
        self.env = TunisianBeloteEnv()
        self.mode = "human"
        self.seed: int | None = None
        self.rng = random.Random()
        self.model_status = "not loaded"
        self.model = None
        self.model_legacy = False
        self.current_model_path: Path | None = None
        self.last_actions: list[dict[str, Any]] = []
        startup = self._find_best_model()
        if startup:
            self.load_model(startup)
        else:
            self.model_status = "no model found"
        self.new_round("human")

    @staticmethod
    def _find_best_model() -> Path | None:
        for run_dir in run_dirs():
            for candidate in [
                run_dir / "final_model.zip",
                run_dir / "best_model" / "best_model.zip",
            ]:
                if candidate.exists() and model_is_compatible(candidate):
                    return candidate

            ckpt_dir = run_dir / "checkpoints"
            if ckpt_dir.exists():
                ckpts = sorted(ckpt_dir.glob("*.zip"), key=checkpoint_steps)
                for ckpt in reversed(ckpts):
                    if model_is_compatible(ckpt):
                        return ckpt
        return None

    def load_model(self, model_path: Path) -> None:
        if not model_path.exists():
            self.model = None
            self.model_status = f"not found: {model_path.name}"
            self.current_model_path = None
            return
        try:
            patch_sb3_zip_loader()
            from sb3_contrib import MaskablePPO

            candidate = MaskablePPO.load(str(model_path), device="auto")
            expected = getattr(getattr(candidate, "action_space", None), "n", None)
            obs_shape = getattr(getattr(candidate, "observation_space", None), "shape", None)
            if expected != ACTION_SPACE_SIZE:
                if expected == LEGACY_ACTION_SPACE_SIZE and obs_shape == (LEGACY_OBS_SIZE,):
                    self.model = candidate
                    self.model_legacy = True
                    self.model_status = f"loaded legacy {model_path.name}"
                    self.current_model_path = model_path
                    return
                self.model = None
                self.model_status = (
                    f"incompatible: action space {expected} ≠ {ACTION_SPACE_SIZE}"
                )
                self.current_model_path = None
                return
            self.model = candidate
            self.model_legacy = False
            self.model_status = f"loaded {model_path.name}"
            self.current_model_path = model_path
        except Exception as exc:
            self.model = None
            self.model_legacy = False
            self.model_status = f"load error: {exc}"
            self.current_model_path = None

    def new_round(self, mode: str = "human", seed: int | None = None) -> dict[str, Any]:
        if mode not in {"human", "self"}:
            mode = "human"
        self.mode = mode
        self.seed = seed
        self.last_actions = []
        self.env.reset(seed=seed)
        if self.mode == "human":
            self.advance_until_human_or_done()
        return self.snapshot()

    def human_players(self) -> set[int]:
        return HUMAN_PLAYERS if self.mode == "human" else set()

    def is_human_turn(self) -> bool:
        return self.env.state.phase != Phase.DONE and self.env.state.current_player in self.human_players()

    def legal_actions(self) -> list[int]:
        mask = self.env.action_masks()
        return [int(action) for action in np.flatnonzero(mask)]

    def apply_human_action(self, action: int) -> dict[str, Any]:
        if self.env.state.phase == Phase.DONE:
            return self.snapshot(error="Round is already finished.")
        if not self.is_human_turn():
            return self.snapshot(error="It is not a human-controlled turn.")
        if action not in self.legal_actions():
            return self.snapshot(error=f"Illegal action: {action_to_string(action)}")
        self._apply_action(action, actor_kind="human")
        self.advance_until_human_or_done()
        return self.snapshot()

    def auto_step(self, max_steps: int = MAX_AUTO_STEPS) -> dict[str, Any]:
        max_steps = max(1, min(int(max_steps), MAX_AUTO_STEPS))
        if self.mode == "human":
            self.advance_until_human_or_done(max_steps=max_steps)
        else:
            self.advance_models(max_steps=max_steps, stop_on_human=False)
        return self.snapshot()

    def advance_until_human_or_done(self, max_steps: int = MAX_AUTO_STEPS) -> None:
        self.advance_models(max_steps=max_steps, stop_on_human=True)

    def advance_models(self, max_steps: int = MAX_AUTO_STEPS, stop_on_human: bool = True) -> None:
        steps = 0
        while self.env.state.phase != Phase.DONE and steps < max_steps:
            if stop_on_human and self.is_human_turn():
                break
            if self.env.state.current_player in self.human_players():
                break
            action = self._model_action()
            self._apply_action(action, actor_kind="model")
            steps += 1

    def _model_action(self) -> int:
        legal = self.legal_actions()
        if not legal:
            return PASS_ACTION

        if self.model is None:
            return self.rng.choice(legal)

        try:
            expected_actions = getattr(getattr(self.model, "action_space", None), "n", None)
            if expected_actions == ACTION_SPACE_SIZE:
                obs = self.env._get_obs()
                mask = self.env.action_masks()
                action, _ = self.model.predict(obs, deterministic=True, action_masks=mask)
                action_int = int(action)
                if action_int in legal:
                    return action_int
                self.model_status = f"model picked illegal action {action_int}; using fallback"
            elif expected_actions == LEGACY_ACTION_SPACE_SIZE and self.model_legacy:
                obs = self._legacy_observation()
                mask = self._legacy_action_mask()
                legacy_action, _ = self.model.predict(obs, deterministic=True, action_masks=mask)
                legacy_action_int = int(legacy_action)
                action_int = self._legacy_to_current_action(legacy_action_int)
                if action_int is not None and action_int in legal:
                    return action_int
                self.model_status = f"legacy model picked invalid action {legacy_action_int}; using fallback"
            else:
                self.model_status = (
                    f"model action space {expected_actions} is incompatible with current rules "
                    f"({ACTION_SPACE_SIZE}); using fallback"
                )
        except Exception as exc:
            self.model_status = f"model predict failed; using fallback: {exc}"

        return self.rng.choice(legal)

    def _legacy_observation(self) -> np.ndarray:
        state = self.env.state
        player = state.current_player
        obs = np.zeros(LEGACY_OBS_SIZE, dtype=np.float32)
        idx = 0

        for card in state.hands[player]:
            obs[idx + card] = 1.0
        idx += NUM_CARDS

        for card in range(NUM_CARDS):
            if state.played_mask & (1 << card):
                obs[idx + card] = 1.0
        idx += NUM_CARDS

        for trick_player, card in state.current_trick:
            obs[idx + trick_player * NUM_CARDS + card] = 1.0
        idx += NUM_PLAYERS * NUM_CARDS

        if 0 <= state.trump < len(SUITS):
            obs[idx + state.trump] = 1.0
        idx += len(SUITS)

        obs[idx] = min(state.highest_bid_value / CAPOT_VALUE, 1.0)
        idx += 1

        bidder_slot = state.highest_bidder if state.highest_bidder >= 0 else NUM_PLAYERS
        obs[idx + bidder_slot] = 1.0
        idx += NUM_PLAYERS + 1

        obs[idx + state.double_state] = 1.0
        idx += 3

        obs[idx + int(state.phase)] = 1.0
        idx += 3

        obs[idx + player] = 1.0
        idx += NUM_PLAYERS

        if state.trick_leader >= 0:
            obs[idx + state.trick_leader] = 1.0
        idx += NUM_PLAYERS

        obs[idx] = min(state.team_points[0] / self.env.reward_scale, 1.0)
        obs[idx + 1] = min(state.team_points[1] / self.env.reward_scale, 1.0)
        idx += 2

        obs[idx] = state.team_trick_wins[0] / 8.0
        obs[idx + 1] = state.team_trick_wins[1] / 8.0
        idx += 2

        for suit in range(len(SUITS)):
            obs[idx + suit] = count_suit(state.hands[player], suit) / 8.0
        idx += len(SUITS)

        obs[idx] = min(state.passes_since_action / 4.0, 1.0)
        idx += 1

        obs[idx : idx + LEGACY_ACTION_SPACE_SIZE] = self._legacy_action_mask().astype(np.float32)
        idx += LEGACY_ACTION_SPACE_SIZE

        if idx != LEGACY_OBS_SIZE:
            raise RuntimeError(f"Legacy observation wrote {idx}, expected {LEGACY_OBS_SIZE}.")
        return obs

    def _legacy_action_mask(self) -> np.ndarray:
        mask = np.zeros(LEGACY_ACTION_SPACE_SIZE, dtype=np.bool_)
        for action in self.legal_actions():
            legacy_action = self._current_to_legacy_action(action)
            if legacy_action is not None:
                mask[legacy_action] = True
        if not mask.any():
            mask[PASS_ACTION] = True
        return mask

    def _current_to_legacy_action(self, action: int) -> int | None:
        if action < BID_ACTION_OFFSET:
            if action == SURMANCHE_ACTION:
                return None
            return action
        if action == BELOTE_ACTION:
            return None
        value, trump = decode_bid_action(action)
        legacy_value = 250 if value == CAPOT_VALUE else value
        if legacy_value not in LEGACY_BID_VALUES:
            return None
        return LEGACY_BID_ACTION_OFFSET + LEGACY_BID_VALUES.index(legacy_value) * len(SUITS) + trump

    def _legacy_to_current_action(self, action: int) -> int | None:
        if action < LEGACY_BID_ACTION_OFFSET:
            return action
        offset = action - LEGACY_BID_ACTION_OFFSET
        if offset < 0 or offset >= len(LEGACY_BID_VALUES) * len(SUITS):
            return None
        value = LEGACY_BID_VALUES[offset // len(SUITS)]
        trump = offset % len(SUITS)
        current_value = CAPOT_VALUE if value == 250 else value
        if current_value not in BID_VALUES:
            return None
        return BID_ACTION_OFFSET + BID_VALUES.index(current_value) * len(SUITS) + trump

    def _apply_action(self, action: int, actor_kind: str) -> None:
        state = self.env.state
        actor = state.current_player
        phase = state.phase.name
        self.env.step(action)
        self.last_actions.append(
            {
                "player": actor,
                "player_name": PLAYERS[actor],
                "team": TEAM_OF_PLAYER[actor],
                "kind": actor_kind,
                "phase": phase,
                "action": action,
                "label": action_to_string(action),
            }
        )
        self.last_actions = self.last_actions[-20:]

    def snapshot(self, error: str | None = None) -> dict[str, Any]:
        state = self.env.state
        legal = self.legal_actions() if state.phase != Phase.DONE else []
        visible_hands = {
            str(player): self._hand_payload(player)
            for player in range(NUM_PLAYERS)
            if self.mode == "self" or player in self.human_players() or player == state.current_player
        }

        data: dict[str, Any] = {
            "mode": self.mode,
            "model_status": self.model_status,
            "phase": state.phase.name,
            "auction_mode": state.auction_mode.name,
            "current_player": state.current_player,
            "current_player_name": PLAYERS[state.current_player],
            "current_team": TEAM_OF_PLAYER[state.current_player],
            "dealer": state.dealer,
            "dealer_name": PLAYERS[state.dealer],
            "human_players": sorted(self.human_players()),
            "is_human_turn": self.is_human_turn(),
            "highest_bid": {
                "value": state.highest_bid_value,
                "bidder": state.highest_bidder,
                "bidder_name": PLAYERS[state.highest_bidder] if state.highest_bidder >= 0 else None,
                "trump": state.trump,
                "trump_name": SUITS[state.trump] if state.trump >= 0 else None,
                "double_state": state.double_state,
                "surmanche": state.surmanche_active,
            },
            "team_points": state.team_points,
            "team_trick_wins": state.team_trick_wins,
            "completed_tricks": state.completed_tricks,
            "current_trick": [
                {
                    "player": player,
                    "player_name": PLAYERS[player],
                    "team": TEAM_OF_PLAYER[player],
                    "card": self._card_payload(card),
                }
                for player, card in state.current_trick
            ],
            "hands": visible_hands,
            "hand_counts": [len(state.hands[player]) for player in range(NUM_PLAYERS)],
            "legal_actions": [self._action_payload(action) for action in legal],
            "auction_history": [self._auction_payload(event) for event in state.auction_history[-24:]],
            "play_history": [self._play_payload(event) for event in state.play_history[-32:]],
            "declaration_history": [self._declaration_payload(event) for event in state.declaration_history[-4:]],
            "belote_announced": state.belote_announced,
            "belote_scored": state.belote_scored,
            "last_actions": self.last_actions,
            "summary": asdict(state.summary) if state.summary is not None else None,
        }
        if error:
            data["error"] = error
        return data

    def _hand_payload(self, player: int) -> list[dict[str, Any]]:
        return [self._card_payload(card) for card in sorted(self.env.state.hands[player], key=self._card_sort_key)]

    def _card_payload(self, card: int) -> dict[str, Any]:
        return {
            "id": card,
            "label": card_name(card),
            "rank": rank_of(card),
            "suit": suit_of(card),
            "suit_name": SUITS[suit_of(card)],
        }

    def _action_payload(self, action: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": action,
            "label": action_to_string(action),
            "kind": "play" if action < NUM_CARDS else "call",
        }
        if action < NUM_CARDS:
            payload["card"] = self._card_payload(action)
        elif action == BELOTE_ACTION:
            payload["kind"] = "belote"
        elif action >= BID_ACTION_OFFSET:
            value, trump = decode_bid_action(action)
            payload["bid_value"] = value
            payload["trump"] = trump
            payload["trump_name"] = SUITS[trump]
            payload["kind"] = "bid"
        elif action == PASS_ACTION:
            payload["kind"] = "pass"
        elif action == CONTRE_ACTION:
            payload["kind"] = "contre"
        elif action == SURCONTRE_ACTION:
            payload["kind"] = "surcontre"
        elif action == SURMANCHE_ACTION:
            payload["kind"] = "surmanche"
        return payload

    def _auction_payload(self, event) -> dict[str, Any]:
        return {
            "player": event.player,
            "player_name": PLAYERS[event.player],
            "team": TEAM_OF_PLAYER[event.player],
            "action": self._action_payload(event.action),
            "mode": event.mode,
            "scheduled_player": event.scheduled_player,
            "scheduled_player_name": PLAYERS[event.scheduled_player],
        }

    def _play_payload(self, event) -> dict[str, Any]:
        return {
            "player": event.player,
            "player_name": PLAYERS[event.player],
            "team": TEAM_OF_PLAYER[event.player],
            "card": self._card_payload(event.card),
            "trick_index": event.trick_index,
            "trick_position": event.trick_position,
        }

    def _declaration_payload(self, event) -> dict[str, Any]:
        return {
            "player": event.player,
            "player_name": PLAYERS[event.player],
            "team": TEAM_OF_PLAYER[event.player],
            "action": self._action_payload(event.action),
            "trick_index": event.trick_index,
        }

    def _card_sort_key(self, card: int) -> tuple[int, int]:
        return suit_of(card), rank_of(card)


def patch_sb3_zip_loader() -> None:
    """Work around PyTorch nested-zip loading issues on some Windows builds."""

    try:
        import torch as th
        import stable_baselines3.common.base_class as base_class
        import stable_baselines3.common.save_util as save_util
        from stable_baselines3.common.save_util import json_to_data, open_path
        from stable_baselines3.common.utils import get_device
    except Exception:
        return

    if getattr(base_class.load_from_zip_file, "_beloterl_buffered", False):
        return

    def load_from_zip_file_buffered(
        load_path,
        load_data: bool = True,
        custom_objects: dict[str, Any] | None = None,
        device: th.device | str = "auto",
        verbose: int = 0,
        print_system_info: bool = False,
    ):
        file = open_path(load_path, "r", verbose=verbose, suffix="zip")
        device_resolved = get_device(device=device)

        try:
            with zipfile.ZipFile(file) as archive:
                namelist = archive.namelist()
                data = None
                pytorch_variables = None
                params = {}

                if print_system_info and "system_info.txt" in namelist:
                    print("== SAVED MODEL SYSTEM INFO ==")
                    print(archive.read("system_info.txt").decode())

                if "data" in namelist and load_data:
                    data = json_to_data(archive.read("data").decode(), custom_objects=custom_objects)

                pth_files = [file_name for file_name in namelist if os.path.splitext(file_name)[1] == ".pth"]
                for file_path in pth_files:
                    raw = archive.read(file_path)
                    th_object = th.load(io.BytesIO(raw), map_location=device_resolved, weights_only=True)
                    if file_path in {"pytorch_variables.pth", "tensors.pth"}:
                        pytorch_variables = th_object
                    else:
                        params[os.path.splitext(file_path)[0]] = th_object
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Error: the file {load_path} wasn't a zip-file") from exc
        finally:
            if isinstance(load_path, (str, Path)):
                file.close()

        return data, params, pytorch_variables

    load_from_zip_file_buffered._beloterl_buffered = True
    save_util.load_from_zip_file = load_from_zip_file_buffered
    base_class.load_from_zip_file = load_from_zip_file_buffered


def list_models() -> list[dict[str, Any]]:
    """Return all available model files under known run dirs, newest first."""
    models: list[dict[str, Any]] = []

    def entry(path: Path, label: str, run_dir: Path) -> dict[str, Any]:
        return {
            "path": str(path),
            "label": f"{run_dir.name} / {label}",
            "size_mb": round(path.stat().st_size / 1_048_576, 1),
            "modified": path.stat().st_mtime,
        }

    for run_dir in run_dirs():
        final = run_dir / "final_model.zip"
        if final.exists() and model_is_compatible(final):
            models.append(entry(final, "Final Model", run_dir))

        best = run_dir / "best_model" / "best_model.zip"
        if best.exists() and model_is_compatible(best):
            models.append(entry(best, "Best Model", run_dir))

        ckpt_dir = run_dir / "checkpoints"
        if not ckpt_dir.exists():
            continue
        for ckpt in sorted(ckpt_dir.glob("*.zip"), key=_ckpt_steps):
            if not model_is_compatible(ckpt):
                continue
            steps = _ckpt_steps(ckpt)
            if steps == 0:
                label = ckpt.stem
            elif steps >= 1_000_000:
                n = steps / 1_000_000
                label = f"Checkpoint {n:.0f}M" if n == int(n) else f"Checkpoint {n:.1f}M"
            else:
                label = f"Checkpoint {steps // 1_000}k"
            models.append(entry(ckpt, label, run_dir))

    models.sort(key=lambda model: model["modified"], reverse=True)
    for model in models:
        del model["modified"]
    return models


def run_dirs() -> list[Path]:
    """Return all belote run dirs newest-first.

    v4 dirs appear first once they have models (mtime advances with each
    checkpoint). Until then, v3 and earlier are available as fallback.
    model_is_compatible() skips any zip that doesn't match the current
    action/obs shape, so old incompatible checkpoints are silently ignored.
    """
    dirs: list[Path] = []
    if RUNS_ROOT.exists():
        dirs = [
            path
            for path in RUNS_ROOT.iterdir()
            if path.is_dir() and (
                path.name.startswith("belote_maskable_ppo")
                or path.name.startswith("belote_clean")
            )
        ]
    if DEFAULT_RUNS_DIR not in dirs:
        dirs.append(DEFAULT_RUNS_DIR)
    return sorted(dirs, key=lambda path: path.stat().st_mtime if path.exists() else 0.0, reverse=True)


def checkpoint_steps(path: Path) -> int:
    try:
        return int(path.stem.split("_")[-2])
    except (ValueError, IndexError):
        return 0


_ckpt_steps = checkpoint_steps


def model_is_compatible(path: Path) -> bool:
    try:
        from stable_baselines3.common.save_util import json_to_data

        with zipfile.ZipFile(path) as archive:
            data = json_to_data(archive.read("data").decode())
        action_space = data.get("action_space")
        observation_space = data.get("observation_space")
        action_n = getattr(action_space, "n", None)
        obs_shape = getattr(observation_space, "shape", None)
        if action_n == ACTION_SPACE_SIZE and obs_shape == (OBS_SIZE,):
            return True
        return action_n == LEGACY_ACTION_SPACE_SIZE and obs_shape == (LEGACY_OBS_SIZE,)
    except Exception:
        return False


SESSION = BeloteSession()


class PlayHandler(BaseHTTPRequestHandler):
    server_version = "BeloteRLWeb/0.1"

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return
        if path == "/app.js":
            self._send_file(STATIC_DIR / "app.js", "text/javascript; charset=utf-8")
            return
        if path == "/styles.css":
            self._send_file(STATIC_DIR / "styles.css", "text/css; charset=utf-8")
            return
        if path == "/api/state":
            self._send_json(SESSION.snapshot())
            return
        if path == "/api/models":
            models = list_models()
            self._send_json({
                "models": models,
                "current": str(SESSION.current_model_path) if SESSION.current_model_path else None,
            })
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        body = self._read_json()
        if path == "/api/new":
            self._send_json(SESSION.new_round(mode=body.get("mode", "human"), seed=body.get("seed")))
            return
        if path == "/api/action":
            self._send_json(SESSION.apply_human_action(int(body.get("action", -1))))
            return
        if path == "/api/auto":
            self._send_json(SESSION.auto_step(max_steps=int(body.get("max_steps", MAX_AUTO_STEPS))))
            return
        if path == "/api/load_model":
            requested = body.get("path", "")
            known_paths = {m["path"] for m in list_models()}
            if requested not in known_paths:
                self.send_error(HTTPStatus.BAD_REQUEST, "Unknown model path")
                return
            SESSION.load_model(Path(requested))
            self._send_json({
                "model_status": SESSION.model_status,
                "current": str(SESSION.current_model_path) if SESSION.current_model_path else None,
            })
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format % args}")

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("content-length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw else {}

    def _send_json(self, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, default=json_default).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    host = "127.0.0.1"
    port = 8765
    httpd = ThreadingHTTPServer((host, port), PlayHandler)
    print(f"BeloteRL web UI: http://{host}:{port}")
    print(f"Model status: {SESSION.model_status}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()

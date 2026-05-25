"""Gymnasium wrapper for the headless Tunisian Belote state machine."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from beloterl.core import (
    ACTION_SPACE_SIZE,
    BELOTE_ACTION,
    BID_ACTION_OFFSET,
    BID_VALUES,
    CAPOT_VALUE,
    CONTRE_ACTION,
    MAX_AUCTION_HISTORY,
    MAX_PLAY_HISTORY,
    NUM_CARDS,
    NUM_PLAYERS,
    NUM_SUITS,
    PASS_ACTION,
    Phase,
    SURMANCHE_ACTION,
    SURMANCHE_POINTS,
    SURCONTRE_ACTION,
    TEAM_OF_PLAYER,
    TEAMMATE_OF_PLAYER,
    TunisianBeloteState,
    AuctionMode,
    action_to_string,
    beats_card,
    bid_action_id,
    card_points,
    card_strength,
    decode_bid_action,
    count_suit,
    estimated_contract_ceiling,
    rank_of,
    partner_raise_support_points,
    suit_of,
    trick_winner,
)


PHASE_COUNT = 3
DOUBLE_STATE_COUNT = 3
BIDDER_SLOTS = NUM_PLAYERS + 1
BIDDER_RELATION_SLOTS = 4  # no bid, self, teammate, opponents
BID_OWNER_BUCKETS = 3  # self, teammate, opponents
AUCTION_MODE_COUNT = len(AuctionMode)
AUCTION_ACTION_KIND_COUNT = 5
CURRENT_BELOTE_FEATURES = 2  # has trump Q/K, can score/announce it now
DECLARATION_EVENT_OBS_SIZE = NUM_PLAYERS + 1
AUCTION_EVENT_OBS_SIZE = (
    NUM_PLAYERS  # speaker
    + AUCTION_ACTION_KIND_COUNT  # pass, contre, surcontre, surmanche, bid
    + 1  # bid value normalized
    + NUM_SUITS  # bid trump
    + AUCTION_MODE_COUNT
    + NUM_PLAYERS  # scheduled normal bidder at the time
)
PLAY_EVENT_OBS_SIZE = (
    NUM_PLAYERS  # player
    + NUM_CARDS  # card
    + 1  # trick index normalized
    + NUM_PLAYERS  # position inside trick
)

OBS_SIZE = (
    NUM_CARDS  # current player's hand
    + NUM_CARDS  # played cards
    + NUM_PLAYERS * NUM_CARDS  # current trick card by absolute player
    + NUM_SUITS  # trump one-hot
    + 1  # current bid value, normalized
    + BIDDER_SLOTS  # bidder one-hot plus no-bid slot
    + BIDDER_RELATION_SLOTS  # current contract owner from current player's perspective
    + DOUBLE_STATE_COUNT
    + PHASE_COUNT
    + NUM_PLAYERS  # current player
    + NUM_PLAYERS  # dealer
    + NUM_PLAYERS  # opening player
    + NUM_PLAYERS  # scheduled normal bid turn
    + NUM_PLAYERS  # trick leader
    + AUCTION_MODE_COUNT
    + NUM_PLAYERS * NUM_PLAYERS  # clockwise order starting from current player
    + NUM_PLAYERS * len(BID_VALUES) * NUM_SUITS  # exact bid/trump calls by player
    + BID_OWNER_BUCKETS * len(BID_VALUES) * NUM_SUITS  # bid/trump calls by owner relation
    + NUM_PLAYERS * NUM_CARDS  # exact cards played by player
    + NUM_PLAYERS  # hand counts
    + NUM_PLAYERS  # belote announced
    + NUM_PLAYERS  # belote pending declaration
    + NUM_PLAYERS  # belote scored
    + CURRENT_BELOTE_FEATURES
    + 2  # team points
    + 2  # team trick wins
    + NUM_SUITS  # current player's suit counts
    + 1  # passes since last bid/contre/surcontre
    + 1  # current trick length
    + MAX_AUCTION_HISTORY * AUCTION_EVENT_OBS_SIZE
    + MAX_PLAY_HISTORY * PLAY_EVENT_OBS_SIZE
    + NUM_PLAYERS * DECLARATION_EVENT_OBS_SIZE
    + ACTION_SPACE_SIZE  # legal action mask
)


class TunisianBeloteEnv(gym.Env):
    """Single-policy, rotating-seat Gymnasium environment.

    Rewards are terminal-only and zero-sum, based on contract success and scaled
    by bid size and contre/surcontre multiplier, then capped. No intermediate
    shaping rewards are applied.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        reward_scale: float = 500.0,
        contract_reward_cap: float = 2.0,
        strict_action_validation: bool = True,
        bid_penalty_scale: float = 0.0,
        failed_bid_penalty_scale: float = 0.0,
        bid_novelty_bonus: float = 0.0,
        bid_action_bonus: float = 0.0,
        pass_before_bid_penalty: float = 0.0,
        pass_out_penalty: float = 0.0,
        play_novelty_bonus: float = 0.0,
        capot_failed_penalty: float = 0.0,
        contre_failed_penalty: float = 0.0,
        opening_90_bonus: float = 0.0,
        missed_opening_90_penalty: float = 0.0,
        partner_raise_good_bonus: float = 0.0,
        partner_raise_bad_penalty: float = 0.0,
        optimal_bid_bonus: float = 0.0,
        underbid_penalty_scale: float = 0.0,
        overbid_penalty_scale: float = 0.0,
        high_bid_failed_penalty_scale: float = 0.0,
        trick_win_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.reward_scale = reward_scale
        self.contract_reward_cap = contract_reward_cap
        self.strict_action_validation = strict_action_validation
        self.bid_penalty_scale = bid_penalty_scale
        self.failed_bid_penalty_scale = failed_bid_penalty_scale
        self.bid_novelty_bonus = bid_novelty_bonus
        self.bid_action_bonus = bid_action_bonus
        self.pass_before_bid_penalty = pass_before_bid_penalty
        self.pass_out_penalty = pass_out_penalty
        self.play_novelty_bonus = play_novelty_bonus
        self.capot_failed_penalty = capot_failed_penalty
        self.contre_failed_penalty = contre_failed_penalty
        self.opening_90_bonus = opening_90_bonus
        self.missed_opening_90_penalty = missed_opening_90_penalty
        self.partner_raise_good_bonus = partner_raise_good_bonus
        self.partner_raise_bad_penalty = partner_raise_bad_penalty
        self.optimal_bid_bonus = optimal_bid_bonus
        self.underbid_penalty_scale = underbid_penalty_scale
        self.overbid_penalty_scale = overbid_penalty_scale
        self.high_bid_failed_penalty_scale = high_bid_failed_penalty_scale
        self.trick_win_scale = trick_win_scale
        self.state = TunisianBeloteState()
        self._seen_bid_actions: set[int] = set()
        self._seen_play_actions: set[int] = set()

        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(OBS_SIZE,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        dealer = options.get("dealer")
        round_seed = int(self.np_random.integers(0, np.iinfo(np.uint32).max))
        self.state.reset(seed=round_seed, dealer=dealer)
        self._seen_bid_actions = set()
        self._seen_play_actions = set()
        return self._get_obs(), self._get_info()

    def step(self, action: int):
        action = int(action)
        acting_player = self.state.current_player
        pre_phase = self.state.phase
        pre_auction_mode = self.state.auction_mode
        pre_highest_bidder = self.state.highest_bidder
        pre_highest_bid_value = self.state.highest_bid_value
        pre_trump = self.state.trump
        pre_completed_tricks = self.state.completed_tricks
        pre_team_trick_wins = tuple(self.state.team_trick_wins)
        pre_legal_actions = self.state.legal_action_ids() if self.state.phase != Phase.DONE else []

        try:
            self.state.apply_action(action)
            invalid_action = False
        except Exception:
            if self.strict_action_validation:
                raise
            invalid_action = True

        terminated = self.state.phase == Phase.DONE
        truncated = False
        reward = 0.0

        if invalid_action:
            reward = -1.0
        else:
            reward += self._auction_shape_reward(
                action=action,
                acting_player=acting_player,
                pre_phase=pre_phase,
                pre_auction_mode=pre_auction_mode,
                pre_highest_bidder=pre_highest_bidder,
                pre_highest_bid_value=pre_highest_bid_value,
                pre_trump=pre_trump,
            )

            if pre_phase == Phase.BIDDING and pre_auction_mode == AuctionMode.NORMAL:
                if action >= BID_ACTION_OFFSET and action != BELOTE_ACTION:
                    reward += self.bid_action_bonus
                    if action not in self._seen_bid_actions:
                        reward += self.bid_novelty_bonus
                        self._seen_bid_actions.add(action)
                elif action == PASS_ACTION and pre_highest_bidder == -1:
                    had_bid_available = any(candidate >= BID_ACTION_OFFSET for candidate in pre_legal_actions)
                    if had_bid_available:
                        reward -= self.pass_before_bid_penalty

            if pre_phase == Phase.PLAYING and action < NUM_CARDS:
                if action not in self._seen_play_actions:
                    reward += self.play_novelty_bonus
                    self._seen_play_actions.add(action)
                if self.state.completed_tricks > pre_completed_tricks:
                    acting_team = TEAM_OF_PLAYER[acting_player]
                    won_trick = self.state.team_trick_wins[acting_team] > pre_team_trick_wins[acting_team]
                    reward += self.trick_win_scale if won_trick else -self.trick_win_scale

            if terminated:
                reward += self._contract_reward_for_player(acting_player)
                reward += self._bid_penalty_for_player(acting_player)
                if self.state.summary is not None and self.state.summary.pass_out:
                    reward -= self.pass_out_penalty

        return self._get_obs(), float(reward), terminated, truncated, self._get_info(terminated=terminated)

    def _contract_reward_for_player(self, player: int) -> float:
        return self._contract_reward_for_team(TEAM_OF_PLAYER[player])

    def _contract_reward_for_team(self, team: int) -> float:
        summary = self.state.summary
        if summary is None or summary.pass_out or summary.bid_team < 0:
            return 0.0
        base_value = SURMANCHE_POINTS if summary.surmanche else summary.bid_value
        scaled_bid = min(base_value / self.reward_scale, 1.0) * summary.multiplier
        scaled_bid = min(scaled_bid, self.contract_reward_cap)
        if team == summary.bid_team:
            return scaled_bid if summary.contract_success else -scaled_bid
        return -scaled_bid if summary.contract_success else scaled_bid

    def _auction_shape_reward(
        self,
        *,
        action: int,
        acting_player: int,
        pre_phase: Phase,
        pre_auction_mode: AuctionMode,
        pre_highest_bidder: int,
        pre_highest_bid_value: int,
        pre_trump: int,
    ) -> float:
        if pre_phase != Phase.BIDDING or pre_auction_mode != AuctionMode.NORMAL:
            return 0.0
        if action < BID_ACTION_OFFSET or action == BELOTE_ACTION:
            return 0.0

        value, trump = decode_bid_action(action)
        reward = 0.0
        ceiling = estimated_contract_ceiling(self.state.hands[acting_player], trump)
        partner_support = 0
        is_partner_raise = pre_highest_bidder == TEAMMATE_OF_PLAYER[acting_player] and trump == pre_trump
        if is_partner_raise:
            partner_support = partner_raise_support_points(self.state.hands[acting_player], trump)
            ceiling = max(ceiling, pre_highest_bid_value + partner_support)

        if pre_highest_bidder == -1 and value == 90:
            reward += self.opening_90_bonus

        if ceiling <= 0:
            reward -= self.overbid_penalty_scale * min(value / 90.0, 2.0)
        elif ceiling == CAPOT_VALUE:
            reward += self.optimal_bid_bonus * (1.0 if value == CAPOT_VALUE else min(value / 160.0, 1.0))
        elif value == CAPOT_VALUE:
            reward -= self.overbid_penalty_scale * 2.5
        elif value > ceiling:
            excess = value - ceiling
            reward -= self.overbid_penalty_scale * (excess / 30.0) * min(value / 120.0, 1.5)
        else:
            closeness = value / ceiling
            reward += self.optimal_bid_bonus * closeness
            if value < ceiling:
                reward -= self.underbid_penalty_scale * ((ceiling - value) / 30.0)

        if is_partner_raise:
            raise_amount = value - pre_highest_bid_value
            if partner_support >= raise_amount:
                reward += self.partner_raise_good_bonus * min(raise_amount / 40.0, 1.0)
            else:
                shortfall = raise_amount - partner_support
                reward -= self.partner_raise_bad_penalty * min(shortfall / 40.0, 1.0)

        return reward

    def _bid_penalty_for_player(self, player: int) -> float:
        return self._bid_penalty_for_team(TEAM_OF_PLAYER[player])

    def _bid_penalty_for_team(self, team: int) -> float:
        summary = self.state.summary
        if summary is None or summary.pass_out or summary.bid_team < 0:
            return 0.0
        scaled_bid = min(summary.bid_value / self.reward_scale, 1.0)
        penalty = 0.0
        if team == summary.bid_team:
            penalty += self.bid_penalty_scale * scaled_bid
            if not summary.contract_success:
                penalty += self.failed_bid_penalty_scale * scaled_bid
                penalty += self.high_bid_failed_penalty_scale * (scaled_bid**2)
        # Capot failure penalty applies to whoever plays last — since the same
        # policy plays all seats, this consistently marks capot failure as bad.
        if team == summary.bid_team and not summary.contract_success and summary.bid_value == CAPOT_VALUE:
            penalty += self.capot_failed_penalty
        # Contre failure: fired whenever bid team made their contract against a contre/surcontre.
        # Applied regardless of terminal actor's team so the shared policy always
        # associates reckless contres with a bad outcome.
        if team != summary.bid_team and summary.multiplier >= 2 and summary.contract_success:
            penalty += self.contre_failed_penalty
        return -penalty

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.bool_)
        if self.state.phase == Phase.DONE:
            mask[PASS_ACTION] = True
            return mask
        for action in self.state.legal_action_ids():
            mask[action] = True
        return mask

    def _get_obs(self) -> np.ndarray:
        state = self.state
        player = state.current_player
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
        idx = 0

        for card in state.hands[player]:
            obs[idx + card] = 1.0
        idx += NUM_CARDS

        played_mask = state.played_mask
        for card in range(NUM_CARDS):
            if played_mask & (1 << card):
                obs[idx + card] = 1.0
        idx += NUM_CARDS

        for trick_player, card in state.current_trick:
            obs[idx + trick_player * NUM_CARDS + card] = 1.0
        idx += NUM_PLAYERS * NUM_CARDS

        if 0 <= state.trump < NUM_SUITS:
            obs[idx + state.trump] = 1.0
        idx += NUM_SUITS

        obs[idx] = min(state.highest_bid_value / CAPOT_VALUE, 1.0)
        idx += 1

        bidder_slot = state.highest_bidder if state.highest_bidder >= 0 else NUM_PLAYERS
        obs[idx + bidder_slot] = 1.0
        idx += BIDDER_SLOTS

        if state.highest_bidder < 0:
            obs[idx] = 1.0
        elif state.highest_bidder == player:
            obs[idx + 1] = 1.0
        elif state.highest_bidder == TEAMMATE_OF_PLAYER[player]:
            obs[idx + 2] = 1.0
        else:
            obs[idx + 3] = 1.0
        idx += BIDDER_RELATION_SLOTS

        obs[idx + state.double_state] = 1.0
        idx += DOUBLE_STATE_COUNT

        obs[idx + int(state.phase)] = 1.0
        idx += PHASE_COUNT

        obs[idx + player] = 1.0
        idx += NUM_PLAYERS

        obs[idx + state.dealer] = 1.0
        idx += NUM_PLAYERS

        opening_player = (state.dealer + 1) % NUM_PLAYERS
        obs[idx + opening_player] = 1.0
        idx += NUM_PLAYERS

        if state.phase == Phase.BIDDING:
            obs[idx + state.normal_bid_turn] = 1.0
        idx += NUM_PLAYERS

        if state.trick_leader >= 0:
            obs[idx + state.trick_leader] = 1.0
        idx += NUM_PLAYERS

        obs[idx + int(state.auction_mode)] = 1.0
        idx += AUCTION_MODE_COUNT

        for offset in range(NUM_PLAYERS):
            ordered_player = (player + offset) % NUM_PLAYERS
            obs[idx + offset * NUM_PLAYERS + ordered_player] = 1.0
        idx += NUM_PLAYERS * NUM_PLAYERS

        bid_slot_count = len(BID_VALUES) * NUM_SUITS
        for event in state.auction_history:
            if event.action >= BID_ACTION_OFFSET:
                value, trump = decode_bid_action(event.action)
                bid_idx = BID_VALUES.index(value) * NUM_SUITS + trump
                obs[idx + event.player * bid_slot_count + bid_idx] = 1.0
        idx += NUM_PLAYERS * bid_slot_count

        for event in state.auction_history:
            if event.action >= BID_ACTION_OFFSET:
                value, trump = decode_bid_action(event.action)
                bid_idx = BID_VALUES.index(value) * NUM_SUITS + trump
                if event.player == player:
                    owner_bucket = 0
                elif event.player == TEAMMATE_OF_PLAYER[player]:
                    owner_bucket = 1
                else:
                    owner_bucket = 2
                obs[idx + owner_bucket * bid_slot_count + bid_idx] = 1.0
        idx += BID_OWNER_BUCKETS * bid_slot_count

        for event in state.play_history:
            obs[idx + event.player * NUM_CARDS + event.card] = 1.0
        idx += NUM_PLAYERS * NUM_CARDS

        for hand_player in range(NUM_PLAYERS):
            obs[idx + hand_player] = len(state.hands[hand_player]) / 8.0
        idx += NUM_PLAYERS

        for announced_player, announced in enumerate(state.belote_announced):
            if announced:
                obs[idx + announced_player] = 1.0
        idx += NUM_PLAYERS

        for pending_player, pending in enumerate(state.belote_pending):
            if pending:
                obs[idx + pending_player] = 1.0
        idx += NUM_PLAYERS

        for scored_player, scored in enumerate(state.belote_scored):
            if scored:
                obs[idx + scored_player] = 1.0
        idx += NUM_PLAYERS

        obs[idx] = 1.0 if state.has_trump_belote_pair(player) else 0.0
        obs[idx + 1] = 1.0 if state.can_announce_belote(player) else 0.0
        idx += CURRENT_BELOTE_FEATURES

        obs[idx] = min(state.team_points[0] / self.reward_scale, 1.0)
        obs[idx + 1] = min(state.team_points[1] / self.reward_scale, 1.0)
        idx += 2

        obs[idx] = state.team_trick_wins[0] / 8.0
        obs[idx + 1] = state.team_trick_wins[1] / 8.0
        idx += 2

        current_hand = state.hands[player] if state.phase != Phase.DONE else set()
        for suit in range(NUM_SUITS):
            obs[idx + suit] = count_suit(current_hand, suit) / 8.0
        idx += NUM_SUITS

        obs[idx] = min(state.passes_since_action / 4.0, 1.0)
        idx += 1

        obs[idx] = len(state.current_trick) / NUM_PLAYERS
        idx += 1

        auction_events = state.auction_history[-MAX_AUCTION_HISTORY:]
        for slot, event in enumerate(auction_events):
            base = idx + slot * AUCTION_EVENT_OBS_SIZE
            obs[base + event.player] = 1.0
            base += NUM_PLAYERS

            action = event.action
            if action == PASS_ACTION:
                obs[base] = 1.0
            elif action == CONTRE_ACTION:
                obs[base + 1] = 1.0
            elif action == SURCONTRE_ACTION:
                obs[base + 2] = 1.0
            elif action == SURMANCHE_ACTION:
                obs[base + 3] = 1.0
            elif action >= BID_ACTION_OFFSET:
                value, trump = decode_bid_action(action)
                obs[base + 4] = 1.0
                obs[base + AUCTION_ACTION_KIND_COUNT] = min(value / CAPOT_VALUE, 1.0)
                obs[base + AUCTION_ACTION_KIND_COUNT + 1 + trump] = 1.0
            base += AUCTION_ACTION_KIND_COUNT + 1 + NUM_SUITS

            obs[base + event.mode] = 1.0
            base += AUCTION_MODE_COUNT

            obs[base + event.scheduled_player] = 1.0
        idx += MAX_AUCTION_HISTORY * AUCTION_EVENT_OBS_SIZE

        play_events = state.play_history[-MAX_PLAY_HISTORY:]
        for slot, event in enumerate(play_events):
            base = idx + slot * PLAY_EVENT_OBS_SIZE
            obs[base + event.player] = 1.0
            base += NUM_PLAYERS

            obs[base + event.card] = 1.0
            base += NUM_CARDS

            obs[base] = event.trick_index / 7.0 if event.trick_index > 0 else 0.0
            base += 1

            obs[base + event.trick_position] = 1.0
        idx += MAX_PLAY_HISTORY * PLAY_EVENT_OBS_SIZE

        declaration_events = state.declaration_history[-NUM_PLAYERS:]
        for slot, event in enumerate(declaration_events):
            base = idx + slot * DECLARATION_EVENT_OBS_SIZE
            obs[base + event.player] = 1.0
            base += NUM_PLAYERS
            obs[base] = event.trick_index / 7.0 if event.trick_index > 0 else 0.0
        idx += NUM_PLAYERS * DECLARATION_EVENT_OBS_SIZE

        obs[idx : idx + ACTION_SPACE_SIZE] = self.action_masks().astype(np.float32)
        idx += ACTION_SPACE_SIZE

        if idx != OBS_SIZE:
            raise RuntimeError(f"Observation builder wrote {idx} values, expected {OBS_SIZE}.")
        return obs

    def _get_info(self, terminated: bool = False) -> dict[str, Any]:
        info: dict[str, Any] = {
            "phase": self.state.phase.name,
            "auction_mode": self.state.auction_mode.name,
            "current_player": self.state.current_player,
            "current_team": TEAM_OF_PLAYER[self.state.current_player],
            "normal_bid_turn": self.state.normal_bid_turn,
            "auction_history_len": len(self.state.auction_history),
            "play_history_len": len(self.state.play_history),
            "declaration_history_len": len(self.state.declaration_history),
            "bid_values": BID_VALUES,
        }
        if terminated and self.state.summary is not None:
            info["round_summary"] = asdict(self.state.summary)
        return info


class TunisianBeloteTeamEnv(TunisianBeloteEnv):
    """Train one partnership while a simple heuristic controls the opponents."""

    def __init__(
        self,
        controlled_team: int = 0,
        auto_max_actions: int = 256,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.controlled_team = controlled_team % 2
        self.auto_max_actions = auto_max_actions

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = super().reset(seed=seed, options=options)
        self._auto_advance_to_controlled()
        return self._get_obs(), self._get_info()

    def step(self, action: int):
        if self.state.phase != Phase.DONE and TEAM_OF_PLAYER[self.state.current_player] != self.controlled_team:
            self._auto_advance_to_controlled()

        if self.state.phase == Phase.DONE:
            return self._get_obs(), 0.0, True, False, self._get_info(terminated=True)

        obs, reward, terminated, truncated, info = super().step(action)
        if not terminated:
            self._auto_advance_to_controlled()
            terminated = self.state.phase == Phase.DONE
            if terminated:
                reward += self._contract_reward_for_team(self.controlled_team)
                reward += self._bid_penalty_for_team(self.controlled_team)
                if self.state.summary is not None and self.state.summary.pass_out:
                    reward -= self.pass_out_penalty

        return self._get_obs(), float(reward), terminated, truncated, self._get_info(terminated=terminated)

    def action_masks(self) -> np.ndarray:
        if self.state.phase != Phase.DONE and TEAM_OF_PLAYER[self.state.current_player] != self.controlled_team:
            self._auto_advance_to_controlled()
        return super().action_masks()

    def _auto_advance_to_controlled(self) -> None:
        steps = 0
        while self.state.phase != Phase.DONE and TEAM_OF_PLAYER[self.state.current_player] != self.controlled_team:
            action = self._heuristic_action()
            self.state.apply_action(action)
            steps += 1
            if steps > self.auto_max_actions:
                raise RuntimeError("Auto-play exceeded the safety limit before returning to the controlled team.")

    def _heuristic_action(self) -> int:
        legal = list(dict.fromkeys(self.state.legal_action_ids()))
        if not legal:
            return PASS_ACTION

        if self.state.phase == Phase.BIDDING:
            return self._heuristic_bidding_action(legal)

        if BELOTE_ACTION in legal and self.state.can_announce_belote(self.state.current_player):
            return BELOTE_ACTION

        card_actions = [action for action in legal if 0 <= action < NUM_CARDS]
        if card_actions:
            return self._heuristic_play_card(card_actions)
        return legal[0]

    def _heuristic_bidding_action(self, legal: list[int]) -> int:
        player = self.state.current_player

        if SURCONTRE_ACTION in legal and self.np_random.random() < 0.35:
            return SURCONTRE_ACTION
        if CONTRE_ACTION in legal and self.np_random.random() < 0.08:
            return CONTRE_ACTION

        bid_candidates: list[tuple[int, int]] = []
        capot_candidates: list[int] = []
        for action in legal:
            if action < BID_ACTION_OFFSET:
                continue
            value, trump = decode_bid_action(action)
            ceiling = estimated_contract_ceiling(self.state.hands[player], trump)
            if value == CAPOT_VALUE:
                if ceiling == CAPOT_VALUE:
                    capot_candidates.append(action)
                continue
            if ceiling >= value:
                bid_candidates.append((value, action))

        if capot_candidates and self.np_random.random() < 0.65:
            return capot_candidates[0]
        if bid_candidates and self.np_random.random() < 0.75:
            bid_candidates.sort(reverse=True)
            return bid_candidates[0][1]

        if SURMANCHE_ACTION in legal and self.np_random.random() < 0.03:
            return SURMANCHE_ACTION
        return PASS_ACTION if PASS_ACTION in legal else legal[0]

    def _heuristic_play_card(self, legal_cards: list[int]) -> int:
        if not self.state.current_trick:
            return min(legal_cards, key=lambda card: (card_points(card, self.state.trump), card_strength(card, self.state.trump)))

        led_suit = suit_of(self.state.current_trick[0][1])
        _, winning_card = trick_winner(self.state.current_trick, self.state.trump)
        winners = [
            card
            for card in legal_cards
            if beats_card(card, winning_card, led_suit, self.state.trump)
        ]
        if winners:
            return min(winners, key=lambda card: (card_points(card, self.state.trump), card_strength(card, self.state.trump)))
        return min(legal_cards, key=lambda card: (card_points(card, self.state.trump), card_strength(card, self.state.trump)))

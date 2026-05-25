"""Pure Python state machine for Tunisian Belote.

The core module intentionally has no Gymnasium, PyTorch, rendering, or IO
dependencies. Cards are represented as compact integer ids:

    card_id = suit * 8 + rank

Players are indexed clockwise as:

    0 North, 1 East, 2 South, 3 West

Teams are North/South vs East/West, so players 0 and 2 are team 0 and players
1 and 3 are team 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import random
from typing import Iterable


NUM_PLAYERS = 4
NUM_TEAMS = 2
NUM_SUITS = 4
NUM_RANKS = 8
NUM_CARDS = NUM_SUITS * NUM_RANKS

PLAYERS = ("North", "East", "South", "West")
TEAM_OF_PLAYER = (0, 1, 0, 1)
TEAMMATE_OF_PLAYER = (2, 3, 0, 1)

SUITS = ("clubs", "diamonds", "hearts", "spades")
RANKS = ("7", "8", "Q", "K", "10", "A", "9", "J")

RANK_7 = 0
RANK_8 = 1
RANK_Q = 2
RANK_K = 3
RANK_10 = 4
RANK_A = 5
RANK_9 = 6
RANK_J = 7

# Strength tables are low to high. Belote trump ranking differs from non-trump.
NON_TRUMP_STRENGTH = (0, 1, 4, 5, 6, 7, 2, 3)
TRUMP_STRENGTH = (0, 1, 2, 3, 4, 5, 6, 7)

NON_TRUMP_POINTS = (0, 0, 3, 4, 10, 11, 0, 2)
TRUMP_POINTS = (0, 0, 3, 4, 10, 11, 14, 20)
LAST_TRICK_BONUS = 10
BELOTE_REBELOTE_POINTS = 20

UNANNOUNCED_CAPOT_VALUE = 250
CAPOT_VALUE = 500
SURMANCHE_POINTS = 1000
MAX_NUMERIC_BID = 160
BID_VALUES = (90, 100, 110, 120, 130, 140, 150, 160, CAPOT_VALUE)
OPENING_BID_VALUES = (90, 100)
TUNISIAN_SIGNAL_BIDS = (110, 120, 130)

# Actions 0..31 are card plays. Bidding actions start after these sentinels.
PASS_ACTION = NUM_CARDS
CONTRE_ACTION = NUM_CARDS + 1
SURCONTRE_ACTION = NUM_CARDS + 2
SURMANCHE_ACTION = NUM_CARDS + 3
BID_ACTION_OFFSET = NUM_CARDS + 4
BELOTE_ACTION = BID_ACTION_OFFSET + len(BID_VALUES) * NUM_SUITS
ACTION_SPACE_SIZE = BELOTE_ACTION + 1
MAX_AUCTION_HISTORY = 96
MAX_PLAY_HISTORY = NUM_CARDS


class Phase(IntEnum):
    BIDDING = 0
    PLAYING = 1
    DONE = 2


class AuctionMode(IntEnum):
    NORMAL = 0
    REACTION = 1
    SURCONTRE = 2


class InvalidAction(ValueError):
    """Raised when a caller attempts an action outside the legal mask."""


@dataclass(frozen=True)
class AuctionEvent:
    player: int
    action: int
    mode: int
    scheduled_player: int


@dataclass(frozen=True)
class PlayEvent:
    player: int
    card: int
    trick_index: int
    trick_position: int


@dataclass(frozen=True)
class DeclarationEvent:
    player: int
    action: int
    trick_index: int


@dataclass(frozen=True)
class RoundSummary:
    raw_points: tuple[int, int]
    settled_points: tuple[int, int]
    bidder: int
    bid_team: int
    bid_value: int
    trump: int
    multiplier: int
    contract_success: bool
    winner_team: int
    point_diff: int
    unannounced_capot_team: int = -1
    surmanche: bool = False
    pass_out: bool = False


def make_card(suit: int, rank: int) -> int:
    return suit * NUM_RANKS + rank


def suit_of(card: int) -> int:
    return card // NUM_RANKS


def rank_of(card: int) -> int:
    return card % NUM_RANKS


def card_name(card: int) -> str:
    return f"{RANKS[rank_of(card)]}-{SUITS[suit_of(card)]}"


def count_suit(cards: Iterable[int], suit: int) -> int:
    return sum(1 for card in cards if suit_of(card) == suit)


def count_rank(cards: Iterable[int], rank: int) -> int:
    return sum(1 for card in cards if rank_of(card) == rank)


def distinct_suit_count(cards: Iterable[int]) -> int:
    seen = {suit_of(card) for card in cards}
    return len(seen)


def has_full_trump(cards: Iterable[int], trump: int) -> bool:
    card_set = set(cards)
    required = {
        make_card(trump, RANK_J),
        make_card(trump, RANK_9),
        make_card(trump, RANK_A),
        make_card(trump, RANK_10),
    }
    return required.issubset(card_set)


def has_complete_trump_signal(cards: Iterable[int], trump: int) -> bool:
    card_set = set(cards)
    trump_count = count_suit(card_set, trump)
    has_jack = make_card(trump, RANK_J) in card_set
    has_nine = make_card(trump, RANK_9) in card_set
    has_ace = make_card(trump, RANK_A) in card_set
    has_ten = make_card(trump, RANK_10) in card_set

    return (
        (has_jack and has_nine and has_ace and has_ten)
        or (has_jack and has_nine and has_ace and trump_count >= 5)
        or (has_jack and has_nine and trump_count >= 6)
    )


def has_tunisian_signal_shape(cards: Iterable[int], value: int, trump: int) -> bool:
    if value not in TUNISIAN_SIGNAL_BIDS:
        return False
    required_suits = {110: 4, 120: 3, 130: 2}[value]
    return has_complete_trump_signal(cards, trump) and distinct_suit_count(cards) == required_suits


def has_opening_90_shape(cards: Iterable[int], trump: int) -> bool:
    return count_rank(cards, RANK_A) >= 2


def has_opening_100_shape(cards: Iterable[int], trump: int) -> bool:
    return count_suit(cards, trump) >= 4


def has_opening_shape_for_bid(cards: Iterable[int], value: int, trump: int) -> bool:
    if value == 90:
        return has_opening_90_shape(cards, trump)
    if value == 100:
        return True
    if value in TUNISIAN_SIGNAL_BIDS:
        return has_tunisian_signal_shape(cards, value, trump)
    if value < CAPOT_VALUE:
        return estimated_contract_ceiling(cards, trump) >= value
    return False


def partner_raise_support_points(cards: Iterable[int], trump: int) -> int:
    card_set = set(cards)
    support = 0

    for suit in range(NUM_SUITS):
        if suit == trump:
            continue
        has_ace = make_card(suit, RANK_A) in card_set
        has_ten = make_card(suit, RANK_10) in card_set
        if has_ace and has_ten:
            support += 20
        elif has_ace:
            support += 10

    if make_card(trump, RANK_J) in card_set:
        support += 10
    if make_card(trump, RANK_9) in card_set:
        support += 10
    if make_card(trump, RANK_Q) in card_set and make_card(trump, RANK_K) in card_set:
        support += 10

    return support


def estimated_contract_ceiling(cards: Iterable[int], trump: int) -> int:
    card_set = set(cards)
    trump_count = count_suit(card_set, trump)
    estimate = 50

    for card in card_set:
        if suit_of(card) == trump:
            estimate += card_points(card, trump)
        elif rank_of(card) == RANK_A:
            estimate += 12
        elif rank_of(card) == RANK_10:
            suit = suit_of(card)
            estimate += 8 if make_card(suit, RANK_A) in card_set else 3
        elif rank_of(card) in (RANK_K, RANK_Q):
            estimate += 2

    if trump_count >= 4:
        estimate += (trump_count - 3) * 8
    if make_card(trump, RANK_J) in card_set:
        estimate += 8
    if make_card(trump, RANK_9) in card_set:
        estimate += 6
    if make_card(trump, RANK_Q) in card_set and make_card(trump, RANK_K) in card_set:
        estimate += 10

    if has_full_trump(card_set, trump) and trump_count >= 6 and count_rank(card_set, RANK_A) >= 2:
        return CAPOT_VALUE

    estimate = min(MAX_NUMERIC_BID, max(0, (estimate // 10) * 10))
    if estimate < 90:
        return 0
    return estimate


def card_points(card: int, trump: int) -> int:
    rank = rank_of(card)
    if suit_of(card) == trump:
        return TRUMP_POINTS[rank]
    return NON_TRUMP_POINTS[rank]


def card_strength(card: int, trump: int) -> int:
    rank = rank_of(card)
    if suit_of(card) == trump:
        return TRUMP_STRENGTH[rank]
    return NON_TRUMP_STRENGTH[rank]


def beats_card(challenger: int, incumbent: int, led_suit: int, trump: int) -> bool:
    challenger_suit = suit_of(challenger)
    incumbent_suit = suit_of(incumbent)

    if challenger_suit == trump and incumbent_suit != trump:
        return True
    if incumbent_suit == trump:
        return challenger_suit == trump and card_strength(challenger, trump) > card_strength(incumbent, trump)
    if challenger_suit != led_suit:
        return False
    if incumbent_suit != led_suit:
        return True
    return card_strength(challenger, trump) > card_strength(incumbent, trump)


def trick_winner(trick: list[tuple[int, int]], trump: int) -> tuple[int, int]:
    if not trick:
        raise ValueError("Cannot evaluate an empty trick.")

    led_suit = suit_of(trick[0][1])
    best_player, best_card = trick[0]
    for player, card in trick[1:]:
        if beats_card(card, best_card, led_suit, trump):
            best_player, best_card = player, card
    return best_player, best_card


def bid_action_id(value: int, trump: int) -> int:
    if value not in BID_VALUES:
        raise ValueError(f"Unsupported bid value: {value}")
    if trump < 0 or trump >= NUM_SUITS:
        raise ValueError(f"Unsupported trump suit: {trump}")
    return BID_ACTION_OFFSET + BID_VALUES.index(value) * NUM_SUITS + trump


def decode_bid_action(action: int) -> tuple[int, int]:
    offset = action - BID_ACTION_OFFSET
    if offset < 0 or offset >= len(BID_VALUES) * NUM_SUITS:
        raise ValueError(f"Not a bid action: {action}")
    value = BID_VALUES[offset // NUM_SUITS]
    trump = offset % NUM_SUITS
    return value, trump


def action_to_string(action: int) -> str:
    if 0 <= action < NUM_CARDS:
        return f"play {card_name(action)}"
    if action == PASS_ACTION:
        return "pass"
    if action == CONTRE_ACTION:
        return "contre"
    if action == SURCONTRE_ACTION:
        return "surcontre"
    if action == SURMANCHE_ACTION:
        return "surmanche"
    if action == BELOTE_ACTION:
        return "announce belote"
    value, trump = decode_bid_action(action)
    label = "Capot" if value == CAPOT_VALUE else str(value)
    return f"bid {label} {SUITS[trump]}"


class TunisianBeloteState:
    """Complete headless round state for Tunisian Belote."""

    def __init__(self) -> None:
        self.rng = random.Random()
        self.hands: list[set[int]] = [set() for _ in range(NUM_PLAYERS)]
        self.phase = Phase.BIDDING
        self.current_player = 0
        self.normal_bid_turn = 0
        self.dealer = 3
        self.highest_bid_value = 0
        self.highest_bidder = -1
        self.trump = -1
        self.double_state = 0
        self.auction_mode = AuctionMode.NORMAL
        self.interrupt_queue: list[int] = []
        self.passes_since_action = 0
        self.total_passes_without_bid = 0
        self.current_trick: list[tuple[int, int]] = []
        self.trick_leader = -1
        self.completed_tricks = 0
        self.team_points = [0, 0]
        self.team_trick_wins = [0, 0]
        self.played_mask = 0
        self.belote_progress = [0, 0, 0, 0]
        self.belote_announced = [False, False, False, False]
        self.belote_pending = [False, False, False, False]
        self.belote_scored = [False, False, False, False]
        self.auction_history: list[AuctionEvent] = []
        self.play_history: list[PlayEvent] = []
        self.declaration_history: list[DeclarationEvent] = []
        self.summary: RoundSummary | None = None
        self.last_actor = -1
        self.surmanche_active = False

    def reset(self, seed: int | None = None, dealer: int | None = None) -> None:
        if seed is not None:
            self.rng.seed(seed)

        deck = list(range(NUM_CARDS))
        self.rng.shuffle(deck)
        self.hands = [set(deck[player * 8 : (player + 1) * 8]) for player in range(NUM_PLAYERS)]

        self.phase = Phase.BIDDING
        self.dealer = self.rng.randrange(NUM_PLAYERS) if dealer is None else dealer % NUM_PLAYERS
        self.current_player = (self.dealer + 1) % NUM_PLAYERS
        self.normal_bid_turn = self.current_player
        self.highest_bid_value = 0
        self.highest_bidder = -1
        self.trump = -1
        self.double_state = 0
        self.auction_mode = AuctionMode.NORMAL
        self.interrupt_queue = []
        self.passes_since_action = 0
        self.total_passes_without_bid = 0
        self.current_trick = []
        self.trick_leader = -1
        self.completed_tricks = 0
        self.team_points = [0, 0]
        self.team_trick_wins = [0, 0]
        self.played_mask = 0
        self.belote_progress = [0, 0, 0, 0]
        self.belote_announced = [False, False, False, False]
        self.belote_pending = [False, False, False, False]
        self.belote_scored = [False, False, False, False]
        self.auction_history = []
        self.play_history = []
        self.declaration_history = []
        self.summary = None
        self.last_actor = -1
        self.surmanche_active = False

    def legal_action_ids(self) -> list[int]:
        if self.phase == Phase.BIDDING:
            return self._legal_bidding_actions(self.current_player)
        if self.phase == Phase.PLAYING:
            if self.belote_pending[self.current_player]:
                pending_cards = self._pending_belote_cards(self.current_player)
                return pending_cards if pending_cards else self.legal_play_cards(self.current_player)
            actions = self.legal_play_cards(self.current_player)
            if self.can_announce_belote(self.current_player):
                actions.append(BELOTE_ACTION)
            return actions
        return []

    def _legal_bidding_actions(self, player: int) -> list[int]:
        actions = [PASS_ACTION]

        if self.auction_mode == AuctionMode.SURCONTRE:
            return actions + self._surcontre_actions_for_player(player)

        if self.auction_mode == AuctionMode.REACTION:
            return actions + self._reaction_actions_for_player(player)

        if self.highest_bidder != -1:
            if self.double_state == 0 and TEAM_OF_PLAYER[player] != TEAM_OF_PLAYER[self.highest_bidder]:
                actions.append(CONTRE_ACTION)
            elif self.double_state == 1 and TEAM_OF_PLAYER[player] == TEAM_OF_PLAYER[self.highest_bidder]:
                actions.append(SURCONTRE_ACTION)
            if self._surmanche_actions_for_player(player):
                actions.append(SURMANCHE_ACTION)

        for value in BID_VALUES:
            if value <= self.highest_bid_value:
                continue
            for trump in range(NUM_SUITS):
                if self.is_legal_bid(player, value, trump):
                    actions.append(bid_action_id(value, trump))

        return actions

    def is_legal_bid(self, player: int, value: int, trump: int) -> bool:
        hand = self.hands[player]
        if value not in BID_VALUES:
            return False
        if trump < 0 or trump >= NUM_SUITS:
            return False
        if value <= self.highest_bid_value:
            return False

        if self.highest_bidder != -1:
            return value == CAPOT_VALUE or value <= MAX_NUMERIC_BID

        if value == CAPOT_VALUE:
            return True

        return has_opening_shape_for_bid(hand, value, trump)

    def _reaction_actions_for_player(self, player: int) -> list[int]:
        if self.highest_bidder == -1 or self.double_state != 0:
            return []

        actions: list[int] = []
        bidder_team = TEAM_OF_PLAYER[self.highest_bidder]
        player_team = TEAM_OF_PLAYER[player]
        if player_team != bidder_team:
            actions.append(CONTRE_ACTION)
            actions += self._surmanche_actions_for_player(player)

        if self.highest_bid_value < CAPOT_VALUE:
            for trump in range(NUM_SUITS):
                if self.is_legal_bid(player, CAPOT_VALUE, trump):
                    actions.append(bid_action_id(CAPOT_VALUE, trump))
        return actions

    def _surmanche_actions_for_player(self, player: int) -> list[int]:
        if self.highest_bidder == -1:
            return []
        if self.surmanche_active or self.highest_bid_value != MAX_NUMERIC_BID:
            return []
        if TEAM_OF_PLAYER[player] == TEAM_OF_PLAYER[self.highest_bidder]:
            return []
        return [SURMANCHE_ACTION]

    def _surcontre_actions_for_player(self, player: int) -> list[int]:
        if self.highest_bidder == -1 or self.double_state != 1:
            return []
        if TEAM_OF_PLAYER[player] == TEAM_OF_PLAYER[self.highest_bidder]:
            return [SURCONTRE_ACTION]
        return []

    def legal_play_cards(self, player: int) -> list[int]:
        hand = self.hands[player]
        if not self.current_trick:
            return list(hand)

        led_suit = suit_of(self.current_trick[0][1])
        follow_cards = [card for card in hand if suit_of(card) == led_suit]
        if follow_cards:
            return follow_cards

        current_winner, winning_card = trick_winner(self.current_trick, self.trump)
        if TEAM_OF_PLAYER[current_winner] == TEAM_OF_PLAYER[player]:
            return list(hand)

        trumps = [card for card in hand if suit_of(card) == self.trump]
        if not trumps:
            return list(hand)

        if suit_of(winning_card) == self.trump:
            overtrumps = [
                card
                for card in trumps
                if card_strength(card, self.trump) > card_strength(winning_card, self.trump)
            ]
            return overtrumps if overtrumps else trumps

        return trumps

    def can_announce_belote(self, player: int) -> bool:
        if self.trump < 0 or self.highest_bidder < 0:
            return False
        if TEAM_OF_PLAYER[player] != TEAM_OF_PLAYER[self.highest_bidder]:
            return False
        if self.belote_announced[player] or self.belote_pending[player] or self.belote_scored[player]:
            return False
        hand = self.hands[player]
        has_pair = make_card(self.trump, RANK_Q) in hand and make_card(self.trump, RANK_K) in hand
        return has_pair and bool(self._pending_belote_cards(player))

    def has_trump_belote_pair(self, player: int) -> bool:
        if self.trump < 0:
            return False
        hand = self.hands[player]
        return make_card(self.trump, RANK_Q) in hand and make_card(self.trump, RANK_K) in hand

    def _pending_belote_cards(self, player: int) -> list[int]:
        if self.trump < 0:
            return []
        belote_cards = {make_card(self.trump, RANK_Q), make_card(self.trump, RANK_K)}
        return [card for card in self.legal_play_cards(player) if card in belote_cards]

    def apply_action(self, action: int) -> None:
        if action not in self.legal_action_ids():
            raise InvalidAction(
                f"Illegal action {action_to_string(action)} for player {self.current_player} in {self.phase.name}."
            )

        self.last_actor = self.current_player
        if self.phase == Phase.BIDDING:
            self._apply_bidding_action(action)
        elif self.phase == Phase.PLAYING:
            if action == BELOTE_ACTION:
                self._apply_belote_announcement()
            else:
                self._apply_play_action(action)
        else:
            raise InvalidAction("The round is already done.")

    def _apply_bidding_action(self, action: int) -> None:
        self._record_auction_event(action)

        if action == PASS_ACTION:
            self._apply_pass()
            return

        if action == CONTRE_ACTION:
            self.double_state = 1
            self.passes_since_action = 0
            # Enter the surcontre window immediately: only the bidding team may
            # respond (surcontre or pass). Once all have responded, or if none
            # can surcontre, _advance_interrupt_window calls _start_playing().
            self._start_surcontre_window(self.current_player)
            return

        if action == SURCONTRE_ACTION:
            self.double_state = 2
            self.passes_since_action = 0
            self._start_playing()
            return

        if action == SURMANCHE_ACTION:
            self.highest_bid_value = self.highest_bid_value + 10
            self.highest_bidder = self.current_player
            self.double_state = 0
            self.passes_since_action = 0
            self.total_passes_without_bid = 0
            self.auction_mode = AuctionMode.NORMAL
            self.interrupt_queue = []
            self.surmanche_active = True
            self._start_playing()
            return

        value, trump = decode_bid_action(action)
        bidder = self.current_player
        self.highest_bid_value = value
        self.highest_bidder = bidder
        self.trump = trump
        self.double_state = 0
        self.passes_since_action = 0
        self.total_passes_without_bid = 0
        self.surmanche_active = False
        self.normal_bid_turn = (bidder + 1) % NUM_PLAYERS
        self.current_player = self.normal_bid_turn
        self.auction_mode = AuctionMode.NORMAL
        self.interrupt_queue = []

    def _apply_pass(self) -> None:
        if self.auction_mode == AuctionMode.REACTION:
            self._advance_interrupt_window()
            return

        if self.auction_mode != AuctionMode.NORMAL:
            self._advance_interrupt_window()
            return

        if self.highest_bidder == -1:
            self.total_passes_without_bid += 1
            if self.total_passes_without_bid >= NUM_PLAYERS:
                self._finish_pass_out()
                return
            self._advance_player()
            self.normal_bid_turn = self.current_player
            return

        self.passes_since_action += 1
        next_player = (self.current_player + 1) % NUM_PLAYERS
        if self.passes_since_action >= NUM_PLAYERS - 1 or next_player == self.highest_bidder:
            self._start_playing()
            return
        self.current_player = next_player
        self.normal_bid_turn = self.current_player

    def _start_playing(self) -> None:
        self.phase = Phase.PLAYING
        self.auction_mode = AuctionMode.NORMAL
        self.interrupt_queue = []
        self.current_player = (self.dealer + 1) % NUM_PLAYERS
        self.trick_leader = self.current_player
        self.current_trick = []

    def _start_reaction_window(self, actor: int) -> None:
        self.auction_mode = AuctionMode.REACTION
        self.interrupt_queue = [
            player
            for player in self._players_clockwise_after(actor)
            if self._reaction_actions_for_player(player)
        ]
        self._advance_interrupt_window()

    def _start_surcontre_window(self, actor: int) -> None:
        self.auction_mode = AuctionMode.SURCONTRE
        self.interrupt_queue = [
            player
            for player in self._players_clockwise_after(actor)
            if self._surcontre_actions_for_player(player)
        ]
        self._advance_interrupt_window()

    def _advance_interrupt_window(self) -> None:
        while self.interrupt_queue:
            player = self.interrupt_queue.pop(0)
            if self.auction_mode == AuctionMode.REACTION and self._reaction_actions_for_player(player):
                self.current_player = player
                return
            if self.auction_mode == AuctionMode.SURCONTRE and self._surcontre_actions_for_player(player):
                self.current_player = player
                return

        if self.auction_mode == AuctionMode.REACTION:
            self.auction_mode = AuctionMode.NORMAL
            if self.highest_bid_value == CAPOT_VALUE:
                self._start_playing()
            else:
                self.current_player = self.normal_bid_turn
            return

        if self.auction_mode == AuctionMode.SURCONTRE:
            self._start_playing()

    def _players_clockwise_after(self, player: int) -> list[int]:
        return [(player + offset) % NUM_PLAYERS for offset in range(1, NUM_PLAYERS)]

    def _record_auction_event(self, action: int) -> None:
        self.auction_history.append(
            AuctionEvent(
                player=self.current_player,
                action=action,
                mode=int(self.auction_mode),
                scheduled_player=self.normal_bid_turn,
            )
        )

    def _apply_belote_announcement(self) -> None:
        player = self.current_player
        self.belote_announced[player] = True
        self.belote_pending[player] = True
        self.declaration_history.append(
            DeclarationEvent(
                player=player,
                action=BELOTE_ACTION,
                trick_index=self.completed_tricks,
            )
        )

    def _apply_play_action(self, card: int) -> None:
        player = self.current_player
        self.belote_pending[player] = False
        self.hands[player].remove(card)
        self.played_mask |= 1 << card
        self._apply_belote_if_needed(player, card)
        self.play_history.append(
            PlayEvent(
                player=player,
                card=card,
                trick_index=self.completed_tricks,
                trick_position=len(self.current_trick),
            )
        )
        self.current_trick.append((player, card))

        if len(self.current_trick) == NUM_PLAYERS:
            self._finish_trick()
            return

        self._advance_player()

    def _apply_belote_if_needed(self, player: int, card: int) -> None:
        if suit_of(card) != self.trump:
            return

        rank = rank_of(card)
        if rank == RANK_Q:
            self.belote_progress[player] |= 1
        elif rank == RANK_K:
            self.belote_progress[player] |= 2
        else:
            return

        if self.highest_bidder < 0 or TEAM_OF_PLAYER[player] != TEAM_OF_PLAYER[self.highest_bidder]:
            return

        if self.belote_progress[player] == 3 and self.belote_announced[player] and not self.belote_scored[player]:
            self.team_points[TEAM_OF_PLAYER[player]] += BELOTE_REBELOTE_POINTS
            self.belote_scored[player] = True

    def _finish_trick(self) -> None:
        winner, _ = trick_winner(self.current_trick, self.trump)
        points = sum(card_points(card, self.trump) for _, card in self.current_trick)
        if self.completed_tricks == 7:
            points += LAST_TRICK_BONUS

        winner_team = TEAM_OF_PLAYER[winner]
        self.team_points[winner_team] += points
        self.team_trick_wins[winner_team] += 1
        self.completed_tricks += 1
        self.current_trick = []

        if self.completed_tricks == 8:
            self._finish_round()
            return

        self.trick_leader = winner
        self.current_player = winner

    def _finish_pass_out(self) -> None:
        self.phase = Phase.DONE
        self.summary = RoundSummary(
            raw_points=(0, 0),
            settled_points=(0, 0),
            bidder=-1,
            bid_team=-1,
            bid_value=0,
            trump=-1,
            multiplier=1,
            contract_success=False,
            winner_team=-1,
            point_diff=0,
            unannounced_capot_team=-1,
            surmanche=False,
            pass_out=True,
        )

    def _finish_round(self) -> None:
        self.phase = Phase.DONE
        bid_team = TEAM_OF_PLAYER[self.highest_bidder]
        defender_team = 1 - bid_team
        raw = (self.team_points[0], self.team_points[1])
        belote_bonus = self._belote_bonus_by_team()
        adjusted_raw = [raw[0], raw[1]]
        unannounced_capot_team = -1
        if self.highest_bid_value != CAPOT_VALUE:
            for team in range(NUM_TEAMS):
                if self.team_trick_wins[team] == 8:
                    unannounced_capot_team = team
                    adjusted_raw[team] = UNANNOUNCED_CAPOT_VALUE + belote_bonus[team]
                    adjusted_raw[1 - team] = belote_bonus[1 - team]
                    break
        total_adjusted = adjusted_raw[0] + adjusted_raw[1]
        multiplier = (1, 2, 4)[self.double_state]

        if self.highest_bid_value == CAPOT_VALUE:
            contract_success = self.team_trick_wins[bid_team] == 8
        else:
            contract_success = adjusted_raw[bid_team] >= self.highest_bid_value and adjusted_raw[bid_team] > adjusted_raw[defender_team]

        settled = [0, 0]
        winner_team = -1
        if self.surmanche_active:
            winner_team = bid_team if contract_success else defender_team
            settled[winner_team] = SURMANCHE_POINTS
        elif self.highest_bid_value == CAPOT_VALUE and contract_success:
            settled[bid_team] = CAPOT_VALUE * multiplier + belote_bonus[bid_team]
            settled[defender_team] = belote_bonus[defender_team]
        elif self.highest_bid_value == CAPOT_VALUE:
            settled[defender_team] = CAPOT_VALUE * multiplier + belote_bonus[0] + belote_bonus[1]
            settled[bid_team] = 0
        elif contract_success:
            settled[0] = adjusted_raw[0]
            settled[1] = adjusted_raw[1]
            settled[bid_team] += self.highest_bid_value * multiplier
        else:
            settled[defender_team] = total_adjusted + self.highest_bid_value * multiplier
            settled[bid_team] = 0

        if winner_team == -1:
            if settled[0] > settled[1]:
                winner_team = 0
            elif settled[1] > settled[0]:
                winner_team = 1
        point_diff = abs(settled[0] - settled[1])

        self.summary = RoundSummary(
            raw_points=raw,
            settled_points=(settled[0], settled[1]),
            bidder=self.highest_bidder,
            bid_team=bid_team,
            bid_value=self.highest_bid_value,
            trump=self.trump,
            multiplier=multiplier,
            contract_success=contract_success,
            winner_team=winner_team,
            point_diff=point_diff,
            unannounced_capot_team=unannounced_capot_team,
            surmanche=self.surmanche_active,
        )

    def _belote_bonus_by_team(self) -> list[int]:
        bonus = [0, 0]
        for player, scored in enumerate(self.belote_scored):
            if scored:
                bonus[TEAM_OF_PLAYER[player]] += BELOTE_REBELOTE_POINTS
        return bonus

    def reward_for_player(self, player: int, reward_scale: float = 500.0) -> float:
        return self.reward_for_team(TEAM_OF_PLAYER[player], reward_scale)

    def reward_for_team(self, team: int, reward_scale: float = 500.0) -> float:
        if self.summary is None or self.summary.pass_out or self.summary.winner_team == -1:
            return 0.0
        sign = 1.0 if team == self.summary.winner_team else -1.0
        scaled_margin = min(self.summary.point_diff / reward_scale, 1.0)
        return sign * (1.0 + scaled_margin)

    def _advance_player(self) -> None:
        self.current_player = (self.current_player + 1) % NUM_PLAYERS

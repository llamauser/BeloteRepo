import unittest

from beloterl.core import (
    ACTION_SPACE_SIZE,
    AuctionMode,
    BELOTE_ACTION,
    BID_VALUES,
    CAPOT_VALUE,
    CONTRE_ACTION,
    PASS_ACTION,
    Phase,
    RANK_10,
    RANK_7,
    RANK_8,
    RANK_9,
    RANK_A,
    RANK_J,
    RANK_K,
    RANK_Q,
    SURMANCHE_ACTION,
    TEAM_OF_PLAYER,
    TunisianBeloteState,
    bid_action_id,
    make_card,
)
from beloterl.env import TunisianBeloteEnv


def cards(*items):
    return {make_card(suit, rank) for suit, rank in items}


class BiddingRulesTest(unittest.TestCase):
    def make_state(self):
        state = TunisianBeloteState()
        state.reset(seed=1, dealer=3)
        state.phase = Phase.BIDDING
        state.auction_mode = AuctionMode.NORMAL
        state.double_state = 0
        return state

    def test_140_bid_step_is_available(self):
        self.assertIn(140, BID_VALUES)
        self.assertEqual(ACTION_SPACE_SIZE, 73)

    def test_opening_90_and_100_are_open_any_suit(self):
        state = self.make_state()
        state.highest_bidder = -1
        state.highest_bid_value = 0
        state.current_player = 0
        state.hands[0] = cards(
            (0, RANK_7),
            (0, RANK_8),
            (1, RANK_A),
            (2, RANK_A),
            (2, RANK_Q),
            (3, RANK_K),
            (3, RANK_10),
            (3, RANK_9),
        )

        self.assertTrue(state.is_legal_bid(0, 90, 0))
        self.assertTrue(state.is_legal_bid(0, 90, 3))
        self.assertTrue(state.is_legal_bid(0, 100, 3))

    def test_free_plus_ten_raise_is_allowed_after_first_bid(self):
        state = self.make_state()
        state.highest_bidder = 1
        state.highest_bid_value = 90
        state.trump = 0
        state.current_player = 2
        state.hands[2] = cards(
            (1, RANK_7),
            (1, RANK_8),
            (2, RANK_Q),
            (2, RANK_K),
            (3, RANK_10),
            (3, RANK_A),
            (0, RANK_7),
            (0, RANK_8),
        )

        self.assertTrue(state.is_legal_bid(2, 100, 1))

    def test_teammate_gets_normal_raise_after_bid_even_with_capot_shape(self):
        state = self.make_state()
        state.highest_bidder = 0
        state.highest_bid_value = 90
        state.trump = 0
        state.current_player = 2
        state.hands[2] = cards(
            (0, RANK_7),
            (0, RANK_8),
            (0, RANK_A),
            (1, RANK_A),
            (2, RANK_Q),
            (2, RANK_K),
            (3, RANK_10),
            (3, RANK_9),
        )

        legal = state.legal_action_ids()

        self.assertEqual(state.auction_mode, AuctionMode.NORMAL)
        self.assertIn(bid_action_id(100, 0), legal)

    def test_opening_jump_to_110_requires_tunisian_signal_shape(self):
        state = self.make_state()
        state.highest_bidder = -1
        state.highest_bid_value = 0
        state.trump = 0
        state.current_player = 2
        state.hands[2] = cards(
            (1, RANK_7),
            (1, RANK_8),
            (2, RANK_Q),
            (2, RANK_K),
            (3, RANK_10),
            (3, RANK_A),
            (0, RANK_7),
            (0, RANK_8),
        )

        self.assertFalse(state.is_legal_bid(2, 110, 1))

        state.hands[2] = cards(
            (1, RANK_J),
            (1, RANK_9),
            (1, RANK_A),
            (1, RANK_10),
            (0, RANK_7),
            (2, RANK_8),
            (3, RANK_Q),
            (3, RANK_K),
        )

        self.assertTrue(state.is_legal_bid(2, 110, 1))

    def test_opening_tunisian_signal_allows_top_trumps_with_length(self):
        state = self.make_state()
        state.highest_bidder = -1
        state.highest_bid_value = 0
        state.trump = 0
        state.current_player = 2

        state.hands[2] = cards(
            (1, RANK_J),
            (1, RANK_9),
            (1, RANK_A),
            (1, RANK_7),
            (1, RANK_8),
            (0, RANK_7),
            (2, RANK_Q),
            (3, RANK_K),
        )
        self.assertTrue(state.is_legal_bid(2, 110, 1))

        state.hands[2] = cards(
            (1, RANK_J),
            (1, RANK_9),
            (1, RANK_7),
            (1, RANK_8),
            (1, RANK_Q),
            (1, RANK_K),
            (0, RANK_7),
            (2, RANK_A),
        )
        self.assertTrue(state.is_legal_bid(2, 120, 1))

        state.hands[2] = cards(
            (1, RANK_J),
            (1, RANK_9),
            (1, RANK_7),
            (1, RANK_8),
            (1, RANK_Q),
            (0, RANK_K),
            (2, RANK_A),
            (3, RANK_10),
        )
        self.assertFalse(state.is_legal_bid(2, 110, 1))

    def test_after_first_bid_all_higher_numeric_bids_are_legal(self):
        state = self.make_state()
        state.highest_bidder = 1
        state.highest_bid_value = 90
        state.trump = 0
        state.current_player = 2
        state.hands[2] = cards(
            (1, RANK_7),
            (1, RANK_8),
            (1, RANK_Q),
            (2, RANK_K),
            (2, RANK_10),
            (3, RANK_A),
            (0, RANK_7),
            (0, RANK_8),
        )

        self.assertTrue(state.is_legal_bid(2, 100, 0))
        self.assertTrue(state.is_legal_bid(2, 100, 1))
        self.assertTrue(state.is_legal_bid(2, 110, 1))
        self.assertTrue(state.is_legal_bid(2, 160, 3))

    def test_capot_is_unrestricted_after_someone_has_bid(self):
        state = self.make_state()
        state.highest_bidder = 1
        state.highest_bid_value = 90
        state.trump = 0
        state.current_player = 2
        state.hands[2] = cards(
            (1, RANK_7),
            (1, RANK_8),
            (1, RANK_Q),
            (2, RANK_K),
            (2, RANK_10),
            (3, RANK_A),
            (0, RANK_7),
            (0, RANK_8),
        )

        self.assertTrue(state.is_legal_bid(2, CAPOT_VALUE, 1))
        self.assertTrue(state.is_legal_bid(2, CAPOT_VALUE, 2))

    def test_capot_is_available_in_reaction_window_without_shape(self):
        state = self.make_state()
        state.highest_bidder = 0
        state.highest_bid_value = 90
        state.trump = 0
        state.current_player = 1
        state.auction_mode = AuctionMode.REACTION
        state.hands[1] = cards(
            (0, RANK_7),
            (1, RANK_7),
            (1, RANK_8),
            (2, RANK_7),
            (2, RANK_8),
            (2, RANK_Q),
            (3, RANK_K),
            (3, RANK_8),
        )

        legal = state.legal_action_ids()

        self.assertIn(bid_action_id(CAPOT_VALUE, 0), legal)
        self.assertIn(bid_action_id(CAPOT_VALUE, 3), legal)

    def test_surmanche_only_available_over_160(self):
        state = self.make_state()
        state.highest_bidder = 1
        state.highest_bid_value = 150
        state.trump = 0
        state.current_player = 2

        self.assertNotIn(SURMANCHE_ACTION, state.legal_action_ids())

        state.highest_bid_value = 160

        self.assertIn(SURMANCHE_ACTION, state.legal_action_ids())

    def test_normal_raise_available_after_north_pass_east_90_clubs(self):
        state = self.make_state()
        state.reset(seed=1, dealer=3)  # North opens.
        state.hands[1] = cards(
            (0, RANK_7),
            (1, RANK_A),
            (2, RANK_A),
            (1, RANK_Q),
            (1, RANK_K),
            (2, RANK_7),
            (2, RANK_8),
            (3, RANK_Q),
            (3, RANK_K),
        )

        state.apply_action(PASS_ACTION)  # North
        state.apply_action(bid_action_id(90, 0))  # East: 90 clubs

        self.assertEqual(state.current_player, 2)
        legal = state.legal_action_ids()
        self.assertIn(bid_action_id(100, 0), legal)
        self.assertIn(bid_action_id(100, 1), legal)
        self.assertIn(bid_action_id(100, 2), legal)
        self.assertIn(bid_action_id(100, 3), legal)
        self.assertIn(CONTRE_ACTION, legal)
        self.assertNotIn(SURMANCHE_ACTION, legal)

    def test_bid_followed_by_three_passes_starts_play(self):
        state = self.make_state()
        state.current_player = 1
        state.normal_bid_turn = 1
        state.dealer = 0
        state.hands[1] = cards(
            (3, RANK_7),
            (0, RANK_A),
            (1, RANK_A),
            (2, RANK_7),
            (2, RANK_8),
            (2, RANK_Q),
            (2, RANK_K),
            (2, RANK_10),
        )

        state.apply_action(bid_action_id(100, 3))

        self.assertEqual(state.phase, Phase.BIDDING)
        self.assertEqual(state.auction_mode, AuctionMode.NORMAL)
        self.assertEqual(state.current_player, 2)

        state.apply_action(PASS_ACTION)  # South
        state.apply_action(PASS_ACTION)  # West
        state.apply_action(PASS_ACTION)  # North

        self.assertEqual(state.phase, Phase.PLAYING)
        self.assertEqual(state.current_player, 1)

    def test_raise_followed_by_three_passes_starts_play(self):
        state = self.make_state()
        state.current_player = 1
        state.normal_bid_turn = 1
        state.dealer = 0
        state.hands[1] = cards(
            (3, RANK_7),
            (0, RANK_A),
            (1, RANK_A),
            (2, RANK_7),
            (2, RANK_8),
            (2, RANK_Q),
            (2, RANK_K),
            (2, RANK_10),
        )
        state.hands[3] = cards(
            (3, RANK_8),
            (0, RANK_7),
            (0, RANK_8),
            (1, RANK_7),
            (1, RANK_8),
            (2, RANK_7),
            (2, RANK_8),
            (2, RANK_Q),
        )

        state.apply_action(bid_action_id(100, 3))  # East
        state.apply_action(PASS_ACTION)  # South
        state.apply_action(bid_action_id(110, 3))  # West

        self.assertEqual(state.phase, Phase.BIDDING)
        self.assertEqual(state.auction_mode, AuctionMode.NORMAL)
        self.assertEqual(state.current_player, 0)

        state.apply_action(PASS_ACTION)  # North
        state.apply_action(PASS_ACTION)  # East
        state.apply_action(PASS_ACTION)  # South

        self.assertEqual(state.phase, Phase.PLAYING)
        self.assertEqual(state.auction_mode, AuctionMode.NORMAL)
        self.assertEqual(state.current_player, 1)

    def test_auction_starts_play_when_passes_return_to_bidder(self):
        state = self.make_state()
        state.highest_bidder = 2
        state.highest_bid_value = 100
        state.trump = 0
        state.current_player = 3
        state.normal_bid_turn = 3
        state.passes_since_action = 0

        state.apply_action(PASS_ACTION)  # West
        self.assertEqual(state.phase, Phase.BIDDING)
        self.assertEqual(state.current_player, 0)

        state.apply_action(PASS_ACTION)  # North
        self.assertEqual(state.phase, Phase.BIDDING)
        self.assertEqual(state.current_player, 1)

        state.apply_action(PASS_ACTION)  # East, next would be South bidder
        self.assertEqual(state.phase, Phase.PLAYING)
        self.assertEqual(state.current_player, 0)

    def test_auction_closes_when_next_turn_is_bidder_even_if_pass_counter_is_low(self):
        state = self.make_state()
        state.highest_bidder = 2
        state.highest_bid_value = 100
        state.trump = 0
        state.current_player = 1
        state.normal_bid_turn = 1
        state.passes_since_action = 1

        state.apply_action(PASS_ACTION)

        self.assertEqual(state.phase, Phase.PLAYING)
        self.assertEqual(state.current_player, 0)

    def test_belote_announcement_is_only_useful_for_bid_team_and_forces_pair_play(self):
        state = self.make_state()
        state.phase = Phase.PLAYING
        state.highest_bidder = 0
        state.highest_bid_value = 90
        state.trump = 0
        state.current_player = 0
        state.hands[0] = cards(
            (0, RANK_Q),
            (0, RANK_K),
            (1, RANK_7),
            (1, RANK_8),
            (2, RANK_7),
            (2, RANK_8),
            (3, RANK_7),
            (3, RANK_8),
        )

        self.assertIn(BELOTE_ACTION, state.legal_action_ids())
        state.apply_action(BELOTE_ACTION)

        legal_after_announce = state.legal_action_ids()
        self.assertCountEqual(legal_after_announce, [make_card(0, RANK_Q), make_card(0, RANK_K)])

        state.current_player = 1
        state.hands[1] = cards(
            (0, RANK_Q),
            (0, RANK_K),
            (1, RANK_7),
            (1, RANK_8),
            (2, RANK_7),
            (2, RANK_8),
            (3, RANK_7),
            (3, RANK_8),
        )
        self.assertNotIn(BELOTE_ACTION, state.legal_action_ids())

    def test_partner_raise_has_no_intermediate_reward(self):
        env = TunisianBeloteEnv()
        env.reset(seed=1, options={"dealer": 3})
        env.state.phase = Phase.BIDDING
        env.state.auction_mode = AuctionMode.NORMAL
        env.state.highest_bidder = 0
        env.state.highest_bid_value = 90
        env.state.trump = 0
        env.state.current_player = 2
        env.state.normal_bid_turn = 2
        self.assertEqual(TEAM_OF_PLAYER[0], TEAM_OF_PLAYER[2])
        env.state.hands[2] = cards(
            (0, RANK_7),
            (1, RANK_A),
            (1, RANK_10),
            (2, RANK_7),
            (2, RANK_8),
            (2, RANK_Q),
            (3, RANK_K),
            (3, RANK_8),
        )

        _, good_reward, _, _, _ = env.step(bid_action_id(100, 0))
        self.assertEqual(good_reward, 0.0)

        env = TunisianBeloteEnv()
        env.reset(seed=2, options={"dealer": 3})
        env.state.phase = Phase.BIDDING
        env.state.auction_mode = AuctionMode.NORMAL
        env.state.highest_bidder = 0
        env.state.highest_bid_value = 90
        env.state.trump = 0
        env.state.current_player = 2
        env.state.normal_bid_turn = 2
        env.state.hands[2] = cards(
            (0, RANK_7),
            (1, RANK_7),
            (1, RANK_8),
            (2, RANK_7),
            (2, RANK_8),
            (2, RANK_Q),
            (3, RANK_K),
            (3, RANK_8),
        )

        _, bad_reward, _, _, _ = env.step(bid_action_id(100, 0))
        self.assertEqual(bad_reward, 0.0)

    def test_overbid_has_no_intermediate_reward(self):
        env = TunisianBeloteEnv()
        env.reset(seed=4, options={"dealer": 3})
        env.state.phase = Phase.BIDDING
        env.state.auction_mode = AuctionMode.NORMAL
        env.state.highest_bidder = 1
        env.state.highest_bid_value = 90
        env.state.trump = 0
        env.state.current_player = 2
        env.state.normal_bid_turn = 2
        env.state.hands[2] = cards(
            (1, RANK_7),
            (1, RANK_8),
            (1, RANK_Q),
            (2, RANK_K),
            (2, RANK_10),
            (3, RANK_A),
            (0, RANK_7),
            (0, RANK_8),
        )
        _, reachable_reward, _, _, _ = env.step(bid_action_id(100, 1))

        env = TunisianBeloteEnv()
        env.reset(seed=4, options={"dealer": 3})
        env.state.phase = Phase.BIDDING
        env.state.auction_mode = AuctionMode.NORMAL
        env.state.highest_bidder = 1
        env.state.highest_bid_value = 140
        env.state.trump = 0
        env.state.current_player = 2
        env.state.normal_bid_turn = 2
        env.state.hands[2] = cards(
            (1, RANK_7),
            (1, RANK_8),
            (1, RANK_Q),
            (2, RANK_K),
            (2, RANK_10),
            (3, RANK_A),
            (0, RANK_7),
            (0, RANK_8),
        )
        _, overbid_reward, _, _, _ = env.step(bid_action_id(150, 1))

        self.assertEqual(reachable_reward, 0.0)
        self.assertEqual(overbid_reward, 0.0)

    def test_passing_with_opening_90_available_has_no_intermediate_reward(self):
        env = TunisianBeloteEnv()
        env.reset(seed=3, options={"dealer": 3})
        env.state.phase = Phase.BIDDING
        env.state.auction_mode = AuctionMode.NORMAL
        env.state.highest_bidder = -1
        env.state.current_player = 0
        env.state.normal_bid_turn = 0
        env.state.hands[0] = cards(
            (0, RANK_7),
            (0, RANK_8),
            (1, RANK_A),
            (2, RANK_A),
            (2, RANK_Q),
            (2, RANK_K),
            (3, RANK_10),
            (3, RANK_9),
        )

        _, reward, _, _, _ = env.step(PASS_ACTION)
        self.assertEqual(reward, 0.0)


if __name__ == "__main__":
    unittest.main()

import random
import unittest

import numpy as np

from beloterl.core import (
    ACTION_SPACE_SIZE,
    BELOTE_ACTION,
    NUM_CARDS,
    PASS_ACTION,
    Phase,
)
from beloterl.env import OBS_SIZE, TunisianBeloteEnv, TunisianBeloteTeamEnv


class GameIntegrityTest(unittest.TestCase):
    def choose_action(self, rng: random.Random, env: TunisianBeloteEnv) -> int:
        legal = list(env.state.legal_action_ids())
        self.assertTrue(legal)

        if env.state.phase == Phase.BIDDING and PASS_ACTION in legal and env.state.highest_bidder >= 0:
            if rng.random() < 0.7:
                return PASS_ACTION

        return rng.choice(legal)

    def assert_mask_matches_state(self, env: TunisianBeloteEnv) -> None:
        mask = env.action_masks()
        self.assertEqual(mask.shape, (ACTION_SPACE_SIZE,))
        self.assertEqual(mask.dtype, np.bool_)
        self.assertCountEqual(np.flatnonzero(mask).tolist(), env.state.legal_action_ids())

    def assert_obs_is_valid(self, obs: np.ndarray) -> None:
        self.assertEqual(obs.shape, (OBS_SIZE,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())
        self.assertGreaterEqual(float(obs.min()), 0.0)
        self.assertLessEqual(float(obs.max()), 1.0)

    def test_random_legal_full_rounds_finish_cleanly(self):
        rng = random.Random(123)

        for seed in range(100):
            env = TunisianBeloteEnv()
            obs, _ = env.reset(seed=seed)
            self.assert_obs_is_valid(obs)

            for _ in range(256):
                if env.state.phase == Phase.DONE:
                    break

                self.assert_mask_matches_state(env)
                action = self.choose_action(rng, env)

                if env.state.phase == Phase.PLAYING:
                    legal_cards = set(env.state.legal_play_cards(env.state.current_player))
                    if action != BELOTE_ACTION:
                        self.assertIn(action, legal_cards)
                    else:
                        self.assertIn(action, env.state.legal_action_ids())

                obs, reward, terminated, truncated, info = env.step(action)
                self.assert_obs_is_valid(obs)
                self.assertIsInstance(reward, float)
                self.assertFalse(truncated)
                if terminated:
                    self.assertEqual(env.state.phase, Phase.DONE)
                    self.assertIn("round_summary", info)
                    break

            self.assertEqual(env.state.phase, Phase.DONE)
            self.assertIsNotNone(env.state.summary)

    def test_team_env_random_controlled_rounds_finish_cleanly(self):
        rng = random.Random(456)

        for seed in range(40):
            env = TunisianBeloteTeamEnv(controlled_team=seed % 2)
            obs, _ = env.reset(seed=seed)
            self.assert_obs_is_valid(obs)

            for _ in range(128):
                if env.state.phase == Phase.DONE:
                    break

                self.assert_mask_matches_state(env)
                action = self.choose_action(rng, env)
                obs, _, terminated, truncated, info = env.step(action)
                self.assert_obs_is_valid(obs)
                self.assertFalse(truncated)
                if terminated:
                    self.assertIn("round_summary", info)
                    break

            self.assertEqual(env.state.phase, Phase.DONE)


if __name__ == "__main__":
    unittest.main()

"""Fast headless Tunisian Belote RL environment."""

from beloterl.core import (
    ACTION_SPACE_SIZE,
    AuctionEvent,
    AuctionMode,
    BELOTE_ACTION,
    BID_VALUES,
    CAPOT_VALUE,
    DeclarationEvent,
    MAX_AUCTION_HISTORY,
    MAX_PLAY_HISTORY,
    NUM_CARDS,
    PlayEvent,
    UNANNOUNCED_CAPOT_VALUE,
    InvalidAction,
    Phase,
    TunisianBeloteState,
    action_to_string,
    card_name,
)


def __getattr__(name: str):
    if name == "TunisianBeloteEnv":
        from beloterl.env import TunisianBeloteEnv

        return TunisianBeloteEnv
    raise AttributeError(name)

__all__ = [
    "ACTION_SPACE_SIZE",
    "AuctionEvent",
    "AuctionMode",
    "BELOTE_ACTION",
    "BID_VALUES",
    "CAPOT_VALUE",
    "DeclarationEvent",
    "MAX_AUCTION_HISTORY",
    "MAX_PLAY_HISTORY",
    "NUM_CARDS",
    "PlayEvent",
    "UNANNOUNCED_CAPOT_VALUE",
    "InvalidAction",
    "Phase",
    "TunisianBeloteEnv",
    "TunisianBeloteState",
    "action_to_string",
    "card_name",
]

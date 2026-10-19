"""Direct, fast access to the cabt engine for training (about 10 ms per random game).

The arena uses kaggle_environments so results match the ladder; training talks
to the library directly to avoid that overhead. One game is one best-of-1 battle.
"""
import ctypes
import json

MAX_STEPS = 3000  # safety cap; a game that long is scored as a draw


class Game:
    def __init__(self, deck0: list[int], deck1: list[int]):
        from cg.sim import lib

        self.lib = lib
        cards = list(deck0) + list(deck1)
        start = lib.BattleStart((ctypes.c_int * len(cards))(*cards))
        if not start.battlePtr:
            raise ValueError(f"engine rejected the decks (player {start.errorPlayer}, type {start.errorType})")
        self.ptr = start.battlePtr
        self.steps = 0
        self.obs = self._read()

    def _read(self) -> dict:
        return json.loads(self.lib.GetBattleData(self.ptr).json.decode())

    @property
    def player(self) -> int:
        """Index of the player who must choose now."""
        return self.obs["current"]["yourIndex"]

    @property
    def done(self) -> bool:
        return self.obs["current"]["result"] >= 0 or self.steps >= MAX_STEPS

    @property
    def winner(self) -> int:
        """0 or 1 for the winning player, 2 for a draw."""
        r = self.obs["current"]["result"]
        return r if r in (0, 1) else 2

    def step(self, picks: list[int]) -> dict:
        err = self.lib.Select(self.ptr, (ctypes.c_int * len(picks))(*picks), len(picks))
        if err:
            raise ValueError(f"engine rejected picks {picks} (error {err})")
        self.steps += 1
        self.obs = self._read()
        return self.obs

    def close(self) -> None:
        if self.ptr:
            self.lib.BattleFinish(self.ptr)
            self.ptr = None

Add a new game plugin `src/engine/games/twenty_nine.py` implementing `RuleSet` for 4-player 28 / 29 (South Indian point-trick partnership game) and register it as `"29"` and `"28"` in `src/engine/games/__init__.py`.

Exact rules to implement (no placeholders):
1. 32-card deck: ranks `("7", "8", "Q", "K", "10", "A", "9", "J")` across `("S", "H", "D", "C")`, 8 cards per player, teams `(0, 2)` vs `(1, 3)`.
2. Card strength rank order: `J (8) > 9 (7) > A (6) > 10 (5) > K (4) > Q (3) > 8 (2) > 7 (1)`.
3. Point values: `J=3, 9=2, A=1, 10=1, K=0, Q=0, 8=0, 7=0` (plus 1 point for winning the 8th/last trick, 29 total).
4. Follow-suit & Trump:
   - Players must follow the led suit if they hold any card of that suit.
   - Support hidden trump state (e.g., via `bids` / trump metadata on `GameState`): when void in the led suit, if trump is not yet revealed, allow `"REVEAL_TRUMP"` or playing any card; once revealed, trump beats non-trump.
5. `evaluate(state, seat)`: returns normalized team point share (`team_points / 29.0`) or `1.0` if the bidding team meets/exceeds their target bid (`16`–`28`).
6. `infer_voids(prev_state, move, next_state)`: marks `seat` void in `led_suit` whenever they play an off-suit card.

Output `src/engine/games/twenty_nine.py` first, then the updated `src/engine/games/__init__.py`.

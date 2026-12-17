"""Deterministic Pump.fun paper-trading bot (agent-fun/replay/v2).

Idea: pump.fun coins that are going anywhere show it in the tape first --
a rising real SOL reserve, buy flow that outweighs sell flow, and many
distinct buyers rather than one wallet painting the curve.  This bot buys
that confirmation (never the first print), sizes by the harness cap of 1%
of the real reserve, and leaves on a hard stop, a trailing stop that
tightens as the trade works, a flow reversal, or a time stop.  It also
paces itself so the guardrail of twenty round trips on twenty coins is
met early instead of being chased at the end of the window.

No network, no clock, no randomness: the same batches always produce the
same orders.
"""

import json
import sys
from collections import deque

SOL = 1_000_000_000
FEE_KEEP = 0.9875          # 95 bps protocol + 30 bps creator, both sides
TX_FEE = 105_000           # base + priority, lamports per order
MIN_ROUND_TRIP = 10_000_000
TARGET_ROUND_TRIPS = 20    # the guardrail itself; pacing past it dilutes

# Entry filters.  The reserve band is the main lesson of the dev replay:
# below ~12 SOL real reserve the 1% size cap makes trades too small to
# matter after fees, and above ~25 SOL the coin is usually late enough
# that momentum entries buy other people's exits.  In between, a short
# 800-slot tape with strong-but-not-vertical momentum was the setup that
# stayed positive across every quarter of the dev window.
MIN_REAL = 12 * SOL
MAX_REAL = 25 * SOL
MIN_TRADES = 25
WINDOW_SLOTS = 800         # flow/momentum lookback
MIN_BUY_SHARE = 0.62
MIN_MOMENTUM = 0.18
MAX_MOMENTUM = 0.50
MIN_UNIQUE_BUYERS = 8
MAX_STAKE = 800_000_000    # 0.8 SOL even when the cap allows more
MAX_ENTRIES_PER_MINT = 2
REENTRY_COOLDOWN = 6_000

# Exit rules (ratios are net sell value / cost, fees already deducted).
HARD_STOP = 0.88
TAKE_PROFIT = 1.55
TRAIL_ARM = 1.16
TIME_STOP_SLOTS = 2_000    # momentum that has not paid quickly is stale
MAX_HOLD_SLOTS = 22_000
STALE_SLOTS = 3_500


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class Coin:
    __slots__ = ("mint", "creator", "born_slot", "complete", "vq", "vt",
                 "real", "last_trade_slot", "trades", "prints", "entries",
                 "last_exit_slot")

    def __init__(self, mint, slot):
        self.mint = mint
        self.creator = None
        self.born_slot = slot
        self.complete = False
        self.vq = 0
        self.vt = 0
        self.real = 0
        self.last_trade_slot = slot
        self.trades = 0
        # (slot, is_buy, sol_lamports, user, price) for recent prints.
        self.prints = deque(maxlen=240)
        self.entries = 0
        self.last_exit_slot = -10**9

    @property
    def price(self):
        return self.vq / self.vt if self.vt else 0.0


class Position:
    __slots__ = ("mint", "entry_slot", "peak_ratio", "pacing")

    def __init__(self, mint, slot, pacing):
        self.mint = mint
        self.entry_slot = slot
        self.peak_ratio = 1.0
        self.pacing = pacing


class Bot:
    def __init__(self, hello):
        caps = hello.get("caps", {})
        self.max_positions = int(caps.get("max_open_positions", 5))
        self.max_orders = int(caps.get("max_orders_per_batch", 16))
        self.cap_bps = int(caps.get("max_order_bps_of_real_reserve", 100))
        fees = hello.get("fees", {})
        self.tx_fee = _int(fees.get("base_fee_lamports"), 5_000) + \
            _int(fees.get("priority_fee_lamports"), 100_000)
        self.cash = _int(hello.get("capital", {}).get("lamports"), 10 * SOL)
        self.coins = {}
        self.positions = {}       # mint -> Position (our bookkeeping)
        self.holdings = {}        # mint -> (tokens, cost) from account
        self.pending = {}         # client_id -> order dict
        self.round_trips = 0
        self.round_trip_mints = set()
        self.first_slot = None
        self.seq_orders = 0

    # -- state updates -------------------------------------------------
    def _coin(self, mint, slot):
        coin = self.coins.get(mint)
        if coin is None:
            coin = Coin(mint, slot)
            self.coins[mint] = coin
        return coin

    def _apply_fills(self, fills, slot):
        for fill in fills:
            order = self.pending.pop(fill.get("client_id"), None)
            if fill.get("status") != "filled":
                continue
            mint = fill.get("mint")
            if fill.get("side") == "buy":
                pacing = bool(order and order.get("_pacing"))
                self.positions[mint] = Position(mint, slot, pacing)
                coin = self.coins.get(mint)
                if coin is not None:
                    coin.entries += 1
            elif fill.get("side") == "sell":
                if mint in self.positions:
                    del self.positions[mint]
                    self.round_trips += 1
                    self.round_trip_mints.add(mint)
                    coin = self.coins.get(mint)
                    if coin is not None:
                        coin.last_exit_slot = slot

    def _apply_events(self, events):
        touched = []
        for e in events:
            mint = e.get("mint")
            if not mint:
                continue
            slot = _int(e.get("slot"))
            coin = self._coin(mint, slot)
            kind = e.get("event")
            if kind == "CreateEvent":
                coin.creator = e.get("creator") or e.get("user")
                coin.born_slot = slot
                coin.vq = _int(e.get("virtual_quote_reserves") or
                               e.get("virtual_sol_reserves"))
                coin.vt = _int(e.get("virtual_token_reserves"))
                coin.real = 0
            elif kind == "TradeEvent":
                coin.vq = _int(e.get("virtual_quote_reserves") or
                               e.get("virtual_sol_reserves"), coin.vq)
                coin.vt = _int(e.get("virtual_token_reserves"), coin.vt)
                coin.real = _int(e.get("real_quote_reserves") or
                                 e.get("real_sol_reserves"), coin.real)
                if coin.creator is None:
                    coin.creator = e.get("creator")
                coin.trades += 1
                coin.last_trade_slot = slot
                coin.prints.append((slot, bool(e.get("is_buy")),
                                    _int(e.get("sol_amount") or
                                         e.get("quote_amount")),
                                    e.get("user"), coin.price))
                touched.append(mint)
            elif kind == "CompleteEvent":
                coin.complete = True
        return touched

    def _apply_marks(self, marks):
        for m in marks:
            coin = self.coins.get(m.get("mint"))
            if coin is None:
                continue
            coin.vq = _int(m.get("virtual_quote_reserves"), coin.vq)
            coin.vt = _int(m.get("virtual_token_reserves"), coin.vt)
            coin.real = _int(m.get("real_quote_reserves"), coin.real)

    # -- helpers --------------------------------------------------------
    def _pending_mints(self, side):
        return {o["mint"] for o in self.pending.values() if o["side"] == side}

    def _free_cash(self):
        free = self.cash
        for o in self.pending.values():
            free -= self.tx_fee
            if o["side"] == "buy":
                free -= o["quote_lamports"]
        return free

    def _sell_value(self, coin, tokens):
        """Net lamports a sale of `tokens` would return at the curve now."""
        if not coin.vt or not tokens:
            return 0
        gross = coin.vq * tokens / (coin.vt + tokens)
        return gross * FEE_KEEP

    def _order(self, side, mint, amount, slippage, pacing=False):
        self.seq_orders += 1
        order = {"side": side, "client_id": "o%d" % self.seq_orders,
                 "mint": mint, "max_slippage_bps": slippage}
        if side == "buy":
            order["quote_lamports"] = str(int(amount))
        else:
            order["token_amount"] = str(int(amount))
        self.pending[order["client_id"]] = {
            "side": side, "mint": mint,
            "quote_lamports": int(amount) if side == "buy" else 0,
            "_pacing": pacing}
        return order

    # -- exits ----------------------------------------------------------
    def _exit_reason(self, coin, pos, slot, ratio):
        held = slot - pos.entry_slot
        if ratio <= HARD_STOP:
            return True
        if ratio >= TAKE_PROFIT:
            return True
        if pos.peak_ratio >= TRAIL_ARM:
            # Trail wider on small wins, tighter once the move is large.
            width = 0.90 if pos.peak_ratio < 1.35 else 0.93
            if ratio <= pos.peak_ratio * width:
                return True
        if pos.pacing and ratio >= 1.07:
            return True
        if held >= MAX_HOLD_SLOTS:
            return True
        if held >= TIME_STOP_SLOTS and ratio < 1.05:
            return True
        if slot - coin.last_trade_slot >= STALE_SLOTS and ratio < 1.0:
            return True
        # Flow reversal: heavy recent selling while we are not winning big.
        recent = [p for p in coin.prints if p[0] >= slot - 600]
        if len(recent) >= 8 and ratio < 1.10:
            buys = sum(p[2] for p in recent if p[1])
            sells = sum(p[2] for p in recent if not p[1])
            if sells > 2.2 * max(buys, 1) and sells > coin.real // 8:
                return True
        return False

    def _exits(self, slot):
        orders = []
        selling = self._pending_mints("sell")
        for mint in sorted(self.holdings):
            if mint in selling or len(orders) >= self.max_orders:
                continue
            coin = self.coins.get(mint)
            tokens, cost = self.holdings[mint]
            if coin is None or coin.complete or not tokens or not cost:
                continue
            pos = self.positions.get(mint)
            if pos is None:
                pos = Position(mint, slot, False)
                self.positions[mint] = pos
            ratio = self._sell_value(coin, tokens) / cost
            if ratio > pos.peak_ratio:
                pos.peak_ratio = ratio
            if self._exit_reason(coin, pos, slot, ratio):
                orders.append(self._order("sell", mint, tokens, 10_000))
        return orders

    # -- entries --------------------------------------------------------
    def _pacing_pressure(self, slot):
        """0 = relaxed, 1 = relax filters, 2 = take almost any liquid coin."""
        done = len(self.round_trip_mints) + len(self.positions)
        if done >= TARGET_ROUND_TRIPS or self.first_slot is None:
            return 0
        elapsed = slot - self.first_slot
        # A 6h window is roughly 55k-100k slots; want the guardrail done
        # well before either end of that range.
        if elapsed > 42_000 and done < TARGET_ROUND_TRIPS:
            return 2
        if elapsed > 22_000 and done < 14:
            return 1
        if elapsed > 10_000 and done < 7:
            return 1
        return 0

    def _score(self, coin, slot, pressure):
        """Return (score, stake) or None when the coin does not qualify."""
        if coin.complete or coin.entries >= MAX_ENTRIES_PER_MINT:
            return None
        if slot - coin.last_exit_slot < REENTRY_COOLDOWN:
            return None
        min_real = MIN_REAL if pressure == 0 else SOL
        if not (min_real <= coin.real <= MAX_REAL):
            return None
        if coin.trades < (MIN_TRADES if pressure == 0 else 12):
            return None
        cap = coin.real * self.cap_bps // 10_000
        if cap < MIN_ROUND_TRIP + MIN_ROUND_TRIP // 5:
            return None
        recent = [p for p in coin.prints if p[0] >= slot - WINDOW_SLOTS]
        if len(recent) < 10:
            return None
        buy_sol = sum(p[2] for p in recent if p[1])
        sell_sol = sum(p[2] for p in recent if not p[1])
        total = buy_sol + sell_sol
        if total <= 0:
            return None
        buy_share = buy_sol / total
        buyers = {p[3] for p in recent if p[1] and p[3]}
        first_price = next((p[4] for p in recent if p[4] > 0), 0.0)
        momentum = (coin.price / first_price - 1.0) if first_price else 0.0
        biggest_sell = max((p[2] for p in recent if not p[1]), default=0)
        creator_sold = any((not p[1]) and coin.creator and
                           p[3] == coin.creator for p in recent)
        if pressure == 0:
            if buy_share < MIN_BUY_SHARE or len(buyers) < MIN_UNIQUE_BUYERS:
                return None
            if not (MIN_MOMENTUM <= momentum <= MAX_MOMENTUM):
                return None
            if biggest_sell > coin.real * 0.30 or creator_sold:
                return None
        elif pressure == 1:
            if buy_share < 0.55 or len(buyers) < 5 or momentum < 0.0:
                return None
            if creator_sold:
                return None
        else:
            if buy_share < 0.50 or momentum < -0.05:
                return None
        # Prefer strong flow, broad participation, and a reserve large
        # enough that the 1% cap makes the trade worth its fees.
        score = (buy_share * 2.0 + min(momentum, 0.5)
                 + min(len(buyers), 30) / 60.0
                 + min(coin.real / SOL, 40.0) / 80.0)
        stake = min(cap, MAX_STAKE)
        if pressure > 0:
            stake = min(stake, 250_000_000)
        return score, stake

    def _entries(self, touched, slot, orders):
        committed = set(self.holdings) | self._pending_mints("buy")
        slots_free = self.max_positions - len(committed)
        if slots_free <= 0:
            return orders
        pressure = self._pacing_pressure(slot)
        candidates = []
        seen = set()
        for mint in touched:
            if mint in seen or mint in committed:
                continue
            seen.add(mint)
            coin = self.coins.get(mint)
            if coin is None:
                continue
            scored = self._score(coin, slot, pressure)
            if scored is not None:
                candidates.append((scored[0], mint, scored[1]))
        candidates.sort(key=lambda c: (-c[0], c[1]))
        free = self._free_cash()
        for _score, mint, stake in candidates:
            if slots_free <= 0 or len(orders) >= self.max_orders:
                break
            if free < stake + self.tx_fee:
                continue
            orders.append(self._order("buy", mint, stake, 2_500,
                                      pacing=pressure > 0))
            free -= stake + self.tx_fee
            slots_free -= 1
        return orders

    # -- protocol -------------------------------------------------------
    def on_batch(self, batch):
        slot = _int(batch.get("slot"))
        if self.first_slot is None:
            self.first_slot = slot
        self._apply_fills(batch.get("fills", []), slot)
        account = batch.get("account", {})
        self.cash = _int(account.get("cash_lamports"), self.cash)
        self.holdings = {}
        for p in account.get("positions", []):
            tokens = _int(p.get("token_amount"))
            if tokens > 0:
                self.holdings[p["mint"]] = (tokens,
                                            _int(p.get("cost_lamports")))
        # Positions the harness closed (completion/flatten) leave our book.
        for mint in list(self.positions):
            if mint not in self.holdings and \
                    mint not in self._pending_mints("buy"):
                del self.positions[mint]
        self._apply_marks(batch.get("marks", []))
        touched = self._apply_events(batch.get("events", []))
        orders = self._exits(slot)
        orders = self._entries(touched, slot, orders)
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            out.write(json.dumps({"type": "reply", "seq": msg.get("seq"),
                                  "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()

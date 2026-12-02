"""Realistic A-share (CN) and Hong Kong (HK) transaction cost and slippage models."""

from __future__ import annotations

from dataclasses import dataclass

from quantlab.config import CostConfig
from quantlab.data.symbols import MarketCode, get_symbol_info


@dataclass(frozen=True)
class MarketCostSchedule:
    """Fee and tax rates for one market."""

    market: MarketCode
    commission_rate: float
    min_commission: float
    stamp_duty_buy: float
    stamp_duty_sell: float
    transfer_fee_rate: float
    slippage_bps: float
    cost_multiplier: float = 1.0

    def slippage_rate(self) -> float:
        return (self.slippage_bps / 10_000.0) * self.cost_multiplier

    def effective_price(self, raw_exec_price: float, side: str) -> float:
        """Apply adverse market impact / slippage to execution price."""
        slip = self.slippage_rate()
        if side == "buy":
            return raw_exec_price * (1.0 + slip)
        return raw_exec_price * (1.0 - slip)

    def calculate_fees(self, gross_notional: float, side: str) -> dict[str, float]:
        """Compute itemized commission, stamp duty, transfer/levy fees for a trade."""
        gross = abs(float(gross_notional))
        if gross <= 0.0 or self.cost_multiplier == 0.0:
            return {"commission": 0.0, "stamp_duty": 0.0, "transfer_fee": 0.0, "total_fee": 0.0}

        m = self.cost_multiplier
        comm = max(gross * self.commission_rate, self.min_commission) * m
        stamp_rate = self.stamp_duty_buy if side == "buy" else self.stamp_duty_sell
        stamp = gross * stamp_rate * m
        transfer = gross * self.transfer_fee_rate * m
        return {
            "commission": comm,
            "stamp_duty": stamp,
            "transfer_fee": transfer,
            "total_fee": comm + stamp + transfer,
        }

    def approximate_one_way_rate(self) -> float:
        """Average one-way friction rate (used by VectorBT fast sweep mode)."""
        avg_stamp = 0.5 * (self.stamp_duty_buy + self.stamp_duty_sell)
        return (self.commission_rate + avg_stamp + self.transfer_fee_rate) * self.cost_multiplier


# Default schedules reflecting post-2023 A-share & HK regulatory rates:
# - CN A-share: 0.025% commission (min 5 CNY), 0.05% sell-only stamp duty, 0.001% transfer fee
# - HK equities: 0.03% commission (min 3 HKD), 0.10% stamp duty each side, 0.0085% SFC/HKEX levies
CN_DEFAULT_COSTS = MarketCostSchedule(
    market="CN",
    commission_rate=0.00025,
    min_commission=5.0,
    stamp_duty_buy=0.0,
    stamp_duty_sell=0.0005,
    transfer_fee_rate=0.00001,
    slippage_bps=5.0,
)

HK_DEFAULT_COSTS = MarketCostSchedule(
    market="HK",
    commission_rate=0.0003,
    min_commission=3.0,
    stamp_duty_buy=0.0010,
    stamp_duty_sell=0.0010,
    transfer_fee_rate=0.000085,
    slippage_bps=5.0,
)


def resolve_cost_schedule(symbol: str, config: CostConfig) -> MarketCostSchedule:
    """Resolve the MarketCostSchedule for a given symbol and CostConfig."""
    if config.market == "AUTO":
        market = get_symbol_info(symbol).market
    elif config.market in ("CN", "HK"):
        market = config.market
    else:
        market = get_symbol_info(symbol).market

    base = CN_DEFAULT_COSTS if market == "CN" else HK_DEFAULT_COSTS
    return MarketCostSchedule(
        market=market,
        commission_rate=config.commission_rate if config.commission_rate is not None else base.commission_rate,
        min_commission=config.min_commission if config.min_commission is not None else base.min_commission,
        stamp_duty_buy=config.stamp_duty_buy if config.stamp_duty_buy is not None else base.stamp_duty_buy,
        stamp_duty_sell=config.stamp_duty_sell if config.stamp_duty_sell is not None else base.stamp_duty_sell,
        transfer_fee_rate=(
            config.transfer_fee_rate if config.transfer_fee_rate is not None else base.transfer_fee_rate
        ),
        slippage_bps=config.slippage_bps,
        cost_multiplier=config.cost_multiplier,
    )

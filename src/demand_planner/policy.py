"""Newsvendor-style stock targets and a single-period cost simulation.

Costs are assumptions in abstract cost units, not measured business costs.
There is no carry-over stock, lead time or shelf life in this simulation:
every day starts from the stock target and leftover units are simply charged
the overstock cost.
"""
from __future__ import annotations

import math

import numpy as np


def critical_ratio(shortage_cost: float, overstock_cost: float) -> float:
    """Target service quantile Cu / (Cu + Co)."""
    if shortage_cost <= 0 or overstock_cost <= 0:
        raise ValueError("costs must be positive")
    return shortage_cost / (shortage_cost + overstock_cost)


def stock_target(quantile_forecast: float) -> int:
    """Whole units, never negative."""
    return max(0, int(math.ceil(quantile_forecast - 1e-9)))


def order_quantity(target: int, on_hand: float) -> int:
    return max(0, int(math.ceil(target - on_hand - 1e-9)))


def simulate_cost(demand, target, shortage_cost: float, overstock_cost: float) -> dict:
    """Cost of meeting ``demand`` from ``target`` units, day by day, independently."""
    demand, target = np.asarray(demand, float), np.asarray(target, float)
    short = np.clip(demand - target, 0, None)
    over = np.clip(target - demand, 0, None)
    total_demand = demand.sum()
    return {
        "total_cost": float(shortage_cost * short.sum() + overstock_cost * over.sum()),
        "shortage_units": float(short.sum()),
        "overstock_units": float(over.sum()),
        "fill_rate": float(1 - short.sum() / total_demand) if total_demand > 0 else float("nan"),
        "stockout_day_rate": float((short > 0).mean()),
        "n": int(len(demand)),
    }

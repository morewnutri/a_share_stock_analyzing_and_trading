"""独立的移动筹码近似，不影响任何模型入选或次序。"""
import math
import numpy as np
import pandas as pd
from .models import safe_float

CHIP_DECAY_COEFF = 1.0
CHIP_MAX_BARS = 1200
CHIP_MIN_VALID_DAYS = 60
CHIP_MIN_COVERAGE_PCT = 70.0       # 只用于标记chip_valid/置信度，不参与硬筛选
CHIP_PEAK_BAND_PCT = 0.03

CHIP_TARGET_PRICE_STEP = 0.01
CHIP_MAX_GRID_BINS = 1600

def _empty_chip_result(source="none"):
    return {
        "chip_valid": 0,
        "chip_confidence": "none",
        "chip_source": source,
        "chip_price_basis": "unknown",
        "chip_center_source": "none",
        "chip_turnover_source": "none",
        "chip_coverage_pct": np.nan,
        "chip_grid_step": np.nan,
        "chip_grid_bins": 0,
        "chip_peak_price": np.nan,
        "chip_peak_distance_pct": np.nan,
        "chip_peak_band_share_pct": np.nan,
        "chip_cost5": np.nan,
        "chip_cost15": np.nan,
        "chip_cost50": np.nan,
        "chip_avg_cost": np.nan,              # 同花顺公开公式常把COST(50)显示为“平均成本”
        "chip_weighted_mean_cost": np.nan,    # 真正的加权算术均值，单独保留，避免概念混淆
        "chip_cost85": np.nan,
        "chip_cost95": np.nan,
        "chip_cost70_low": np.nan,
        "chip_cost70_high": np.nan,
        "chip_cost90_low": np.nan,
        "chip_cost90_high": np.nan,
        "chip_concentration70_pct": np.nan,
        "chip_concentration90_pct": np.nan,
        "chip_profit_ratio_pct": np.nan,
        "chip_upper_overhang_pct": np.nan,
        "chip_cost50_distance_pct": np.nan,
        "chip_valid_turnover_days": 0,
    }


def _cost_quantile(prices: np.ndarray, weights: np.ndarray, q: float) -> float:
    """用累计分布线性插值求COST(q)，比直接取网格下标更稳定。"""
    if len(prices) == 0 or len(weights) == 0 or weights.sum() <= 0:
        return np.nan
    w = np.asarray(weights, dtype=float)
    p = np.asarray(prices, dtype=float)
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0:
        return np.nan
    cdf = np.cumsum(w) / total
    q = float(np.clip(q, 0.0, 1.0))
    # 在0处补一个端点，避免最低网格权重较大时插值不稳定
    xp = np.concatenate(([0.0], cdf))
    fp = np.concatenate(([p[0]], p))
    return float(np.interp(q, xp, fp))


def _build_chip_price_grid(price_min: float, price_max: float):
    """尽量按0.01元报价档位建网格；跨度太大时自动放宽到可控bin数。"""
    if not (np.isfinite(price_min) and np.isfinite(price_max)) or price_max <= price_min:
        return np.array([], dtype=float), np.nan
    span = price_max - price_min
    raw_step = max(CHIP_TARGET_PRICE_STEP, span / max(CHIP_MAX_GRID_BINS - 2, 1))
    # A股价格通常到分；向上取整到0.01的整数倍，保证网格可解释、可复核
    step = math.ceil(raw_step / CHIP_TARGET_PRICE_STEP) * CHIP_TARGET_PRICE_STEP
    step = max(step, CHIP_TARGET_PRICE_STEP)
    lo = math.floor(price_min / step) * step
    hi = math.ceil(price_max / step) * step
    grid = np.arange(lo, hi + step * 0.5, step, dtype=float)
    if grid.size > CHIP_MAX_GRID_BINS + 5:
        grid = np.linspace(lo, hi, CHIP_MAX_GRID_BINS)
        step = float(grid[1] - grid[0]) if grid.size > 1 else np.nan
    return grid, float(step)


def _daily_triangle_distribution(price_grid: np.ndarray, low: float, center: float, high: float) -> np.ndarray:
    """把当日新增换手筹码按 low-center-high 三角形分布到价格网格。"""
    w = np.zeros_like(price_grid, dtype=float)
    if not (np.isfinite(low) and np.isfinite(center) and np.isfinite(high)) or low <= 0 or high <= 0:
        return w
    if high < low:
        low, high = high, low
    center = float(np.clip(center, low, high))
    if high - low < 1e-12:
        idx = int(np.argmin(np.abs(price_grid - center)))
        w[idx] = 1.0
        return w

    mask = (price_grid >= low) & (price_grid <= high)
    x = price_grid[mask]
    if x.size == 0:
        idx = int(np.argmin(np.abs(price_grid - center)))
        w[idx] = 1.0
        return w

    eps = max((high - low) * 1e-9, 1e-12)
    left_den = max(center - low, eps)
    right_den = max(high - center, eps)
    local = np.where(x <= center, (x - low) / left_den, (high - x) / right_den)
    local = np.clip(local, 0.0, None)
    if local.sum() <= 0:
        local[:] = 1.0
    local /= local.sum()
    w[mask] = local
    return w


def _chip_confidence(valid_days: int, coverage: float, turnover_source: str, price_basis: str) -> str:
    if valid_days >= 120 and coverage >= 95 and turnover_source == "baostock" and price_basis == "forward_adjusted":
        return "high"
    if valid_days >= CHIP_MIN_VALID_DAYS and coverage >= 80:
        return "medium"
    if valid_days >= CHIP_MIN_VALID_DAYS and coverage >= CHIP_MIN_COVERAGE_PCT:
        return "low"
    return "insufficient"


def calc_moving_chip_profile(
    chip_hist: pd.DataFrame,
    chip_source: str = "unknown",
    turnover_source: str = "unknown",
    price_basis: str = "unknown",
) -> dict:
    """
    CYQ/COST近似：
        今日筹码 = 昨日筹码 * (1 - 换手率) + 今日价格分布 * 换手率

    与同花顺截图对齐的关键修正：
    1) 筹码价格坐标使用前复权OHLC；
    2) 用四价均值近似三角形中心；
    3) 第一个有效交易日作为初始100%筹码，再按后续真实换手逐日迁移；
    4) COST分位点改用CDF插值；
    5) 集中度采用 (上限-下限)/(上限+下限)*100，而不是除以中点；
    6) “平均成本”按COST(50)口径输出，同时另列真正的加权均值。

    exact同花顺私有算法并未公开，因此这里只做可复核近似，不宣称完全复制。
    """
    result = _empty_chip_result(chip_source)
    result["chip_price_basis"] = price_basis
    if chip_hist is None or chip_hist.empty:
        return result

    df = chip_hist.copy().sort_values("date").tail(CHIP_MAX_BARS).reset_index(drop=True)
    required = ["open", "high", "low", "close", "volume", "turnover"]
    if any(c not in df.columns for c in required):
        return result

    for c in ["open", "high", "low", "close", "volume", "turnover", "amount", "chip_center"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[(df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0) & (df["volume"] >= 0)].copy()
    valid_turn = df["turnover"].notna() & (df["turnover"] >= 0)
    valid_days = int(valid_turn.sum())
    if not valid_turn.all():
        result.update(chip_valid_turnover_days=valid_days, chip_turnover_source=turnover_source, chip_confidence="incomplete")
        return result
    result["chip_valid_turnover_days"] = valid_days
    result["chip_turnover_source"] = turnover_source
    if "chip_center_source" in df.columns and not df["chip_center_source"].dropna().empty:
        result["chip_center_source"] = str(df["chip_center_source"].mode().iloc[0])

    if valid_days < CHIP_MIN_VALID_DAYS:
        result["chip_confidence"] = "insufficient"
        return result

    price_min = float(df["low"].min())
    price_max = float(df["high"].max())
    grid, grid_step = _build_chip_price_grid(price_min, price_max)
    if grid.size < 2:
        return result
    result["chip_grid_step"] = grid_step
    result["chip_grid_bins"] = int(grid.size)

    chips = np.zeros_like(grid, dtype=float)
    unseen = 1.0
    seeded = False

    for _, row in df.iterrows():
        t_pct = safe_float(row.get("turnover"))
        if not (pd.notna(t_pct) and t_pct >= 0):
            continue
        t = float(np.clip((t_pct / 100.0) * CHIP_DECAY_COEFF, 0.0, 1.0))
        if t <= 0:
            continue

        low = safe_float(row.get("low"))
        high = safe_float(row.get("high"))
        close = safe_float(row.get("close"))
        open_ = safe_float(row.get("open"))
        center = safe_float(row.get("chip_center"))
        if not (pd.notna(center) and pd.notna(low) and pd.notna(high) and low * 0.995 <= center <= high * 1.005):
            vals = [x for x in [open_, high, low, close] if pd.notna(x) and x > 0]
            center = float(np.mean(vals)) if vals else close
        center = float(np.clip(center, low, high))

        today = _daily_triangle_distribution(grid, float(low), center, float(high))

        # 对齐常见COST/CYQ有限历史实现：第一个有效交易日作为初始100%筹码分布。
        # 之后再按真实换手率逐日迁移。coverage仍按真实换手率独立计算，
        # 因而低覆盖股票会被标记低置信度，但不会因为归一化方式扭曲后续分布。
        if not seeded:
            chips = today.copy()
            seeded = True
        else:
            chips *= (1.0 - t)
            chips += today * t
        unseen *= (1.0 - t)

    observed_mass = float(chips.sum())
    coverage = float((1.0 - unseen) * 100.0)
    result["chip_coverage_pct"] = coverage
    if observed_mass <= 0:
        return result

    chips /= observed_mass
    current_close = safe_float(df.iloc[-1].get("close"))

    peak_idx = int(np.argmax(chips))
    peak_price = float(grid[peak_idx])
    peak_band_low = peak_price * (1.0 - CHIP_PEAK_BAND_PCT)
    peak_band_high = peak_price * (1.0 + CHIP_PEAK_BAND_PCT)
    peak_band_share = float(chips[(grid >= peak_band_low) & (grid <= peak_band_high)].sum() * 100.0)

    c5 = _cost_quantile(grid, chips, 0.05)
    c15 = _cost_quantile(grid, chips, 0.15)
    c50 = _cost_quantile(grid, chips, 0.50)
    c85 = _cost_quantile(grid, chips, 0.85)
    c95 = _cost_quantile(grid, chips, 0.95)

    # 同花顺截图口径：以“上下限之和”为分母；旧版除以中点导致结果精确放大2倍。
    conc70 = ((c85 - c15) / (c85 + c15) * 100.0) if pd.notna(c15) and pd.notna(c85) and (c15 + c85) > 0 else np.nan
    conc90 = ((c95 - c5) / (c95 + c5) * 100.0) if pd.notna(c5) and pd.notna(c95) and (c5 + c95) > 0 else np.nan
    profit_ratio = float(chips[grid <= current_close].sum() * 100.0) if pd.notna(current_close) else np.nan
    weighted_mean_cost = float(np.sum(grid * chips))

    confidence = _chip_confidence(valid_days, coverage, turnover_source, price_basis)
    chip_valid = int(valid_days >= CHIP_MIN_VALID_DAYS and coverage >= CHIP_MIN_COVERAGE_PCT)

    result.update({
        "chip_valid": chip_valid,
        "chip_confidence": confidence,
        "chip_source": chip_source,
        "chip_price_basis": price_basis,
        "chip_turnover_source": turnover_source,
        "chip_peak_price": peak_price,
        "chip_peak_distance_pct": (current_close / peak_price - 1.0) * 100.0 if peak_price > 0 else np.nan,
        "chip_peak_band_share_pct": peak_band_share,
        "chip_cost5": c5,
        "chip_cost15": c15,
        "chip_cost50": c50,
        "chip_avg_cost": c50,
        "chip_weighted_mean_cost": weighted_mean_cost,
        "chip_cost85": c85,
        "chip_cost95": c95,
        "chip_cost70_low": c15,
        "chip_cost70_high": c85,
        "chip_cost90_low": c5,
        "chip_cost90_high": c95,
        "chip_concentration70_pct": conc70,
        "chip_concentration90_pct": conc90,
        "chip_profit_ratio_pct": profit_ratio,
        "chip_upper_overhang_pct": 100.0 - profit_ratio if pd.notna(profit_ratio) else np.nan,
        "chip_cost50_distance_pct": (current_close / c50 - 1.0) * 100.0 if pd.notna(c50) and c50 > 0 else np.nan,
    })

    return result

"""
Club concentration as a PRICE, not a prohibition.

FPL allows three players from one club. A manager may want fewer -- the whole
squad is exposed to one team sheet, one injury outbreak, one bad afternoon --
but "never three" is a blunt instrument: it refuses a transfer worth four
points to avoid a risk worth a fraction of one.

S64 measured what the risk actually is. Two players at the SAME club are
POSITIVELY correlated (+0.417 for two defenders sharing a clean sheet,
+0.086 attacker-defender), so concentration raises variance rather than
lowering expected points. On a GW9 2026-27 squad the whole covariance
structure moved the standard deviation by 0.62 points on a ~50-point week.
It is real and it is small.

So this is a soft constraint: `weight` points subtracted per player beyond
`cap` at any one club, letting the optimiser WEIGH concentration against
return instead of forbidding it.

    weight = 0.0   OFF, and the default -- behaviour is unchanged
    weight = 1.5   a third player must be worth 1.5 more than the alternative
    weight = 99    effectively a hard cap

WHY A PRICE. At GW9 2026-27 a max-2 squad cost 0.00 against the max-3
optimum, so the rule was free and was taken. By GW12, after a transfer had
already broken it, RESTORING max-2 cost 2.81 xp over four gameweeks -- and
the single week it was restored, it cost 6 realised points. A binary rule
cannot express "free is worth taking, 2.81 is worth discussing"; a price can.
"""
from __future__ import annotations

import collections
from typing import Iterable

DEFAULT_CAP = 2


def excess(teams: Iterable[str], cap: int = DEFAULT_CAP) -> int:
    """How many squad places sit beyond `cap` at any one club."""
    if cap < 0:
        raise ValueError(f"cap must be >= 0, got {cap}")
    counts = collections.Counter(t for t in teams if t is not None)
    return int(sum(max(0, n - cap) for n in counts.values()))


def penalty(teams: Iterable[str], cap: int = DEFAULT_CAP,
            weight: float = 0.0) -> float:
    """Points to subtract for concentration. Zero weight is zero penalty."""
    if weight == 0.0:
        return 0.0
    return float(weight) * excess(teams, cap)


CLEAN_SHEET_POSITIONS = ("GK", "DEF")


def shared_clean_sheet(players) -> list:
    """
    Held players at the SAME club who are paid by the SAME clean sheet.

    `excess` and `describe` count heads, and a head-count cannot see this: a
    goalkeeper and a defender at one club are two players, legal under any cap
    of two, and still ONE coin flip deciding 8 points. S64 measured that pair
    at +0.417, the largest correlation in the table and the only cell where a
    single event pays twice.

    On the GW18 2026-27 squad, Trafford and Muharemovic contributed +6.64 of a
    +12.06 total covariance -- more than half, from one pair that both club
    counters reported as fine.

    `players` is an iterable of (name, team, position). Midfielders are left
    out: a clean sheet pays them 1 point, not 4, and the pair this exists to
    surface is the 4-point one.
    """
    by = collections.defaultdict(list)
    for name, team, pos in players:
        if team is not None and pos in CLEAN_SHEET_POSITIONS:
            by[team].append(name)
    return sorted((t, sorted(n)) for t, n in by.items() if len(n) > 1)


def describe(teams: Iterable[str], cap: int = DEFAULT_CAP) -> str:
    """A one-line summary for output, e.g. 'BOUx3, LEEx3 (2 beyond a cap of 2)'."""
    counts = collections.Counter(t for t in teams if t is not None)
    over = sorted((t, n) for t, n in counts.items() if n > cap)
    if not over:
        return f"none beyond {cap}"
    return (", ".join(f"{t}x{n}" for t, n in over)
            + f" ({excess(teams, cap)} beyond a cap of {cap})")

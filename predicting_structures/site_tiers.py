"""
Confidence tiers for a compound's elements, from how often each element sits at the same
position (role A-E) in the known compounds.

  tier 1  every position's element is the sole occupant of that position in at least
          min_count known compounds
  tier 2  at most one position's element never occupies that position in a known compound,
          and its Mendeleev number lies inside the range of the elements that do; every other
          position's element occupies it at least once
  None    anything else

Only single-element (ordered) positions of known compounds are counted. A mixed position of
a compound being tiered is judged by its majority element.
"""
from collections import Counter

ROLES = ["A", "B", "C", "D", "E"]


def _parse(site):
    if not isinstance(site, str) or not site:
        return []
    if ":" not in site:
        return [(site, 1.0)]
    return [(s, float(f)) for s, f in (p.split(":") for p in site.split(","))]


def majority_element(site):
    pairs = _parse(site)
    return max(pairs, key=lambda p: p[1])[0] if pairs else None


def site_counts(known, mnum):
    """({role: Counter(element -> n compounds)}, {role: (min, max) Mendeleev number}) from the
    single-element positions of the rows of `known` (role_A..role_E columns)."""
    counts = {}
    for r in ROLES:
        col = known[f"role_{r}"].dropna().astype(str)
        counts[r] = Counter(v for v in col if v and ":" not in v)
    ranges = {r: (min(map(mnum, c)), max(map(mnum, c))) if c else None for r, c in counts.items()}
    return counts, ranges


def tier(role_map, counts, ranges, mnum, min_count=2):
    """(tier, unseen) for {role: element}; unseen is "C:Sn" for the tier-2 position, else ""."""
    unseen = [(r, el) for r, el in role_map.items() if el and counts[r][el] == 0]
    if not unseen:
        if all(counts[r][el] >= min_count for r, el in role_map.items() if el):
            return 1, ""
        return 2, ""
    if len(unseen) == 1:
        r, el = unseen[0]
        if ranges[r] is not None and ranges[r][0] <= mnum(el) <= ranges[r][1]:
            return 2, f"{r}:{el}"
    return None, ""

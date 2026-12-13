"""Split a G-Refer prompt into evidence units and rebuild it after an intervention.

A G-Refer prompt (code/translation.py in the G-Refer repo) has the form

    <header: instruction, target title/profile, target user profile>\n###
    For the user-item pair, here are some related users and items: Users: u1, u2 Items: i1, i2
    \n### For the given user-item pair, here are several related paths ...: 1. <path> 2. <path>
    \n### Explanation:

Pairs removed by knowledge pruning have no retrieved block at all.
Evidence units are the retrieved users (U1, U2), items (I1, I2) and paths (P1, P2);
the header (target item and user profiles) is fixed context, not evidence.

`serialize(parse(p)) == p` is checked for every parse, so an accepted parse always
rebuilds the exact original prompt.

Usage (self-test on released or generated predictions):
    python evidence.py path/to/yelp_pred.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field, replace

DENSE = "For the user-item pair, here are some related users and items: Users: "
ITEMS = " Items: "
SEP = " \n### "
PATHS = ("For the given user-item pair, here are several related paths connecting "
         "users and items through their interactions:")
END = "\n### Explanation:"
K = 2  # G-Refer keeps the top-2 users, items and paths (--k 2)

_PROFILE_SPLIT = re.compile(r"(?<=\.), (?=[A-Z])")
_USER_SPLIT = re.compile(r", (?=(?:This|The) user)")
_PATH_SPLIT = re.compile(r" (?=\d+\. User \(Profile:)")
_PATH_NUM = re.compile(r"^(\d+)\. ")


class ParseError(ValueError):
    pass


@dataclass
class GPrompt:
    header: str                      # ends with "\n### "
    users: list[str] = field(default_factory=list)
    items: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    has_context: bool = True

    def units(self) -> dict[str, str]:
        """Evidence units keyed U1, U2, I1, I2, P1, P2."""
        out = {}
        for prefix, texts in (("U", self.users), ("I", self.items), ("P", self.paths)):
            for n, t in enumerate(texts, 1):
                out[f"{prefix}{n}"] = t
        return out

    def target_title(self) -> str:
        m = re.search(r"(?:Business|Book) title: (.*?)\. (?:Business|Book) profile:", self.header)
        return m.group(1) if m else ""


def _split_profiles(s: str, is_user: bool) -> list[str]:
    if s == "":
        return []
    parts = _PROFILE_SPLIT.split(s)
    if len(parts) == 1 and is_user:
        parts = _USER_SPLIT.split(s)
    if len(parts) > K:
        raise ParseError(f"ambiguous split into {len(parts)} profiles")
    return parts


def parse(prompt: str) -> GPrompt:
    if not prompt.endswith(END):
        raise ParseError("prompt does not end with the explanation marker")
    body = prompt[: -len(END)]
    if DENSE not in body:
        if not body.endswith("\n### "):
            raise ParseError("unexpected no-context layout")
        p = GPrompt(header=body, has_context=False)
    else:
        header, rest = body.split(DENSE, 1)
        if SEP + PATHS not in rest:
            raise ParseError("retrieved block has no path section")
        dense, path_block = rest.split(SEP + PATHS, 1)
        if ITEMS not in dense:
            raise ParseError("no Items section")
        users_s, items_s = dense.split(ITEMS, 1)
        paths = []
        path_block = path_block[1:] if path_block.startswith(" ") else path_block
        if path_block:
            for n, chunk in enumerate(_PATH_SPLIT.split(path_block), 1):
                m = _PATH_NUM.match(chunk)
                if not m or int(m.group(1)) != n:
                    raise ParseError("path numbering broken")
                paths.append(chunk[m.end():])
        p = GPrompt(header=header,
                    users=_split_profiles(users_s, is_user=True),
                    items=_split_profiles(items_s, is_user=False),
                    paths=paths)
    if serialize(p) != prompt:
        raise ParseError("round trip failed")
    return p


def serialize(p: GPrompt) -> str:
    """Rebuild the prompt with G-Refer's own templates (the function S in the paper)."""
    if not p.has_context:
        return p.header + END
    paths = " ".join(f"{n}. {t}" for n, t in enumerate(p.paths, 1))
    return (p.header + DENSE + ", ".join(p.users) + ITEMS + ", ".join(p.items)
            + SEP + PATHS + " " + paths + END)


def intervene(p: GPrompt, remove: set[str] | None = None, keep: set[str] | None = None) -> GPrompt:
    """Remove units (necessity, control) or keep only some units (sufficiency).

    Unit ids follow GPrompt.units(). Remaining units are renumbered, as S would do.
    If no unit is left, the prompt takes the no-context layout G-Refer already uses
    for pruned pairs, so the model only sees inputs from its training distribution.
    """
    if (remove is None) == (keep is None):
        raise ValueError("pass exactly one of remove / keep")
    ids = p.units().keys()
    unknown = (remove or keep) - set(ids)
    if unknown:
        raise ValueError(f"unknown unit ids: {sorted(unknown)}")
    stays = (lambda u: u not in remove) if remove is not None else (lambda u: u in keep)

    def pick(prefix, texts):
        return [t for n, t in enumerate(texts, 1) if stays(f"{prefix}{n}")]

    q = replace(p, users=pick("U", p.users), items=pick("I", p.items), paths=pick("P", p.paths))
    if not (q.users or q.items or q.paths):
        q = replace(q, has_context=False)
    return q


def load_rows(path: str):
    """Yield (row_id, prompt, explanation, row) from G-Refer's or our own jsonl format."""
    with open(path) as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if "source_data" in r:            # G-Refer gen_datas.jsonl / released predictions
                prompt = r["source_data"]["prompt"]
                expl = r["output_str"]
                rid = r.get("index", n)
            else:                              # our generate.py output
                prompt = r["prompt"]
                expl = r.get("explanation", "")
                rid = r.get("id", n)
            expl = expl.split("### ", 1)[1] if "### " in expl else expl
            yield rid, prompt, expl.strip(), r


if __name__ == "__main__":
    stats, n_units = Counter(), Counter()
    for _, prompt, _, _ in load_rows(sys.argv[1]):
        try:
            p = parse(prompt)
        except ParseError as e:
            stats[f"fail: {e}"] += 1
            continue
        if not p.has_context:
            stats["ok, pruned (no context)"] += 1
        elif not p.units():
            stats["ok, empty retrieved block"] += 1
        else:
            stats["ok, with evidence units"] += 1
            n_units[len(p.units())] += 1
            # interventions must also round-trip
            first = next(iter(p.units()))
            assert parse(serialize(intervene(p, remove={first}))) is not None
            assert parse(serialize(intervene(p, keep={first}))) is not None
    for k, v in sorted(stats.items()):
        print(f"{k:35s} {v}")
    print("units per prompt:", dict(sorted(n_units.items())))

"""General decision model (random utility / logit) over a person and an item.

  score = constant
        + persona effects            who you are (same rule for everyone)
        + item effects               what is offered
        + numeric item effects       e.g. star rating, scaled by a persona trait
        + interest match             item genre vs the person's interests
        + persona x item interactions
        + price term                 log(price / reference) x price sensitivity
        + context                    time of day ...
        + personal taste             drawn once per person per decision, kept
  P(buy) = sigmoid(score / temperature)
"""
from __future__ import annotations

import math
from pathlib import Path

from .catalog import ConfigError, load_yaml


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class ItemType:
    def __init__(self, path: Path):
        cfg = load_yaml(path)
        self.name = cfg["item_type"]
        self.traits = cfg["traits"]

    def make(self, *overrides: dict) -> dict:
        item = {k: t["default"] for k, t in self.traits.items()}
        for ov in overrides:
            for k, v in (ov or {}).items():
                if k not in self.traits:
                    raise ConfigError(f"{self.name}: unknown item trait '{k}' (see config/items/{self.name}.yaml)")
                t = self.traits[k]
                if t.get("numeric"):
                    v = float(v)
                    if not (t.get("min", -1e18) <= v <= t.get("max", 1e18)):
                        raise ConfigError(f"{self.name}.{k}={v} outside [{t.get('min')}, {t.get('max')}]")
                elif str(v) not in [str(x) for x in t["values"]]:
                    raise ConfigError(f"{self.name}.{k}={v!r} not one of {t['values']}")
                else:
                    v = str(v)
                item[k] = v
        return item


class Decision:
    def __init__(self, name: str, spec: dict, schema=None, item_type: ItemType | None = None):
        self.name, self.sp, self.item_type = name, spec, item_type
        if "constant" not in spec or "price" not in spec:
            raise ConfigError(f"decision {name}: needs 'constant' and 'price'")
        if schema is not None:
            self._check(schema)

    def _check(self, schema):
        def chk_p(attr, values):
            if attr not in schema.attrs:
                raise ConfigError(f"decision {self.name}: unknown persona attribute '{attr}'")
            bad = set(map(str, values)) - set(schema.attrs[attr]["values"])
            if bad:
                raise ConfigError(f"decision {self.name}: {attr} has no values {bad}")
        def chk_i(trait, values):
            if self.item_type is None:
                return
            if trait not in self.item_type.traits:
                raise ConfigError(f"decision {self.name}: unknown item trait '{trait}'")
            t = self.item_type.traits[trait]
            if not t.get("numeric"):
                bad = set(map(str, values)) - set(map(str, t["values"]))
                if bad:
                    raise ConfigError(f"decision {self.name}: item {trait} has no values {bad}")
        sp = self.sp
        for a, tab in (sp.get("persona_effects") or {}).items():
            chk_p(a, tab)
        for a, tab in (sp.get("item_effects") or {}).items():
            chk_i(a, tab)
        for x in sp.get("interactions") or []:
            chk_p(x["persona"], x["table"])
            for row in x["table"].values():
                chk_i(x["item"], row)
        im = sp.get("interest_match")
        if im:
            chk_i(im["item_trait"], im["map"])
            for ints in im["map"].values():
                for it in ints:
                    if f"interest_{it}" not in schema.attrs:
                        raise ConfigError(f"decision {self.name}: no persona attribute interest_{it}")

    # ------------------------------------------------------------------
    def utility(self, dims: dict, item: dict, taste: float, hour: int | None = None) -> tuple[float, list]:
        sp = self.sp
        parts = [("constant", "base appeal of an offer", float(sp["constant"]))]
        for a, tab in (sp.get("persona_effects") or {}).items():
            v = dims.get(a)
            if v in tab and tab[v]:
                parts.append(("persona", f"{a} = {v}", float(tab[v])))
        for a, tab in (sp.get("item_effects") or {}).items():
            v = str(item.get(a))
            if v in tab and tab[v]:
                parts.append(("item", f"{a} = {v}", float(tab[v])))
        for a, ne in (sp.get("numeric_effects") or {}).items():
            val = float(item[a])
            sc = ne.get("scale_by") or {}
            mult = float(sc.get(dims.get(sc.get("attr", "")), 1.0))
            eff = float(ne["per_unit"]) * (val - float(ne["center"])) * mult
            if eff:
                parts.append(("item", f"{a} = {val:g} (vs {ne['center']}, x{mult:g} for {sc.get('attr')})", eff))
        im = sp.get("interest_match")
        if im:
            g = str(item.get(im["item_trait"]))
            best, best_k = None, None
            for it in im["map"].get(g, []):
                lvl = dims.get(f"interest_{it}")
                e = float(im["effects"].get(lvl, 0.0))
                if best is None or e > best:
                    best, best_k = e, f"interest_{it} = {lvl}"
            if best:
                parts.append(("match", f"{im['item_trait']} {g} vs {best_k}", best))
        for x in sp.get("interactions") or []:
            pv, iv = dims.get(x["persona"]), str(item.get(x["item"]))
            e = (x["table"].get(pv) or {}).get(iv)
            if e:
                parts.append(("match", f"{x['item']} {iv} x {x['persona']} {pv}", float(e)))
        pr = sp["price"]
        rb = pr.get("reference_by") or {}
        ref = float(rb.get(str(item.get(rb.get("attr", ""))), pr.get("reference", 10)))
        if pr.get("use_list_price") and float(item.get("list_price", 0) or 0) > 0:
            ref = float(item["list_price"])
        sens = float((pr.get("sensitivity_by") or {}).get(dims.get(pr.get("sensitivity_attr", "")), 1.0))
        sens += float((pr.get("frugality_extra") or {}).get(dims.get("frugality"), 0.0))
        price = float(item["price"])
        parts.append(("price", f"price ${price:g} vs reference ${ref:g} (sensitivity x{sens:.1f})",
                      float(pr["log_coef"]) * sens * math.log(price / ref)))
        if hour is not None:
            for c in sp.get("context") or []:
                if c["hours"][0] <= hour < c["hours"][1]:
                    cond = c.get("if")
                    if cond and dims.get(cond[0]) not in cond[1]:
                        continue
                    parts.append(("context", c["label"], float(c["effect"])))
        parts.append(("taste", "personal taste (drawn once for this person)", float(taste)))
        return sum(p[2] for p in parts), parts

    def temperature(self, dims: dict) -> float:
        t = self.sp.get("temperature", {"base": 1.0})
        return max(0.2, float(t.get("base", 1.0)) + float((t.get("by") or {}).get(dims.get(t.get("attr", "")), 0.0)))

    def prob(self, dims, item, taste, hour=None) -> float:
        u, _ = self.utility(dims, item, taste, hour)
        return sigmoid(u / self.temperature(dims))

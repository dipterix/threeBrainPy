"""Electrode plan: groups of channels to localize (pure Python, no shiny).

A plan is a list of groups. Each group has a label (the contact label prefix,
upper-cased), a channel specification, a type and a hemisphere. The channel
syntax follows RAVE (``rave-pipelines`` electrode_localization,
``shared-script.R`` ``parse_svec`` / ``summarize_plan_list``):

* ``"12"``: twelve channels, numbered on from the largest channel used so far;
* ``"4x5"``: twenty channels (the product), numbered the same way;
* ``"1-6,8"``: an explicit list; ranges use ``-``, ``:`` or ``|``;
* ``"NAx2"``: two unplugged contact slots (no channel), which still count in
  ``ContactOrder``, so ``"NAx2,1-6"`` labels channels 1..6 as ``LA3..LA8``;
* ``"5,"``: channel 5 itself (a trailing comma marks a list, not a count).

Types are the location types (``iEEG``, ``sEEG``, ``ECoG``, ``EEG``,
``Others``) or an electrode prototype name.
"""

import csv
import io
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

LOCATION_TYPES = ("iEEG", "sEEG", "ECoG", "EEG", "Others")
HEMISPHERES = ("auto", "left", "right")

_COUNT = re.compile(r"^[0-9]+$")
_PRODUCT = re.compile(r"^[0-9 ]+x[0-9 ]+$")
_NA = re.compile(r"^NAx([0-9]+)$")
_ITEM = re.compile(r"^[0-9 \-:|]+$")


class PlanError(ValueError):
    """A plan that cannot be localized; the message says why."""


def parse_channel_list(text: str) -> List[Optional[int]]:
    """Parse an explicit channel list; ``None`` marks an unplugged slot.

    Same rules as RAVE ``parse_svec(unique=FALSE, sort=FALSE, na_rm=FALSE)``:
    items that are not numbers, ranges or ``NAx<k>`` are ignored, and ranges
    may run downwards (``"6-1"``).
    """
    result = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        na = _NA.match(item)
        if na:
            result.extend([None] * int(na.group(1)))
            continue
        if not _ITEM.match(item):
            continue
        parts = [p.strip() for p in re.split(r"[\-:|]", item)]
        parts = [int(p) for p in parts if re.match(r"^[0-9]+$", p)]
        if re.search(r"[\-:|]", item):
            if len(parts) >= 2:
                start, end = parts[0], parts[1]
                step = 1 if end >= start else -1
                result.extend(range(start, end + step, step))
        elif parts:
            result.append(parts[0])
    return result


def format_channels(channels: Sequence[Optional[int]]) -> str:
    """Compact text for a channel list, e.g. ``[1, 2, 3, 5, None]`` -> ``"1-3,5,NAx1"``."""
    out = []
    i = 0
    channels = list(channels)
    while i < len(channels):
        c = channels[i]
        if c is None:
            j = i
            while j < len(channels) and channels[j] is None:
                j += 1
            out.append("NAx{}".format(j - i))
            i = j
            continue
        j = i
        while j + 1 < len(channels) and channels[j + 1] is not None and channels[j + 1] == channels[j] + 1:
            j += 1
        out.append(str(c) if j == i else "{}-{}".format(c, channels[j]))
        i = j + 1
    return ",".join(out)


class PlanGroup(object):
    """One electrode group of the plan.

    Attributes:
        label: Label prefix, upper-cased (``LA``).
        spec: The channel specification as typed.
        type: Location type or prototype name.
        hemisphere: ``auto``, ``left`` or ``right``.
        slots: Channels in contact order; ``None`` for unplugged slots
            (filled by `build_plan`).
    """

    def __init__(self, label: str, spec: str, type: str = "iEEG", hemisphere: str = "auto") -> None:
        self.label = (label or "").strip().upper()
        self.spec = str(spec if spec is not None else "").strip()
        self.type = (type or "iEEG").strip()
        hemisphere = (hemisphere or "auto").strip().lower()
        self.hemisphere = hemisphere if hemisphere in HEMISPHERES else "auto"
        self.slots = []  # type: List[Optional[int]]

    @property
    def channels(self) -> List[int]:
        return [c for c in self.slots if c is not None]

    @property
    def contact_orders(self) -> List[int]:
        return [i + 1 for i, c in enumerate(self.slots) if c is not None]

    @property
    def is_prototype(self) -> bool:
        return self.type not in LOCATION_TYPES

    @property
    def location_type(self) -> str:
        return self.type if self.type in LOCATION_TYPES else "iEEG"

    @property
    def prototype(self) -> str:
        return "" if self.type in LOCATION_TYPES else self.type

    def as_dict(self) -> dict:
        return {"LabelPrefix": self.label, "Channels": self.spec, "Type": self.type, "Hemisphere": self.hemisphere}

    def summary(self) -> str:
        unplugged = sum(1 for c in self.slots if c is None)
        text = "{} [{}] {} contacts".format(self.label, format_channels(self.slots), len(self.channels))
        if unplugged:
            text += ", {} unplugged".format(unplugged)
        return text

    def __repr__(self) -> str:
        return "<PlanGroup {} {} {} {}>".format(self.label, self.spec, self.type, self.hemisphere)


def build_plan(groups: Iterable[PlanGroup], prototype_channels: Optional[Dict[str, int]] = None) -> List[PlanGroup]:
    """Number the channels of every group and validate the plan.

    Args:
        groups: The groups, in order (count specifications number on from the
            largest channel of the groups before them).
        prototype_channels: ``{PROTOTYPE_NAME: n_channels}``; groups whose type is
            not a location type must name one of these.
    Returns:
        The groups with `slots` filled. Groups that share a label are merged
        (their types must agree), as RAVE does.
    Raises:
        PlanError: with every problem found, one per line.
    """
    prototype_channels = {k.upper(): v for k, v in (prototype_channels or {}).items()}
    errors = []
    running_max = 0
    merged = {}  # label -> PlanGroup (insertion ordered)
    for index, group in enumerate(groups):
        if not group.label:
            errors.append("Group {} has no label.".format(index + 1))
            continue
        if not re.match(r"^[A-Z0-9_.\-]+$", group.label):
            errors.append("Group {}: label '{}' may only contain letters, digits, '_', '.' or '-'.".format(
                index + 1, group.label))
            continue
        spec = group.spec
        if not spec:
            errors.append("Group {} ({}) has no channels.".format(index + 1, group.label))
            continue
        if _COUNT.match(spec):
            n = int(spec)
            slots = list(range(running_max + 1, running_max + n + 1))
        elif _PRODUCT.match(spec):
            n = 1
            for part in spec.split("x"):
                n *= int(part.strip())
            slots = list(range(running_max + 1, running_max + n + 1))
        else:
            slots = parse_channel_list(spec)
        if not [c for c in slots if c is not None]:
            errors.append("Group {} ({}): no channel in '{}'.".format(index + 1, group.label, spec))
            continue
        running_max = max([running_max] + [c for c in slots if c is not None])
        if group.type not in LOCATION_TYPES and group.type.upper() not in prototype_channels:
            errors.append("Group {} ({}): unknown type '{}'.".format(index + 1, group.label, group.type))
            continue
        if group.label in merged:
            first = merged[group.label]
            if first.type != group.type:
                errors.append("Groups labeled {} have different types ({}, {}).".format(
                    group.label, first.type, group.type))
                continue
            first.slots = first.slots + slots
            # an explicit list: "8" + "4" must not read back as channels 8 and 4
            first.spec = explicit_spec(first.slots)
        else:
            copy = PlanGroup(group.label, group.spec, group.type, group.hemisphere)
            copy.slots = slots
            merged[group.label] = copy
    seen = {}
    for group in merged.values():
        if group.is_prototype:
            limit = prototype_channels.get(group.type.upper())
            if limit is not None and len(group.slots) > limit:
                errors.append("{} ({}) has {} contacts by design, but {} slots are planned.".format(
                    group.label, group.type, limit, len(group.slots)))
        for channel in group.channels:
            if channel in seen:
                errors.append("Channel {} is used by both {} and {}.".format(channel, seen[channel], group.label)
                              if seen[channel] != group.label else
                              "Channel {} appears twice in {}.".format(channel, group.label))
            else:
                seen[channel] = group.label
    if errors:
        raise PlanError("\n".join(errors))
    if not merged:
        raise PlanError("The plan has no channels.")
    return list(merged.values())


def explicit_spec(slots: Sequence[Optional[int]]) -> str:
    """A channel specification that lists `slots` explicitly (never read as a count)."""
    spec = format_channels(slots)
    if _COUNT.match(spec):
        # a single channel: the trailing comma keeps it from reading as a count
        spec += ","
    return spec


def default_radius(label_prefix: str) -> float:
    """RAVE's default contact radius: 2 mm for grids, 0.5 mm for "mini" contacts, else 1 mm.

    Matched case-insensitively (RAVE upper-cases labels before matching, so
    there only a prefix of exactly "G" gets 2 mm).
    """
    prefix = (label_prefix or "").strip()
    if re.match(r"^(G$|GRID)", prefix, flags=re.IGNORECASE):
        return 2.0
    if re.search(r"MINI$", prefix, flags=re.IGNORECASE):
        return 0.5
    return 1.0


# ---- CSV ---------------------------------------------------------------
PLAN_COLUMNS = ("LabelPrefix", "Channels", "Type", "Hemisphere")


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (key or "").lower())


def read_plan_csv(source) -> List[PlanGroup]:
    """Read a plan table.

    Accepted columns (case-insensitive): ``LabelPrefix, Channels, Type,
    Hemisphere`` (this app's export), RAVE's ``GroupLabel, Channels, Type,
    Hemisphere``, or an electrode table with ``Electrode`` and ``LabelPrefix``
    (or ``Label``), which is grouped into channel lists.

    Args:
        source: A path, a file object, or CSV text.
    """
    if hasattr(source, "read"):
        text = source.read()
    elif isinstance(source, str) and "\n" not in source and len(source) < 4096:
        with open(source, "r", encoding="utf-8-sig") as f:
            text = f.read()
    else:
        text = source
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return []
    keys = {_normalize_key(k): k for k in rows[0].keys()}

    def col(row, *names, default=""):
        for name in names:
            key = keys.get(name)
            if key is not None and row.get(key) not in (None, ""):
                return str(row.get(key)).strip()
        return default

    if "electrode" in keys:
        # an electrode table (one row per contact; it may also have a Dimension column)
        return plan_from_contacts(rows, keys)
    if "channels" in keys or "dimension" in keys:
        groups = []
        for row in rows:
            groups.append(PlanGroup(
                label=col(row, "labelprefix", "grouplabel", "label"),
                spec=col(row, "channels", "dimension"),
                type=col(row, "type", default="iEEG"),
                hemisphere=col(row, "hemisphere", default="auto"),
            ))
        return groups
    raise PlanError("The CSV needs a Channels column, or Electrode and LabelPrefix columns.")


def plan_from_contacts(rows, keys=None) -> List[PlanGroup]:
    """Rebuild plan groups from electrode-table rows (dicts), ordered by channel."""
    if keys is None:
        keys = {_normalize_key(k): k for k in (rows[0].keys() if rows else [])}

    def get(row, name, default=""):
        key = keys.get(name)
        value = row.get(key) if key is not None else None
        if value is None or (isinstance(value, float) and value != value):
            return default
        return str(value).strip()

    groups = {}
    for row in rows:
        try:
            channel = int(float(get(row, "electrode", "nan")))
        except ValueError:
            continue
        label = get(row, "labelprefix") or re.sub(r"[0-9]+$", "", get(row, "label"))
        if not label:
            continue
        prototype = get(row, "prototype")
        location = get(row, "locationtype", "iEEG")
        type_ = prototype if prototype and prototype.upper() not in ("NA", "NAN") else location
        if type_ not in LOCATION_TYPES and not prototype:
            type_ = "iEEG"
        try:
            order = int(float(get(row, "contactorder", "nan")))
        except ValueError:
            order = None
        hemisphere = get(row, "hemisphere", "auto").lower()
        entry = groups.setdefault(label.upper(), {"type": type_, "hemisphere": hemisphere, "items": []})
        if entry["hemisphere"] != hemisphere:
            entry["hemisphere"] = "auto"
        entry["items"].append((order, channel))
    result = []
    for label, entry in sorted(groups.items(), key=lambda kv: min(c for _, c in kv[1]["items"])):
        items = entry["items"]
        if all(o is not None for o, _ in items):
            items = sorted(items)
            slots = []
            for order, channel in items:
                while len(slots) < order - 1:
                    slots.append(None)
                slots.append(channel)
        else:
            slots = [c for _, c in sorted(items, key=lambda x: x[1])]
        result.append(PlanGroup(label, explicit_spec(slots), entry["type"], entry["hemisphere"]))
    return result


def plan_to_csv(groups: Iterable[PlanGroup]) -> str:
    """CSV text with ``LabelPrefix, Channels, Type, Hemisphere``."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(PLAN_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for group in groups:
        writer.writerow(group.as_dict())
    return out.getvalue()


def plan_signature(groups: Iterable[PlanGroup]) -> Tuple:
    """Hashable summary of a built plan (to detect plan changes)."""
    return tuple((g.label, g.type, g.hemisphere, tuple(g.slots)) for g in groups)

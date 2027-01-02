"""Convert an independently witnessed pre-choice inspection to strategic inputs.

The native economy-03 overlay supplies panels only. The caller must obtain
the witness independently. No recorded flag or matching packet numbers
alone establish continuous access, UI equivalence or absence of writes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

from heroes.game import contract
from heroes.model import strategic as public


@dataclass(frozen=True)
class Epoch:
    """Monotonic counters covering the entire inspection through selection."""
    state: int
    lock: int
    interface: int
    requests: int
    random_draws: int
    writes: int


@dataclass(frozen=True)
class InspectionWitness:
    """Trusted verifier output, separate from the observer and from the policy."""
    boundary: public.Boundary
    packet_type: int
    before: Epoch
    after: Epoch
    public_sha256: str  # independently checked snapshot, reachable panels and pinned catalog


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def inspection_digest(snapshot, projection, catalog):
    """Identity comparison only. A hash computed by the observer is not a witness."""
    return hashlib.sha256(_json([snapshot.observation, projection, asdict(catalog)])).hexdigest()


def _panel(raw, kind):
    panel = contract.decode_town_panel(raw, schema=contract.TOWN_SCHEMA)
    if panel.kind != kind:
        raise public.Unsupported("Unexpected economic panel")
    return panel


def _listing(raw):
    public._fields(raw, ("position", "town_type", "overview", "hall", "details", "tiers"))
    pos = tuple(public._array(raw["position"]))
    public._pos(pos)
    overview = _panel(raw["overview"], "overview")
    hall = _panel(raw["hall"], "hall")
    details = tuple(_panel(item, "building").building for item in public._array(raw["details"]))
    if tuple(i.ref for i in details) != tuple(b.ref for b in hall.buildings):
        raise public.Unsupported("Building inspection differs from hall order")

    controls = overview.controls
    if not controls or controls[0].panel != "hall" or any(c.panel != "recruitment" for c in controls[1:]):
        raise public.Unsupported("Missing or unexpected town control")
    tiers = public._array(raw["tiers"])
    if len(tiers) != len(controls) - 1:
        raise public.Unsupported("Incomplete dwelling inspection")
    prices = []
    selected_refs = set()
    previous = -1
    for control, tier in zip(controls[1:], tiers):
        public._fields(tier, ("level", "cards"))
        level = public._int(tier["level"], previous + 1)
        previous = level
        cards = public._array(tier["cards"])
        if not cards:
            raise public.Unsupported("No inspected card for dwelling")
        for index, selected in enumerate(cards):
            panel = _panel(selected, "recruitment").recruitment
            if (panel.control_ref != control.ref or len(panel.offers) != len(cards)
                    or panel.selected_offer_ref != panel.offers[index].ref):
                raise public.Unsupported("Incomplete or stale card inspection")
            # The native scratch table allocates a distinct handle per tier and
            # creature. Other towns use independent tables and may reuse it.
            if panel.selected_offer_ref in selected_refs:
                raise public.Unsupported("Recruitment handle reused across cards")
            selected_refs.add(panel.selected_offer_ref)
            prices.append((level, panel))
    return public.Listing(pos, public._int(raw["town_type"]), hall.buildings, details, tuple(prices))


def encode_origin(snapshot, origin, catalog, *, witness=None):
    """Read only the projection and its timing fields. Never fall back to a later panel."""
    if type(witness) is not InspectionWitness:
        raise public.Unsupported("Missing independent inspection witness")
    if type(snapshot) is not public.Snapshot or type(catalog) is not public.Catalog or type(origin) is not dict:
        raise public.Unsupported("Missing public source")
    public.validate_boundary(snapshot.boundary)
    public.validate_boundary(witness.boundary)
    for epoch in (witness.before, witness.after):
        if type(epoch) is not Epoch:
            raise public.Unsupported("Missing continuity evidence")
        for counter in asdict(epoch).values():
            public._int(counter, 0, 2**64 - 1)
    if witness.before != witness.after:
        raise public.Unsupported("Inspection interval was interrupted")
    if origin.get("complete") is not True or type(origin.get("economy03")) is not dict:
        raise public.Unsupported("Incomplete origin inspection")
    projection = origin["economy03"]
    public._fields(projection, ("schema", "phase", "boundary", "packet_type", "towns"))
    if (projection["schema"] != "heroes-town-inspection-03"
            or projection["phase"] != "before_decomposition"):
        raise public.Unsupported("Not a pre-choice inspection")
    raw = public._fields(projection["boundary"], ("seat", "game", "choice", "packet", "rules"))
    boundary = public.Boundary(**raw)
    public.validate_boundary(boundary)
    if boundary.choice == 0:
        raise public.Unsupported("Native choice numbers start at one")
    packet_type = public._int(witness.packet_type, 1, 65535)
    if (boundary != snapshot.boundary or boundary != witness.boundary
            or public._int(origin.get("index"), 1, 2**63 - 1) != boundary.packet
            or public._int(origin.get("type"), 1, 65535) != packet_type
            or public._int(projection["packet_type"], 1, 65535) != packet_type
            or _json(origin.get("view")) != _json(snapshot.observation)):
        raise public.Unsupported("Different perspective, game or decision state")
    if inspection_digest(snapshot, projection, catalog) != witness.public_sha256:
        raise public.Unsupported("Inspection differs from independent evidence")

    listings = tuple(_listing(town) for town in public._array(projection["towns"]))
    inputs = public.encode(snapshot, public.Economy(boundary, listings), catalog)
    # Native capture visits the same owned-town vector as the observation.
    # Compare source order separately from the canonical policy tables.
    for town, listing in zip(snapshot.observation["towns"], listings, strict=True):
        if tuple(town["position"]) != listing.position:
            raise public.Unsupported("Inspection differs from observed town order")
        expected = public._displayed(listing.town_type, town["buildings"], catalog)
        if tuple(card.name_text_id for card in listing.hall) != expected:
            raise public.Unsupported("Inspection differs from native hall order")
    return inputs

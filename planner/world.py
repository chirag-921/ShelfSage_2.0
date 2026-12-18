"""World model: what the planners know about the library, as plain data (JSON-ready).

    world = snapshot(robot)        # from the simulator (ground truth for the books, the robot's
                                   # own pose estimate for itself)
    world["books"]["ml"]           # {"title": "Machine Learning", "kind": "table", "where": "B", ...}

The planners (rule-based baseline, LLM in Phase 8) and the plan validator only ever see this
dictionary, never MuJoCo. Fixed facts (tables, compartments, capacities, positions) come from
scene/library_meta.json, the current state (where each book is, what the robot holds, where it
is) from the simulator. Spatial facts are computed here, not left to a planner.

Names used everywhere:
    tables        "A".."F"           targets "Table A"
    compartments  "S2-A3"            shelf S1..S3, row A (bottom) / B (top), column 1..4
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META = json.loads((ROOT / "scene/library_meta.json").read_text())
SLOT_TOL = 0.03            # a slot is taken if a book's centre is within this of it (along the shelf)


def compartments():
    """{comp: (shelf, compartment meta)} in a fixed order: S1-A1 .. S1-B4, S2-A1, ..."""
    out = {}
    for shelf in sorted(META["shelves"]):
        for comp in sorted(META["shelves"][shelf]["compartments"]):
            out[comp] = (shelf, META["shelves"][shelf]["compartments"][comp])
    return out


def target_name(kind, where):
    """'Table B' / 'S2-A3' / 'held' / 'unknown'."""
    return f"Table {where}" if kind == "table" else (where if kind == "shelf" else kind)


def parking_of(target):
    """(x, y, yaw) where the robot parks for a target ('Table B', 'S2-A3'), or None."""
    if target.startswith("Table "):
        t = META["tables"].get(target[6:])
        return tuple(t["parking"][1]) if t else None
    comps = compartments()
    if target not in comps:
        return None
    shelf = comps[target][0]
    return tuple(META["shelves"][shelf]["parking"][target.split("-")[1][1:]])


def snapshot(robot, truth=False):
    """The current world state from the simulator. In search mode (skills/search.py) the books
    are where the robot believes they are (its memory; a book it has not seen yet is "unknown"),
    unless truth=True (for scoring a run)."""
    from skills import manipulation as mp
    memory = None if truth else getattr(robot, "memory", None)
    books = {}
    for bid, info in META["books"].items():
        kind, where = mp.locate_book(robot, bid)
        p = [round(float(v), 3) for v in robot.d.body(f"book_{bid}").xpos]
        if memory is not None and kind != "held":
            m = memory.get(bid)
            kind, where, p = (m["kind"], m["where"], m["pos"]) if m else ("unknown", None, None)
        books[bid] = {"title": info["title"], "kind": kind, "where": where,
                      "at": target_name(kind, where), "pos": p, "home": info["home"],
                      "colour": info.get("colour")}
    x, y, yaw = robot.get_pose()
    w = build(books, (x, y, yaw), robot.holding)
    w["search"] = memory is not None
    w["looked"] = sorted(getattr(robot, "looked", set())) if memory is not None else []
    return w


def build(books, pose, holding):
    """World-state dictionary from book locations, the robot pose and the held book (also used by
    the validator to step the state forward without a simulator)."""
    tables = {}
    for t, info in META["tables"].items():
        on = [b for b, s in books.items() if s["kind"] == "table" and s["where"] == t]
        tables[t] = {"pos": info["pos"], "books": on, "edge_spots": len(info["edge_spots"]),
                     "free_edge_spots": free_edge_spots(t, books)}
    comps = {}
    for comp, (shelf, c) in compartments().items():
        inside = [b for b, s in books.items() if s["kind"] == "shelf" and s["where"] == comp]
        taken = sum(1 for q in c["positions"]
                    if any(abs(books[b]["pos"][0] - q[0]) < SLOT_TOL for b in inside))
        taken = max(taken, len(inside))
        comps[comp] = {"shelf": shelf, "row": comp.split("-")[1][0], "column": int(comp.split("-")[1][1:]),
                       "books": inside, "capacity": len(c["positions"]),
                       "free_slots": len(c["positions"]) - taken,
                       "pos": [round(v, 3) for v in c["positions"][len(c["positions"]) // 2]]}
    at = None                    # the target whose parking pose the robot is at (rows A and B of a
    for name in [f"Table {t}" for t in META["tables"]] + list(comps):     # column share one)
        p = parking_of(name)
        if math.hypot(pose[0] - p[0], pose[1] - p[1]) < 0.3:
            at = name
            break
    return {"robot": {"pose": [round(float(v), 3) for v in pose], "at": at, "holding": holding},
            "books": books, "tables": tables, "compartments": comps,
            "window": META["window_pos"][:2]}


def free_edge_spots(table, books):
    """Edge spots of a table with no book lying within 15 cm."""
    spots = META["tables"][table]["edge_spots"]
    on = [s["pos"] for s in books.values() if s["kind"] == "table" and s["where"] == table]
    return sum(1 for sp in spots if all(math.hypot(sp[0] - q[0], sp[1] - q[1]) > 0.15 for q in on))


def book_id(world, name):
    """Book id from a title or an id (case-insensitive, exact), or None."""
    n = name.strip().lower()
    for bid, s in world["books"].items():
        if n in (bid.lower(), s["title"].lower()):
            return bid
    return None


def same_spot(a, b):
    """True if the robot parks at the same pose for targets a and b (e.g. S2-A3 and S2-B3)."""
    if a is None or b is None:
        return False
    pa, pb = parking_of(a), parking_of(b)
    return pa is not None and pb is not None and math.hypot(pa[0] - pb[0], pa[1] - pb[1]) < 0.05


def distance(world, a, b):
    """Floor distance (m) between the parking poses of two targets ('Table B', 'S2-A3')."""
    pa, pb = parking_of(a), parking_of(b)
    return math.hypot(pa[0] - pb[0], pa[1] - pb[1])


# ---------------------------------------------------------------------------- view for the LLM
def _side(x):
    return "west" if x < -1.0 else ("east" if x > 1.0 else "middle")


def llm_view(world):
    """The world state as the LLM planner sees it: names, contents and pre-computed spatial facts
    (distances in metres on the floor, rows, neighbours), so the model does not have to do
    geometry. JSON-ready and deterministic (same world -> same text, for prompt caching)."""
    win = world["window"]
    books = world["books"]

    def d(p, q):
        return round(math.hypot(p[0] - q[0], p[1] - q[1]), 2)

    tables = {}
    for t, s in sorted(world["tables"].items()):
        p = s["pos"]
        tables[f"Table {t}"] = {
            "books": [books[b]["title"] for b in sorted(s["books"])],
            "free_edge_spots": s["free_edge_spots"],
            "row": "back (north, nearer the shelves)" if p[1] > -1.0 else "front (south)",
            "side": _side(p[0]),
            "distance_to_window_m": d(p, win)}
        if world.get("search"):
            tables[f"Table {t}"]["looked_at"] = f"Table {t}" in world.get("looked", [])
    comps = {}
    for c, s in world["compartments"].items():
        order = sorted(s["books"], key=lambda b: books[b]["pos"][0])
        comps[c] = {
            "shelf": s["shelf"], "row": "A (bottom)" if s["row"] == "A" else "B (top)", "column": s["column"],
            "books_left_to_right": [books[b]["title"] for b in order],
            "free_slots": s["free_slots"], "capacity": s["capacity"],
            "distance_to_window_m": d(s["pos"], win)}
    shelves = {}
    for name, sh in sorted(META["shelves"].items()):
        shelves[name] = {"side": _side(sh["pos"][0]), "distance_to_window_m": d(sh["pos"], win),
                         "compartments": sorted(c for c in comps if c.startswith(name + "-"))}
    book_list = {}
    for b, s in sorted(books.items(), key=lambda kv: kv[1]["title"]):
        e = {"id": b, "colour": META["books"][b].get("colour"),
             "thickness_cm": round(META["books"][b].get("thickness", META["book_dims"]["thickness"]) * 100, 1),
             "at": s["at"], "home": META["books"][b]["home"]}
        if s["kind"] == "unknown":
            e["at"] = "unknown (not seen yet)" if world.get("search") else "unknown"
            book_list[s["title"]] = e
            continue
        if s["kind"] == "shelf":
            row = comps[s["where"]]["books_left_to_right"]
            i = row.index(s["title"])
            e["left_neighbour"] = row[i - 1] if i > 0 else None
            e["right_neighbour"] = row[i + 1] if i + 1 < len(row) else None
        if s["pos"] is not None:
            e["distance_to_tables_m"] = {t: d(s["pos"], world["tables"][t]["pos"]) for t in sorted(world["tables"])}
        book_list[s["title"]] = e
    r = world["robot"]
    view = {
        "layout": "Room 8 x 8 m. Three bookshelves on the north wall: S1 (west), S2 (middle), S3 (east); "
                  "each has row A (bottom) and row B (top), columns 1-4 from west to east; compartment "
                  "names are <shelf>-<row><column>, e.g. S2-A3. Six tables: front row A, B, C (west to "
                  "east), back row D, E, F (west to east). The window is on the east wall.",
        "robot": {"at": r["at"] or "start position (not at a table or shelf)",
                  "holding": books[r["holding"]]["title"] if r["holding"] else None},
        "shelves": shelves, "compartments": comps, "tables": tables, "books": book_list}
    if world.get("search"):
        view["search_mode"] = ("The robot knows the shelf inventory but not where loose books lie: a book "
                               "whose 'at' is unknown is somewhere on a table (or misplaced), and the "
                               "tables' book lists only show books the camera has already seen "
                               "(complete only for a table with looked_at true). FIND_BOOK searches for "
                               "a named book with the camera and leaves the robot parked at it; LOOK "
                               "looks over one table.")
    return view


# ---------------------------------------------------------------------------- unknown books
_VERBS = (r"find|locate|search for|look for|where is|where's|where can i find|pick up|pick|get|fetch|"
          r"grab|bring|take|put away|put|move|place|shelve|return|carry")
_STOP = r"\s+(?:and|then|to|into|in|onto|on|from|back|at|off|over|for)\b"
_DESCRIBE = {"big", "small", "thick", "thin", "first", "last", "second", "third", "other", "left", "right",
             "leftmost", "rightmost", "nearest", "closest", "farthest", "only", "same", "dark", "light",
             "bright", "that", "this", "these", "those", "some", "any", "one", "colour", "color", "colored",
             "coloured", "white"}


def missing_book(command):
    """If the command asks for one book by name ("find X", "where is X", "pick up X and ...") and
    no book of the library is called anything like X, X (as typed); else None. Lets a front end
    answer "no such book" at once instead of asking the planner. Near names ("the networks
    book", "Machine Vision") return None and are left to the planner."""
    import difflib
    import re
    c = command.strip().strip("\"'").rstrip(".!?").strip()
    c = re.sub(r"^(?:please\s+|can you\s+|could you\s+|robot,?\s+)+", "", c, flags=re.IGNORECASE)
    m = re.match(rf"(?:{_VERBS})\s+(?:me\s+)?(.+)$", c, re.IGNORECASE)
    if not m:
        return None
    name = re.split(_STOP, m.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
    name = re.sub(r"^(?:the|a|an|my)\s+", "", name.strip(" \"'"), flags=re.IGNORECASE)
    name = re.sub(r"\s+(?:book|textbook|text book)$", "", name, flags=re.IGNORECASE).strip(" \"'")
    n = name.lower()
    if not n or n in ("it", "book", "books", "all", "everything", "one"):
        return None
    if re.match(r"(?:all|every|each|the)\b|.*\b(?:books|table|shelf|compartment)\b", n):
        return None                       # "all the books on Table B": not one named book
    colours = {str(i.get("colour", "")).lower() for i in META["books"].values()}
    if set(n.split()) & (colours | _DESCRIBE):
        return None                       # "the red book", "the big one": a description, not a title
    for bid, info in META["books"].items():
        t = info["title"].lower()
        if n == bid.lower() or n in t or t in n or difflib.SequenceMatcher(None, n, t).ratio() > 0.6:
            return None
        if any(len(w) > 3 and w in t.split() for w in n.split()):
            return None
    return name

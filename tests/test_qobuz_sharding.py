"""Qobuz playlist sharding, tested offline against a stateful fake Qobuz API.

One logical playlist "X" is stored as shards "X", "X (2)", ... Each shard's
description carries a ``songmirror-shard group=<shard 1 id> n=<k>`` marker.
The tests use cap=5 (fill limit 5) and check the observable contract: the
Qobuz-side state and the write requests the target sent.
"""

import copy
import datetime
import re

import pytest

from songmirror.engine import archive
from songmirror.engine.logs import capture_events
from songmirror.engine.targets import qobuz
from songmirror.engine.targets.base import mirror_pair
from songmirror.engine.targets.qobuz import QobuzTarget

TODAY = datetime.date(2026, 12, 8)
WEB_REQUEST = (
    "curl 'https://www.qobuz.com/api.json/0.2/playlist/getUserPlaylists?"
    "app_id=app&user_auth_token=tok&user_id=9'"
)
MARKER = re.compile(r"songmirror-shard group=(\S+) n=(\d+)(?: cap=(\d+))?")


@pytest.fixture(autouse=True)
def _frozen(monkeypatch):
    monkeypatch.setattr(qobuz, "polite_sleep", lambda *_: None)
    monkeypatch.setattr(qobuz, "_today", lambda: TODAY)


# --------------------------------------------------------------------------- #
# Fake Qobuz API
# --------------------------------------------------------------------------- #

class Reject(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


class FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.headers = {}
        self.text = str(body)
        self.reason = "Error" if status >= 400 else "OK"

    def json(self):
        return self._body


class FakeQobuz:
    """Stateful stand-in for the Qobuz web API; doubles as ``target._session``.

    ``hard_cap`` makes every playlist refuse the add that would exceed it with
    an HTTP 400 and a JSON message, like a Qobuz playlist that is full."""

    def __init__(self, hard_cap=None):
        self.hard_cap = hard_cap
        self.catalog = {}  # track id (str) -> metadata
        self.unavailable = set()
        self.playlists = {}  # playlist id (int) -> {"id", "name", ..., "tracks": [entries]}
        self.requests = []  # (method, endpoint, args) for every request
        self.rejections = 0
        self._next_playlist = 1000
        self._next_entry = 5000

    # -- catalog and seeding helpers (not HTTP) ----------------------------- #
    def add_track(self, tid, date):
        self.catalog[str(tid)] = {"title": f"Song {tid}", "artist": "Artist",
                                  "duration": 200, "release_date": date}
        return str(tid)

    def add_tracks(self, count, first=101):
        """Tracks first..first+count-1, released 5 years apart from 1965."""
        return [self.add_track(first + i, f"{1965 + 5 * i}-01-01") for i in range(count)]

    def seed_playlist(self, name, tids, description=""):
        playlist = self._new_playlist(name, description, True)
        playlist["tracks"] = [self._entry(tid) for tid in tids]
        return playlist["id"]

    def inject(self, playlist_id, tid):
        self.playlists[playlist_id]["tracks"].append(self._entry(tid))

    def ids(self, playlist_id):
        return [str(entry["id"]) for entry in self.playlists[playlist_id]["tracks"]]

    def named(self, name):
        return next(p for p in self.playlists.values() if p["name"] == name)

    # -- request recording -------------------------------------------------- #
    def mark(self):
        return len(self.requests)

    def writes_since(self, mark=0, endpoint=None):
        return [r for r in self.requests[mark:]
                if r[0] == "POST" and (endpoint is None or r[1] == endpoint)]

    # -- the session interface ---------------------------------------------- #
    def request(self, method, url, params=None, data=None, headers=None, timeout=None):
        endpoint = url.removeprefix(qobuz.API + "/")
        args = dict((data if method == "POST" else params) or {})
        self.requests.append((method, endpoint, args))
        handler = getattr(self, "_" + endpoint.replace("/", "_"), None)
        if handler is None:
            return FakeResponse(404, {"message": f"unknown endpoint {endpoint}"})
        try:
            return FakeResponse(200, handler(args))
        except Reject as rejected:
            return FakeResponse(rejected.status, {"message": rejected.message, "status": "error"})

    # -- internals ----------------------------------------------------------- #
    def _new_playlist(self, name, description, public):
        self._next_playlist += 1
        playlist = {"id": self._next_playlist, "name": name, "description": description,
                    "is_public": public, "tracks": []}
        self.playlists[playlist["id"]] = playlist
        return playlist

    def _entry(self, tid):
        meta = self.catalog[str(tid)]
        self._next_entry += 1
        album = {"title": f"Album {tid}"}
        if meta["release_date"]:
            album["release_date_original"] = meta["release_date"]
        return {"playlist_track_id": self._next_entry, "id": int(tid), "title": meta["title"],
                "performer": {"name": meta["artist"]}, "duration": meta["duration"], "album": album}

    @staticmethod
    def _summary(playlist):
        return {"id": playlist["id"], "name": playlist["name"],
                "description": playlist["description"], "is_public": playlist["is_public"],
                "tracks_count": len(playlist["tracks"]), "users_count": 0}

    def _playlist(self, args):
        try:
            return self.playlists[int(args["playlist_id"])]
        except (KeyError, ValueError):
            raise Reject(404, "Playlist not found") from None

    @staticmethod
    def _window(items, args, default=50):
        offset = int(args.get("offset") or 0)
        limit = min(int(args.get("limit") or default), 500)
        return {"items": items[offset:offset + limit], "total": len(items),
                "offset": offset, "limit": limit}

    # -- endpoints ------------------------------------------------------------ #
    def _playlist_getUserPlaylists(self, args):
        summaries = [self._summary(p) for p in self.playlists.values()]
        return {"playlists": self._window(summaries, args)}

    def _playlist_get(self, args):
        playlist = self._playlist(args)
        body = self._summary(playlist)
        if args.get("extra") == "tracks":
            body["tracks"] = self._window(copy.deepcopy(playlist["tracks"]), args)
        return body

    def _playlist_create(self, args):
        playlist = self._new_playlist(args.get("name", ""), args.get("description", ""),
                                      str(args.get("is_public")).lower() == "true")
        return self._summary(playlist)

    def _playlist_update(self, args):
        playlist = self._playlist(args)
        for key in ("name", "description"):
            if key in args:
                playlist[key] = args[key]
        if "is_public" in args:
            playlist["is_public"] = str(args["is_public"]).lower() == "true"
        return self._summary(playlist)

    def _playlist_addTracks(self, args):
        playlist = self._playlist(args)
        for tid in str(args["track_ids"]).split(","):
            if tid not in self.catalog or tid in self.unavailable:
                raise Reject(400, "Track is not available")
            if str(args.get("no_duplicate")).lower() == "true" and tid in self.ids(playlist["id"]):
                continue
            if self.hard_cap is not None and len(playlist["tracks"]) >= self.hard_cap:
                self.rejections += 1
                raise Reject(400, "Playlist is full")
            playlist["tracks"].append(self._entry(tid))
        return self._summary(playlist)

    def _playlist_deleteTracks(self, args):
        playlist = self._playlist(args)
        doomed = {str(i) for i in str(args["playlist_track_ids"]).split(",")}
        playlist["tracks"] = [e for e in playlist["tracks"]
                              if str(e["playlist_track_id"]) not in doomed]
        return self._summary(playlist)

    def _playlist_delete(self, args):
        return {"status": "success", "id": self.playlists.pop(self._playlist(args)["id"])["id"]}

    def _playlist_updateTracksPosition(self, args):
        """Move the listed entries before the entry at 1-based ``insert_before``
        as the list stood before the move; past the end means to the end."""
        playlist = self._playlist(args)
        before = playlist["tracks"]
        wanted = [str(i) for i in str(args["playlist_track_ids"]).split(",")]
        position = int(args["insert_before"])
        if position < 1:
            raise Reject(400, "insert_before must be >= 1")
        by_id = {str(e["playlist_track_id"]): e for e in before}
        if any(i not in by_id for i in wanted):
            raise Reject(400, "unknown playlist_track_id")
        moved = [by_id[i] for i in wanted]
        anchor = next((e for e in before[position - 1:] if e not in moved), None)
        rest = [e for e in before if e not in moved]
        at = len(rest) if anchor is None else rest.index(anchor)
        playlist["tracks"] = rest[:at] + moved + rest[at:]
        return self._summary(playlist)

    def _track_get(self, args):
        tid = str(args["track_id"])
        if tid not in self.catalog:
            raise Reject(404, "Track not found")
        return {"id": int(tid), "title": self.catalog[tid]["title"],
                "streamable": tid not in self.unavailable}


# --------------------------------------------------------------------------- #
# Target and sync harness
# --------------------------------------------------------------------------- #

@pytest.fixture
def env(monkeypatch):
    """Configure the target the way production does: through the environment."""
    monkeypatch.setenv("QOBUZ_WEB_REQUEST", WEB_REQUEST)
    monkeypatch.setenv("QOBUZ_PLAYLIST_CAP", "5")
    monkeypatch.setenv("QOBUZ_PLAYLIST_HEADROOM", "25")  # min(25, 5 // 10) == 0: limit stays 5
    return monkeypatch


def make_target(fake):
    target = QobuzTarget()
    target._session = fake
    return target


def sync(target, name, wanted, *, execute=True, budget=25, description=""):
    """One mirror pass the way mirror_pair drives a target: diff against the
    union, hand the source order to the hook, then add and remove."""
    found = target.list_playlists().get(name.casefold())
    if found is None:
        assert execute
        playlist, current = target.create({"name": name, "description": description}), []
    else:
        playlist, current = found, target.playlist_tracks(found)
    present = {t["id"] for t in current}
    pending = [tid for tid in wanted if tid not in present]
    stale = [t for t in current if t["id"] not in set(wanted)]
    arranged = target.arrange_source_order(
        playlist, list(wanted), pending, execute=execute,
        removal_budget=max(0, budget - len(stale)))
    if execute:
        if pending:
            target.add(playlist, pending)
        for track in stale:
            target.remove(playlist, track)
    return {"added": len(pending), "removed": len(stale), "arranged": arranged}


def shards(fake, name):
    """Shards of group `name`, found with an independent marker parse."""
    head = fake.named(name)
    rest = []
    for playlist in fake.playlists.values():
        found = MARKER.search(playlist["description"])
        if found and found.group(1) == str(head["id"]) and int(found.group(2)) >= 2:
            rest.append((int(found.group(2)), playlist["id"]))
    return [head] + [fake.playlists[pid] for _n, pid in sorted(rest)]


def logical(fake, name):
    return [tid for shard in shards(fake, name) for tid in fake.ids(shard["id"])]


def sizes(fake, name):
    return [len(shard["tracks"]) for shard in shards(fake, name)]


def marker_line(playlist):
    return next(line for line in playlist["description"].splitlines() if line.startswith("songmirror-shard"))


def by_date(fake, tids):
    return sorted(tids, key=lambda tid: (fake.catalog[tid]["release_date"], tid))


@pytest.fixture
def filled(env):
    """A 12-track source mirrored into three shards (5/5/2); returns the fake and ids."""
    fake = FakeQobuz()
    tids = fake.add_tracks(12)
    sync(make_target(fake), "X", tids)
    return fake, tids


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def test_first_fill_makes_three_shards_without_moves_and_second_run_is_idle(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(12)

    first = sync(make_target(fake), "X", tids)

    assert first["added"] == 12
    assert [s["name"] for s in shards(fake, "X")] == ["X", "X (2)", "X (3)"]
    assert sizes(fake, "X") == [5, 5, 2]
    assert logical(fake, "X") == tids
    assert fake.writes_since(0, "playlist/updateTracksPosition") == []
    one, two, three = shards(fake, "X")
    group = one["id"]
    assert one["description"] == f"songmirror-shard group={group} n=1 · 1965-1985 (updated 2026-12-08)"
    assert two["description"] == (
        f'Part 2 of "X".\n\nsongmirror-shard group={group} n=2 · 1990-2010 (updated 2026-12-08)')
    assert three["description"] == (
        f'Part 3 of "X".\n\nsongmirror-shard group={group} n=3 · 2015-2020 (updated 2026-12-08)')
    assert two["is_public"] == one["is_public"] == three["is_public"]

    mark = fake.mark()
    second = sync(make_target(fake), "X", tids)  # fresh target: nothing cached in memory
    assert (second["added"], second["removed"]) == (0, 0)
    assert fake.writes_since(mark) == []


def test_mid_list_insert_cascades_one_track_across_each_full_boundary(filled):
    fake, tids = filled
    new = fake.add_track(200, "1971-06-01")
    wanted = by_date(fake, tids + [new])
    assert wanted.index(new) == 2
    before = [list(fake.ids(s["id"])) for s in shards(fake, "X")]
    mark = fake.mark()

    result = sync(make_target(fake), "X", wanted)

    assert (result["added"], result["removed"]) == (1, 0)
    assert logical(fake, "X") == wanted
    assert sizes(fake, "X") == [5, 5, 3]
    after = [fake.ids(s["id"]) for s in shards(fake, "X")]
    assert after[0] == [tids[0], tids[1], new, tids[2], tids[3]]
    assert after[1] == [tids[4]] + before[1][:4]  # one track crossed shard 1 -> 2
    assert after[2] == [before[1][4]] + before[2]  # one track crossed shard 2 -> 3
    # the new track, one cascade append per boundary; cascades delete the source copy
    assert len(fake.writes_since(mark, "playlist/addTracks")) == 3
    assert len(fake.writes_since(mark, "playlist/deleteTracks")) == 2
    assert len(fake.writes_since(mark, "playlist/updateTracksPosition")) == 3

    mark = fake.mark()
    assert sync(make_target(fake), "X", wanted)["added"] == 0
    assert fake.writes_since(mark) == []


def test_a_track_gone_from_the_catalogue_is_parked_not_cascaded(filled):
    """A dead track (404 on lookup, 400 on add) at a shard's tail must not stop a cascade."""
    fake, tids = filled
    shard1 = shards(fake, "X")[0]
    ghost = fake.ids(shard1["id"])[-1]
    del fake.catalog[str(ghost)]  # Qobuz dropped it; the playlist entry stays
    new = fake.add_track(200, "1971-06-01")
    wanted = [t for t in by_date(fake, [t for t in tids if t != ghost] + [new])]
    mark = fake.mark()

    sync(make_target(fake), "X", wanted + [ghost])

    first = fake.ids(shards(fake, "X")[0]["id"])
    assert first[0] == ghost                      # parked at the front of its own shard
    assert new in logical(fake, "X")
    assert [t for t in logical(fake, "X") if t != ghost] == wanted  # new track after 102, not before it
    assert sorted(logical(fake, "X")) == sorted(tids + [new])  # nothing lost, nothing duplicated
    assert all(len(fake.ids(s["id"])) <= 5 for s in shards(fake, "X"))


def test_append_at_the_end_lands_in_the_last_shard_without_moves(filled):
    fake, tids = filled
    new = fake.add_track(300, "2030-01-01")
    last = shards(fake, "X")[2]
    mark = fake.mark()

    sync(make_target(fake), "X", tids + [new])

    assert sizes(fake, "X") == [5, 5, 3]
    assert logical(fake, "X") == tids + [new]
    adds = fake.writes_since(mark, "playlist/addTracks")
    assert len(adds) == 1 and int(adds[0][2]["playlist_id"]) == last["id"]
    assert fake.writes_since(mark, "playlist/updateTracksPosition") == []
    assert fake.writes_since(mark, "playlist/deleteTracks") == []
    assert "2015-2030" in marker_line(last)  # the range changed, so the marker was rewritten


def test_removal_from_the_middle_shard_touches_only_that_shard(filled):
    fake, tids = filled
    shard_ids = [s["id"] for s in shards(fake, "X")]
    gone = tids[6]
    assert gone in fake.ids(shard_ids[1])
    mark = fake.mark()

    result = sync(make_target(fake), "X", [t for t in tids if t != gone])

    assert (result["added"], result["removed"]) == (0, 1)
    deletes = fake.writes_since(mark, "playlist/deleteTracks")
    assert [int(r[2]["playlist_id"]) for r in deletes] == [shard_ids[1]]
    assert sizes(fake, "X") == [5, 4, 2]
    assert logical(fake, "X") == [t for t in tids if t != gone]
    # no cascade, and the shard's year range (1990-2010) did not change
    assert fake.writes_since(mark, "playlist/addTracks") == []
    assert fake.writes_since(mark, "playlist/updateTracksPosition") == []
    assert fake.writes_since(mark, "playlist/update") == []


def test_a_hand_deleted_shard_is_recreated_under_its_number_and_refilled(filled):
    fake, tids = filled
    one, two, three = shards(fake, "X")
    del fake.playlists[two["id"]]
    mark = fake.mark()

    result = sync(make_target(fake), "X", tids)

    assert result["added"] == 5
    names = [s["name"] for s in shards(fake, "X")]
    assert names == ["X", "X (2)", "X (3)"]
    rebuilt = shards(fake, "X")[1]
    assert rebuilt["id"] != two["id"]
    assert MARKER.search(rebuilt["description"]).groups()[:2] == (str(one["id"]), "2")
    assert fake.ids(rebuilt["id"]) == tids[5:10]
    assert fake.ids(three["id"]) == tids[10:]
    assert logical(fake, "X") == tids
    assert len(fake.writes_since(mark, "playlist/create")) == 1
    assert fake.writes_since(mark, "playlist/updateTracksPosition") == []

    mark = fake.mark()
    assert sync(make_target(fake), "X", tids)["added"] == 0
    assert fake.writes_since(mark) == []


def test_a_renamed_shard_keeps_its_membership_and_stays_hidden(filled):
    fake, tids = filled
    _one, two, _three = shards(fake, "X")
    fake.playlists[two["id"]]["name"] = "Totally different name"
    target = make_target(fake)

    listed = target.list_playlists()
    assert set(listed) == {"x"}
    group = listed["x"]
    assert [s["id"] for s in group["_shards"]] == [s["id"] for s in shards(fake, "X")]
    assert [t["id"] for t in target.playlist_tracks(group)] == tids

    mark = fake.mark()
    result = sync(make_target(fake), "X", tids)
    assert (result["added"], result["removed"]) == (0, 0)
    assert fake.writes_since(mark) == []


def test_an_unmarked_playlist_named_like_a_shard_is_not_claimed(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(9)
    sync(make_target(fake), "X", tids[:3])
    literal = fake.seed_playlist("X (2)", tids[3:5])
    literal_before = copy.deepcopy(fake.playlists[literal])
    target = make_target(fake)

    listed = target.list_playlists()
    assert set(listed) == {"x", "x (2)"}
    assert "_shards" not in listed["x"]
    assert [t["id"] for t in target.playlist_tracks(listed["x"])] == tids[:3]

    # Overflow X: the group gets its own marked "X (2)"; the literal one is untouched.
    sync(make_target(fake), "X", tids[:7])
    assert fake.playlists[literal] == literal_before
    members = shards(fake, "X")
    assert literal not in [s["id"] for s in members]
    assert sizes(fake, "X") == [5, 2]
    assert logical(fake, "X") == tids[:7]


def test_a_rejected_add_teaches_a_lower_capacity_instead_of_failing(env):
    fake = FakeQobuz(hard_cap=3)  # configured cap is 5, Qobuz really allows 3
    tids = fake.add_tracks(7)

    sync(make_target(fake), "X", tids)  # must not raise

    assert sizes(fake, "X") == [3, 3, 1]
    assert logical(fake, "X") == tids
    assert fake.rejections == 1
    one = shards(fake, "X")[0]
    assert MARKER.search(marker_line(one)).group(3) == "3"

    mark = fake.mark()  # the learned cap is read back from the marker
    assert sync(make_target(fake), "X", tids)["added"] == 0
    assert fake.writes_since(mark) == []


def test_dry_run_writes_nothing_and_reports_the_plan(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(15)
    sync(make_target(fake), "X", tids)
    assert sizes(fake, "X") == [5, 5, 5]
    new = fake.add_track(200, "1971-06-01")
    wanted = by_date(fake, tids + [new])
    snapshot, mark = copy.deepcopy(fake.playlists), fake.mark()
    messages = []

    with capture_events(lambda event: messages.append(event.message)):
        result = sync(make_target(fake), "X", wanted, execute=False)

    assert fake.writes_since(mark) == []
    assert fake.playlists == snapshot
    plan = result["arranged"]
    assert plan["created"] == 1 and plan["cascades"] == 3
    assert plan["adds"] >= 1 and plan["moves"] >= 1
    text = "\n".join(messages)
    for phrase in ("would add", "would move", "would cascade", "would create shard"):
        assert phrase in text
    assert any("would create shard" in m and "X (4)" in m for m in messages)


def test_move_tracks_wrapper_sends_the_position_request(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(4)
    pid = fake.seed_playlist("Y", tids)
    entries = [e["playlist_track_id"] for e in fake.playlists[pid]["tracks"]]
    target = make_target(fake)

    target.move_tracks(str(pid), [entries[2], entries[3]], 1)

    (method, endpoint, args), = fake.writes_since()
    assert (method, endpoint) == ("POST", "playlist/updateTracksPosition")
    assert args["playlist_id"] == str(pid)
    assert args["playlist_track_ids"] == f"{entries[2]},{entries[3]}"
    assert int(args["insert_before"]) == 1
    assert fake.ids(pid) == [tids[2], tids[3], tids[0], tids[1]]

    # insert_before counts positions as the list stood before the move
    target.move_tracks(str(pid), [entries[0]], 99)  # past the end -> to the end
    assert fake.ids(pid) == [tids[2], tids[3], tids[1], tids[0]]


def test_group_listing_hides_later_shards_and_sums_counts(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(12)
    sync(make_target(fake), "X", tids, description="My mix")
    target = make_target(fake)

    listed = target.list_playlists()
    assert set(listed) == {"x"}
    assert [p["name"] for p in target.browse_playlists()] == ["X"]
    group = listed["x"]
    assert len(group["_shards"]) == 3
    assert [s["_shard_n"] for s in group["_shards"]] == [1, 2, 3]
    assert group["tracks_count"] == 12 == target.playlist_count(group)
    assert group["_shard_cap"] is None
    assert target.playlist_name(group) == "X"
    assert "songmirror-shard" in fake.named("X")["description"]
    assert target.playlist_description(group) == "My mix"
    assert target.find_playlist(group["id"])["_shards"]

    pages, cursor = [], None
    while True:
        page, cursor = target.playlist_tracks_page(group, cursor)
        pages.extend(t["id"] for t in page)
        if cursor is None:
            break
    assert pages == tids


def test_update_details_keeps_the_marker_and_renames_shard_one_only(filled):
    fake, _tids = filled
    target = make_target(fake)
    group = target.list_playlists()["x"]
    marker = marker_line(fake.named("X"))
    other_names = [s["name"] for s in shards(fake, "X")[1:]]

    target.update_details(group, {"description": "New text"})
    assert fake.named("X")["description"] == f"New text\n\n{marker}"
    assert target.playlist_description(make_target(fake).list_playlists()["x"]) == "New text"

    target.update_details(group, {"name": "Renamed"})
    assert fake.named("Renamed")["id"] == group["id"]
    assert [s["name"] for s in shards(fake, "Renamed")[1:]] == other_names


def test_orphaned_later_shards_show_as_ordinary_playlists(filled):
    fake, _tids = filled
    del fake.playlists[shards(fake, "X")[0]["id"]]

    listed = make_target(fake).list_playlists()

    assert set(listed) == {"x (2)", "x (3)"}
    assert all("_shards" not in p for p in listed.values())


def test_an_under_cap_playlist_is_never_stamped(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(5)  # exactly the fill limit
    sync(make_target(fake), "Small", tids, description="Just a mix")

    assert sizes(fake, "Small") == [5]
    assert fake.named("Small")["description"] == "Just a mix"
    assert fake.writes_since(0, "playlist/update") == []
    assert fake.writes_since(0, "playlist/updateTracksPosition") == []
    assert len(fake.writes_since(0, "playlist/addTracks")) == 5

    mark = fake.mark()
    assert sync(make_target(fake), "Small", tids, description="Just a mix")["added"] == 0
    assert fake.writes_since(mark) == []


def test_an_under_cap_playlist_appends_out_of_order_tracks_without_moves(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(3)
    sync(make_target(fake), "Small", tids)
    new = fake.add_track(200, "1950-01-01")  # sorts before everything
    wanted = by_date(fake, tids + [new])
    assert wanted[0] == new
    mark = fake.mark()

    sync(make_target(fake), "Small", wanted)

    # Ranks only apply once a group has two or more shards (requirement 8).
    assert len(fake.writes_since(mark, "playlist/addTracks")) == 1
    assert fake.writes_since(mark, "playlist/updateTracksPosition") == []
    assert fake.writes_since(mark, "playlist/update") == []
    assert fake.ids(fake.named("Small")["id"]) == tids + [new]


def test_a_rejection_on_a_small_playlist_is_not_learned_as_a_cap(env):
    env.setenv("QOBUZ_PLAYLIST_CAP", "20")  # learning floor: 20 // 4 = 5 tracks
    fake = FakeQobuz(hard_cap=2)
    tids = fake.add_tracks(3)

    with pytest.raises(qobuz.QobuzRequestRejected):
        sync(make_target(fake), "Small", tids)  # the 3rd add is refused at 2 tracks

    assert len(fake.writes_since(0, "playlist/create")) == 1
    assert fake.ids(fake.named("Small")["id"]) == tids[:2]
    assert all("songmirror-shard" not in p["description"] for p in fake.playlists.values())


def test_a_cross_shard_duplicate_keeps_the_earliest_copy(filled):
    fake, tids = filled
    one, two, _three = shards(fake, "X")
    fake.inject(two["id"], tids[1])  # tids[1] is already in shard 1
    mark = fake.mark()

    result = sync(make_target(fake), "X", tids)

    assert tids[1] in fake.ids(one["id"])
    assert tids[1] not in fake.ids(two["id"])
    deletes = fake.writes_since(mark, "playlist/deleteTracks")
    assert [int(r[2]["playlist_id"]) for r in deletes] == [two["id"]]
    assert result["arranged"]["dedupe"] == 1
    assert logical(fake, "X") == tids


def test_a_zero_removal_budget_leaves_cross_shard_duplicates(filled):
    fake, tids = filled
    _one, two, _three = shards(fake, "X")
    fake.inject(two["id"], tids[1])
    mark = fake.mark()

    sync(make_target(fake), "X", tids, budget=0)

    assert fake.writes_since(mark, "playlist/deleteTracks") == []
    assert fake.ids(two["id"]).count(tids[1]) == 1


# --------------------------------------------------------------------------- #
# End to end through the real base.mirror_pair hook
# --------------------------------------------------------------------------- #

def _source(fake, tids, added):
    rows = []
    for tid in tids:
        meta = fake.catalog[tid]
        rows.append({"id": "sp" + tid, "name": meta["title"], "artists": [meta["artist"]],
                     "artist": meta["artist"], "duration_ms": meta["duration"] * 1000,
                     "isrc": f"USAAA{int(tid):07d}", "added_at": added[tid]})
    return rows


@pytest.fixture
def pipeline(env, tmp_path):
    """Deterministic resolution (source id -> qobuz id) and a real archive."""
    env.setattr(QobuzTarget, "resolve", lambda self, track, cache: (track["id"][2:], "search"))
    env.setattr(QobuzTarget, "prefetch", lambda self, tracks, cache, **kw: None)
    env.setattr(QobuzTarget, "_search", lambda self, query, limit=20: [])
    env.setattr(QobuzTarget, "expected_ids", lambda self, tracks, links, cache: {})
    env.setattr(QobuzTarget, "superseded_ids", lambda self, tracks, cache: {})
    env.setattr(QobuzTarget, "native_isrc_map", lambda self, cache: {})
    env.setattr(QobuzTarget, "validate_link", lambda self, track, tid, cache: (tid, "link"))
    songs = archive.connect(str(tmp_path / "archive.db"))
    yield songs
    songs.close()


def _mirror(fake, songs, sources):
    target = make_target(fake)
    playlist = target.list_playlists().get("x") or target.create({"name": "X", "description": ""})
    return mirror_pair(target, sources, {"name": "X"}, playlist, {"isrc": {}, "search": {}, "dirty": False},
                       songs, execute=True, max_removals=25, max_adds=200)


def test_mirror_pair_fills_shards_in_source_order_then_idles(pipeline):
    fake = FakeQobuz()
    tids = fake.add_tracks(12)
    # date added runs against source order, so only the hook's order can be right
    added = {tid: f"2024-01-{20 - i:02d}" for i, tid in enumerate(tids)}

    stats = _mirror(fake, pipeline, _source(fake, tids, added))

    assert stats["added"] == 12 and stats["clean"]
    assert sizes(fake, "X") == [5, 5, 2]
    assert logical(fake, "X") == tids
    assert fake.writes_since(0, "playlist/updateTracksPosition") == []

    mark = fake.mark()
    stats = _mirror(fake, pipeline, _source(fake, tids, added))
    assert (stats["added"], stats["removed"]) == (0, 0)
    assert fake.writes_since(mark) == []


def test_mirror_pair_inserts_a_mid_list_track_at_its_source_position(pipeline):
    fake = FakeQobuz()
    tids = fake.add_tracks(12)
    added = {tid: f"2024-01-{20 - i:02d}" for i, tid in enumerate(tids)}
    _mirror(fake, pipeline, _source(fake, tids, added))
    new = fake.add_track(200, "1971-06-01")
    added[new] = "2025-01-01"  # newest added, oldest-ish release
    wanted = by_date(fake, tids + [new])

    stats = _mirror(fake, pipeline, _source(fake, wanted, added))

    assert stats["added"] == 1 and stats["removed"] == 0
    assert sizes(fake, "X") == [5, 5, 3]
    assert logical(fake, "X") == wanted


# --------------------------------------------------------------------------- #
# Review follow-ups (PR #1)
# --------------------------------------------------------------------------- #

def _cache_ledger(songs, playlist_id):
    archive.set_playlist_detail_cache(songs, {"provider": "qobuz", "id": str(playlist_id),
                                              "name": "X", "tracks": []})
    assert archive.get_playlist_detail_cache(songs, "qobuz", str(playlist_id)) is not None


def test_a_dedupe_only_pass_drops_the_cached_playlist_ledger(pipeline):
    fake = FakeQobuz()
    tids = fake.add_tracks(12)
    added = {tid: "2024-01-01" for tid in tids}
    _mirror(fake, pipeline, _source(fake, tids, added))
    one, two, _three = shards(fake, "X")
    fake.inject(two["id"], tids[1])
    _cache_ledger(pipeline, one["id"])

    stats = _mirror(fake, pipeline, _source(fake, tids, added))

    assert (stats["added"], stats["removed"]) == (0, 0)  # only the hook wrote
    assert fake.ids(two["id"]).count(tids[1]) == 0
    assert archive.get_playlist_detail_cache(pipeline, "qobuz", str(one["id"])) is None


def test_a_hook_failure_after_a_delete_drops_the_cached_playlist_ledger(pipeline, monkeypatch):
    fake = FakeQobuz()
    tids = fake.add_tracks(12)
    added = {tid: "2024-01-01" for tid in tids}
    _mirror(fake, pipeline, _source(fake, tids, added))
    one, two, _three = shards(fake, "X")
    fake.inject(two["id"], tids[1])
    # an outdated marker makes the hook rewrite it after the dedupe delete; that write fails
    fake.playlists[two["id"]]["description"] = marker_line(two).replace(" n=2", " n=2 cap=9")
    _cache_ledger(pipeline, one["id"])
    monkeypatch.setattr(FakeQobuz, "_playlist_update",
                        lambda self, args: (_ for _ in ()).throw(Reject(400, "update refused")))

    with pytest.raises(qobuz.QobuzRequestRejected):
        _mirror(fake, pipeline, _source(fake, tids, added))

    assert fake.ids(two["id"]).count(tids[1]) == 0  # the delete landed before the failure
    assert archive.get_playlist_detail_cache(pipeline, "qobuz", str(one["id"])) is None


def test_making_a_public_group_private_changes_every_shard_and_later_shards(filled):
    fake, _tids = filled
    for shard in shards(fake, "X"):
        shard["is_public"] = True
    target = make_target(fake)
    group = target.list_playlists()["x"]
    target.playlist_tracks(group)  # the layout a sync pass would hold

    target.update_details(group, {"public": False})

    assert [s["is_public"] for s in shards(fake, "X")] == [False, False, False]
    target.add(group, fake.add_tracks(4, first=401))  # overflows into a new "X (4)"
    assert [s["name"] for s in shards(fake, "X")][-1] == "X (4)"
    assert [s["is_public"] for s in shards(fake, "X")] == [False] * 4


def test_a_visibility_change_reports_a_shard_it_could_not_update(filled):
    fake, _tids = filled
    one, two, three = shards(fake, "X")
    for shard in (one, two, three):
        shard["is_public"] = True
    target = make_target(fake)
    group = target.list_playlists()["x"]
    del fake.playlists[three["id"]]

    with pytest.raises(RuntimeError, match=r'1 shard\(s\): "X \(3\)"'):
        target.update_details(group, {"public": False})

    assert (one["is_public"], two["is_public"]) == (False, False)


def test_an_occurrence_removal_from_a_fresh_target_deletes_from_the_right_shard(filled):
    fake, tids = filled
    one, two, _three = shards(fake, "X")
    entry = next(e for e in two["tracks"] if str(e["id"]) == tids[6])
    target = make_target(fake)  # the playlist inspector's path: no tracks read first
    group = target.find_playlist(str(one["id"]))
    mark = fake.mark()

    target.remove_occurrence(group, tids[6], str(entry["playlist_track_id"]))

    deletes = fake.writes_since(mark, "playlist/deleteTracks")
    assert [int(r[2]["playlist_id"]) for r in deletes] == [two["id"]]
    assert logical(fake, "X") == [t for t in tids if t != tids[6]]


def test_an_occurrence_removal_on_an_ordinary_playlist_stays_a_single_request(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(3)
    pid = fake.seed_playlist("Plain", tids)
    target = make_target(fake)
    playlist = target.find_playlist(str(pid))
    entry = fake.playlists[pid]["tracks"][1]
    mark = fake.mark()

    target.remove_occurrence(playlist, tids[1], str(entry["playlist_track_id"]))

    assert [r[:2] for r in fake.requests[mark:]] == [("POST", "playlist/deleteTracks")]
    assert fake.ids(pid) == [tids[0], tids[2]]


def test_a_removal_follows_a_track_the_same_pass_cascaded_into_the_next_shard(filled):
    fake, tids = filled
    new = fake.add_track(200, "1971-06-01")  # sorts into full shard 1 ...
    gone = tids[4]  # ... whose last track is also removed at the source
    wanted = [t for t in by_date(fake, tids + [new]) if t != gone]

    result = sync(make_target(fake), "X", wanted)

    assert (result["added"], result["removed"]) == (1, 1)
    assert gone not in logical(fake, "X")
    assert logical(fake, "X") == wanted
    assert sizes(fake, "X") == [5, 4, 3]

    mark = fake.mark()
    assert sync(make_target(fake), "X", wanted)["removed"] == 0
    assert fake.writes_since(mark) == []


@pytest.mark.parametrize("execute", [True, False])
def test_an_insert_that_creates_shard_two_lands_at_its_source_position(env, execute):
    fake = FakeQobuz()
    tids = fake.add_tracks(5)  # exactly the fill limit, one shard
    sync(make_target(fake), "X", tids)
    new = fake.add_track(200, "1971-06-01")
    wanted = by_date(fake, tids + [new])
    assert wanted.index(new) == 2
    messages = []

    with capture_events(lambda event: messages.append(event.message)):
        sync(make_target(fake), "X", wanted, execute=execute)

    if not execute:
        assert any(f'would add {new} to "X" at 3' in m for m in messages)
        return
    assert [s["name"] for s in shards(fake, "X")] == ["X", "X (2)"]
    assert logical(fake, "X") == wanted
    assert sizes(fake, "X") == [5, 1]
    mark = fake.mark()
    assert sync(make_target(fake), "X", wanted)["added"] == 0
    assert fake.writes_since(mark) == []


def test_a_retry_after_a_failed_move_places_the_track_at_its_source_position(filled, monkeypatch):
    fake, tids = filled
    new = fake.add_track(200, "1971-06-01")
    wanted = by_date(fake, tids + [new])
    real_move = FakeQobuz._playlist_updateTracksPosition

    def move_fails_for_new(self, args):
        by_entry = {str(e["playlist_track_id"]): str(e["id"]) for e in self._playlist(args)["tracks"]}
        if by_entry.get(str(args["playlist_track_ids"])) == new:
            raise Reject(503, "temporarily unavailable")
        return real_move(self, args)

    monkeypatch.setattr(FakeQobuz, "_playlist_updateTracksPosition", move_fails_for_new)
    with pytest.raises(qobuz.TargetTransientError):
        sync(make_target(fake), "X", wanted)  # the add of `new` lands, its move does not
    monkeypatch.setattr(FakeQobuz, "_playlist_updateTracksPosition", real_move)

    sync(make_target(fake), "X", wanted)

    assert logical(fake, "X") == wanted
    mark = fake.mark()
    assert sync(make_target(fake), "X", wanted)["added"] == 0
    assert fake.writes_since(mark) == []


# --------------------------------------------------------------------------- #
# Review follow-ups, second round (PR #1)
# --------------------------------------------------------------------------- #

def test_an_empty_source_holds_cross_shard_dedupe_deletes_too(pipeline):
    fake = FakeQobuz()
    tids = fake.add_tracks(12)
    added = {tid: "2024-01-01" for tid in tids}
    _mirror(fake, pipeline, _source(fake, tids, added))
    _one, two, _three = shards(fake, "X")
    fake.inject(two["id"], tids[1])
    mark = fake.mark()

    stats = _mirror(fake, pipeline, [])  # the source read back empty; max_removals is 25

    assert stats["removed"] == 0
    assert fake.writes_since(mark, "playlist/deleteTracks") == []
    assert fake.ids(two["id"]).count(tids[1]) == 1


def test_a_partly_failed_privacy_change_reads_as_mixed_and_can_be_retried(filled, monkeypatch):
    fake, _tids = filled
    one, two, three = shards(fake, "X")
    for shard in (one, two, three):
        shard["is_public"] = True
    real_update = FakeQobuz._playlist_update
    failing = {three["id"]}

    def update(self, args):
        if int(args["playlist_id"]) in failing:
            failing.clear()
            raise Reject(400, "update refused")
        return real_update(self, args)

    monkeypatch.setattr(FakeQobuz, "_playlist_update", update)
    with pytest.raises(RuntimeError, match="old visibility"):
        make_target(fake).update_details(make_target(fake).list_playlists()["x"], {"public": False})
    assert (one["is_public"], two["is_public"], three["is_public"]) == (False, False, True)

    target = make_target(fake)  # the user reopens the playlist: a fresh listing
    group = target.list_playlists()["x"]
    assert target.playlist_public(group) is None  # not "Private": shard 3 is still public
    mark = fake.mark()
    target.update_details(group, {"public": False})

    assert [s["is_public"] for s in shards(fake, "X")] == [False, False, False]
    sent = [r[2]["is_public"] for r in fake.writes_since(mark, "playlist/update")]
    assert sent and set(sent) == {"false"}  # shard 1 is never republished


def test_rejected_tracks_that_keep_one_shard_leave_an_append_only_result(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(3)
    sync(make_target(fake), "S", tids)
    new = fake.add_track(200, "1950-01-01")  # sorts before everything
    gone = [fake.add_track(301, "2030-01-01"), fake.add_track(302, "2031-01-01")]
    fake.unavailable.update(gone)
    wanted = [new] + tids + gone  # 3 + 3 > 5 predicts shard 2, but two adds are refused

    sync(make_target(fake), "S", wanted)

    assert [s["name"] for s in shards(fake, "S")] == ["S"]
    assert fake.ids(fake.named("S")["id"]) == tids + [new]
    mark = fake.mark()
    sync(make_target(fake), "S", wanted)
    assert fake.writes_since(mark, "playlist/updateTracksPosition") == []
    assert fake.ids(fake.named("S")["id"]) == tids + [new]


def test_a_track_already_in_another_shard_is_not_added_again(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(6)
    target = make_target(fake)
    playlist = target.create({"name": "X", "description": ""})

    results = [target.add(playlist, [tid]) for tid in tids[:5] + [tids[0], tids[5]]]  # one id per call

    assert results[5] == [tids[0]]  # accepted as present, like the single-playlist add
    assert sizes(fake, "X") == [5, 1]
    assert logical(fake, "X") == tids


def test_a_learned_lower_capacity_places_a_mid_list_insert_by_source_rank(env):
    fake = FakeQobuz(hard_cap=3)  # configured cap is 5, Qobuz really allows 3
    tids = fake.add_tracks(3)
    sync(make_target(fake), "X", tids)
    new = fake.add_track(200, "1967-06-01")
    wanted = by_date(fake, tids + [new])
    assert wanted.index(new) == 1

    sync(make_target(fake), "X", wanted)

    assert sizes(fake, "X") == [3, 1]
    assert logical(fake, "X") == wanted
    mark = fake.mark()
    assert sync(make_target(fake), "X", wanted)["added"] == 0
    assert fake.writes_since(mark) == []


def test_a_positioned_add_whose_entry_cannot_be_read_back_is_undone(filled, monkeypatch):
    fake, tids = filled
    one = shards(fake, "X")[0]
    new = fake.add_track(200, "1971-06-01")
    wanted = by_date(fake, tids + [new])
    real_get = FakeQobuz._playlist_get

    def tail_read_fails(self, args):  # the read-back after the add of `new` (shard 1 holds 4)
        if int(args["playlist_id"]) == one["id"] and str(args.get("offset")) == "4":
            raise Reject(503, "temporarily unavailable")
        return real_get(self, args)

    monkeypatch.setattr(qobuz.time, "sleep", lambda *_: None)
    monkeypatch.setattr(FakeQobuz, "_playlist_get", tail_read_fails)
    with pytest.raises(qobuz.TargetTransientError):
        sync(make_target(fake), "X", wanted)  # the add of `new` lands, its read-back does not
    assert new not in logical(fake, "X")
    monkeypatch.setattr(FakeQobuz, "_playlist_get", real_get)

    sync(make_target(fake), "X", wanted)

    assert logical(fake, "X") == wanted
    mark = fake.mark()
    assert sync(make_target(fake), "X", wanted)["added"] == 0
    assert fake.writes_since(mark) == []


# --------------------------------------------------------------------------- #
# Review follow-ups, third round (PR #1)
# --------------------------------------------------------------------------- #

def test_an_out_of_order_under_cap_playlist_is_reordered_when_it_becomes_sharded(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(3)
    sync(make_target(fake), "X", tids)
    new = fake.add_track(200, "1950-01-01")  # sorts before everything
    sync(make_target(fake), "X", [new] + tids)  # under the cap: appended, not moved
    assert fake.ids(fake.named("X")["id"]) == tids + [new]
    more = [fake.add_track(301, "2030-01-01"), fake.add_track(302, "2031-01-01")]
    wanted = [new] + tids + more

    sync(make_target(fake), "X", wanted)  # 4 + 2 > 5: the group becomes sharded

    assert sizes(fake, "X") == [5, 1]
    assert logical(fake, "X") == wanted
    mark = fake.mark()
    assert sync(make_target(fake), "X", wanted)["added"] == 0
    assert fake.writes_since(mark) == []


def test_a_refused_add_does_not_leave_an_empty_new_shard(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(5)
    sync(make_target(fake), "X", tids, description="Just a mix")
    gone = fake.add_track(301, "2030-01-01")
    fake.unavailable.add(gone)
    mark = fake.mark()

    sync(make_target(fake), "X", tids + [gone])  # shard 2 is created, then the add is refused

    assert len(fake.writes_since(mark, "playlist/create")) == 1
    assert [p["name"] for p in fake.playlists.values()] == ["X"]
    assert fake.named("X")["description"] == "Just a mix"
    assert fake.ids(fake.named("X")["id"]) == tids


def test_a_split_that_accepts_nothing_leaves_the_existing_order_alone(env):
    fake = FakeQobuz()
    tids = fake.add_tracks(4)
    sync(make_target(fake), "X", tids)
    new = fake.add_track(200, "1950-01-01")  # sorts before everything
    sync(make_target(fake), "X", [new] + tids)  # under the cap: appended at the end
    before = fake.ids(fake.named("X")["id"])
    assert before == tids + [new]
    gone = fake.add_track(301, "2030-01-01")
    fake.unavailable.add(gone)

    sync(make_target(fake), "X", [new] + tids + [gone])  # shard 2 attempted, the add refused

    assert [p["name"] for p in fake.playlists.values()] == ["X"]
    assert fake.ids(fake.named("X")["id"]) == before

"""Qobuz playlist peer through its first-party web API.

The signed-in web-player token is used only for catalog metadata and playlist
changes; stream/file-url endpoints are deliberately not part of this adapter.
Approved partner credentials remain a backward-compatible fallback.
"""

import copy
import datetime
import math
import os
import random
import re
import time

import requests

from ...qobuz_web import parse_web_request
from ..config import REQUEST_TIMEOUT, polite_sleep, required_env
from ..logs import log_note, log_remove, log_warn
from ..matching import (
    FUZZY_THRESHOLD,
    _artist_similarity,
    creative_version_markers,
    loose_name,
    normalize_text,
    recording_metadata_compatible,
    romanized,
    score_candidate,
    track_key,
)
from .base import MirrorTarget, TargetAuthError, TargetTransientError
from .provider_utils import best_candidate, compatible_isrc_candidates, source_playlist_details, title_with_version

API = "https://www.qobuz.com/api.json/0.2"


def _positive_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return value if math.isfinite(value) and value > 0 else 0


def _resolution_rank(candidate):
    """Sort key `(bit_depth, sampling_rate, hires flag)` for one candidate.

    It orders editions of one recording; it says nothing about whether two
    candidates are the same recording. Missing or malformed data ranks lowest.
    """
    return (
        _positive_number(candidate.get("bit_depth")),
        _positive_number(candidate.get("sampling_rate")),
        1 if candidate.get("hires") is True else 0,
    )


def _score(track, candidate):
    """`(score, acceptable)` for a candidate, as `best_candidate` computes it."""
    if candidate.get("streamable") is False:
        return 0.0, False
    return score_candidate(
        track.get("name", ""),
        track.get("artists") or [track.get("artist", "")],
        track.get("duration_ms"),
        candidate.get("name", ""),
        candidate.get("artist", ""),
        candidate.get("duration_ms"),
    )


def _quality_record(candidate, via=None, superseded_id=None, album=None, base=None):
    record = {
        "id": str(candidate["id"]),
        "bit_depth": candidate.get("bit_depth"),
        "sampling_rate": candidate.get("sampling_rate"),
        "hires": candidate.get("hires"),
        "isrc": candidate.get("isrc"),
    }
    if via:
        record["via"] = via
    if superseded_id is not None:
        record["superseded_id"] = str(superseded_id)
    if album is not None:
        record["album"] = album
    if base is not None:
        record["base"] = base
    return record


def _remember_quality(cache, key, candidate, *, via=None, superseded_id=None, album=None, base=None):
    """Record the edition chosen for `key`; mark dirty only on a real change."""
    quality = cache.setdefault("quality", {})
    if candidate is None:
        if quality.pop(key, None) is not None:
            cache["dirty"] = True
        return
    record = _quality_record(candidate, via, superseded_id, album, base)
    if quality.get(key) != record:
        quality[key] = record
        cache["dirty"] = True


def _artist_name(track):
    performer = track.get("performer") or {}
    if performer.get("name"):
        return performer["name"]
    album = track.get("album") or {}
    artist = album.get("artist") or {}
    return artist.get("name") or track.get("performers") or ""


def _quality_field(album, track, field):
    """Quality metadata is on the album object, sometimes repeated on the track."""
    for source in (album, track):
        value = source.get(field)
        if value is not None:
            return value
    return None


def _normalized_track(track):
    artist = _artist_name(track)
    duration = track.get("duration")
    album = track.get("album") or {}
    album_image = album.get("image") or {}
    if isinstance(album_image, dict):
        image = album_image.get("small") or album_image.get("thumbnail") or album_image.get("large") or ""
    else:
        image = album_image if isinstance(album_image, str) else ""
    return {
        "id": str(track.get("id")) if track.get("id") is not None else None,
        "relationship_id": track.get("playlist_track_id"),
        "name": title_with_version(track.get("title"), track.get("version")),
        "artist": artist,
        "artists": [artist] if artist else [""],
        "album": album.get("title"),
        "album_position": track.get("track_number"),
        "duration_ms": int(duration * 1000) if isinstance(duration, (int, float)) else None,
        "isrc": track.get("isrc"),
        "bit_depth": _quality_field(album, track, "maximum_bit_depth"),
        "sampling_rate": _quality_field(album, track, "maximum_sampling_rate"),
        "hires": _quality_field(album, track, "hires"),
        "added_at": str(track.get("favorited_at") or track.get("created_at") or ""),
        "image": image,
        "release_date": album.get("release_date_original") or None,
    }


def _flag(value):
    return "true" if value else "false"


def _available(track):
    """Qobuz search still lists tracks the account can't play (region or
    rights). Those can't be added to a playlist, so they never count as a match."""
    return track.get("streamable") is not False and track.get("displayable") is not False


UPGRADE_RECHECK_DAYS = 30
UPGRADE_DURATION_TOLERANCE_MS = 4000

_NOISE_KEYWORD = re.compile(r"remaster(?:ed)?|deluxe|anniversary|expanded|edition|reissue")
_NOISE_FILLER = re.compile(
    r"remaster(?:ed)?|deluxe|anniversary|expanded|edition|reissue|version|\d{4}|\d+(?:st|nd|rd|th)")
_BRACKET_GROUP = re.compile(r"\s*[\(\[]([^()\[\]]*)[\)\]]")
_DASH_SUFFIX = re.compile(r"\s+[-–—]\s+([^-–—]+)$")
# Albums that hold a different performance of the song, not a remaster of it.
_ALBUM_MARKER = re.compile(
    r"\b(?:live|acoustic|unplugged|demos?|sessions?|instrumental|karaoke|remix|"
    r"re[- ]?record(?:ed|ing)?|taylor[’']?s version|songs of surrender)\b",
    re.IGNORECASE,
)


def _today():
    return datetime.date.today()


def _is_noise(text):
    lowered = str(text).casefold()
    if not _NOISE_KEYWORD.search(lowered):
        return False
    return not re.sub(r"[\W_]+", "", _NOISE_FILLER.sub(" ", lowered))


def _strip_noise(title):
    """Drop remaster/reissue decoration that does not change the recording."""
    title = _BRACKET_GROUP.sub(lambda m: "" if _is_noise(m.group(1)) else m.group(0), str(title or ""))
    return _DASH_SUFFIX.sub(lambda m: "" if _is_noise(m.group(1)) else m.group(0), title).strip()


def _album_markers(album):
    if isinstance(album, dict):
        album = album.get("title")
    return {re.sub(r"[- ’']", "", m.casefold()) for m in _ALBUM_MARKER.findall(str(album or ""))}


def _is_hires(candidate):
    return candidate.get("hires") is True or _positive_number(candidate.get("bit_depth")) > 16


def _upgrade_eligible(track, pick, candidate):
    """Whether `candidate` is a remaster or reissue of the recording `track` names."""
    if not candidate.get("id") or not _available(candidate):
        return False
    if _resolution_rank(candidate) <= _resolution_rank(pick):
        return False
    primary = (track.get("artists") or [track.get("artist", "")])[0]
    if _artist_similarity({"artists": [primary]}, {"artist": candidate.get("artist")}) < FUZZY_THRESHOLD:
        return False
    duration, candidate_duration = _positive_number(track.get("duration_ms")), _positive_number(
        candidate.get("duration_ms"))
    if not duration or not candidate_duration:
        return False
    if abs(duration - candidate_duration) > UPGRADE_DURATION_TOLERANCE_MS:
        return False
    source_title, candidate_title = _strip_noise(track.get("name")), _strip_noise(candidate.get("name"))
    stripped_track, stripped_candidate = {**track, "name": source_title}, {**candidate, "name": candidate_title}
    if not _score(stripped_track, stripped_candidate)[1] or not recording_metadata_compatible(
            stripped_track, stripped_candidate):
        return False
    if loose_name(source_title) != loose_name(candidate_title):
        return False
    if creative_version_markers(candidate_title) - creative_version_markers(source_title):
        return False
    return not (_album_markers(candidate.get("album")) - _album_markers(track.get("album")))


class QobuzRequestRejected(RuntimeError):
    """Qobuz refused a request with a 4xx that isn't auth or rate limiting."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _error_message(response):
    try:
        body = response.json()
    except ValueError:
        return (response.text or "").strip()[:200]
    if isinstance(body, dict):
        return str(body.get("message") or body.get("error") or "").strip()
    return ""


# --- Playlist sharding: one logical playlist spread over several Qobuz playlists.
# Each shard of a group of two or more carries a marker line in its description.
_MARKER = re.compile(r"songmirror-shard group=(\S+) n=(\d+)(?: cap=(\d+))?")
_UPDATED = re.compile(r"\s*\(updated [^)]*\)\s*$")


def _env_int(name, default, minimum):
    try:
        value = int(os.getenv(name, ""))
    except ValueError:
        return default
    return value if value >= minimum else default


def _parse_marker(description):
    """(group, n, learned cap or None) from a description, or None."""
    match = _MARKER.search(description or "")
    if not match:
        return None
    return match.group(1), int(match.group(2)), int(match.group(3)) if match.group(3) else None


def _marker_line(description):
    return next((line.strip() for line in str(description or "").splitlines() if _MARKER.search(line)), None)


def _strip_marker(description):
    kept = [line for line in str(description or "").splitlines() if not _MARKER.search(line)]
    return "\n".join(kept).rstrip()


def _years_range(entries):
    years = sorted(int(str(e.get("release_date"))[:4]) for e in entries
                   if str(e.get("release_date") or "")[:4].isdigit())
    if not years:
        return ""
    return str(years[0]) if years[0] == years[-1] else f"{years[0]}-{years[-1]}"


def _format_marker(group, n, cap, years, today):
    line = f"songmirror-shard group={group} n={n}" + (f" cap={cap}" if cap else "")
    return line + (f" · {years}" if years else "") + f" (updated {today.isoformat()})"


def _same_marker(current, wanted):
    """Markers are equal when only the `(updated ...)` date differs."""
    return current is not None and _UPDATED.sub("", current) == _UPDATED.sub("", wanted)


def _tag_entries(rows, shard_id):
    for row in rows:
        row["_shard_id"] = str(shard_id)
    return rows


def _collapse_shards(playlists):
    """Hide shards 2..N behind their shard 1; unmarked playlists pass through."""
    by_id = {str(p.get("id")): p for p in playlists}
    members, claimed = {}, set()
    for playlist in playlists:
        marker = _parse_marker(playlist.get("description"))
        if marker and marker[1] >= 2 and marker[0] in by_id and marker[0] != str(playlist.get("id")):
            members.setdefault(marker[0], []).append((marker[1], str(playlist.get("id")), playlist))
            claimed.add(id(playlist))
    out = []
    for playlist in playlists:
        rows = members.get(str(playlist.get("id")))
        if rows:
            shards = [{**playlist, "_shard_n": 1}]
            shards += [{**row, "_shard_n": n} for n, _id, row in sorted(rows, key=lambda r: r[:2])]
            counts = [shard.get("tracks_count") for shard in shards]
            own = _parse_marker(playlist.get("description"))
            # Mixed visibility (a partly failed change) reads as unknown, so the editor
            # offers both choices again instead of showing shard 1's value as settled.
            mixed = len({shard.get("is_public") for shard in shards}) > 1
            out.append({**playlist, "_shards": shards, "_shard_cap": own[2] if own else None,
                        "tracks_count": None if None in counts else sum(counts),
                        "is_public": None if mixed else playlist.get("is_public")})
        elif id(playlist) not in claimed:
            out.append(playlist)
    return out


class QobuzTarget(MirrorTarget):
    name = "Qobuz"
    tag = "qobuz"
    source = "qobuz"
    transfer_batch_size = 1  # Each playlist/addTracks request acknowledges one track.
    replay_chronology = None
    stable_occurrence_ids = True
    favorite_tracks_name = "Favorite Tracks"
    _cap = 2000
    _headroom = 25

    @classmethod
    def resolve_cache_path(cls, opts=None):
        return os.getenv("QOBUZ_CACHE_FILE", "qobuz_resolve_cache.json")

    def __init__(self):
        self.cache_file = self.resolve_cache_path()
        self._cap = _env_int("QOBUZ_PLAYLIST_CAP", 2000, 1)
        self._headroom = _env_int("QOBUZ_PLAYLIST_HEADROOM", 25, 0)
        self._layouts = {}
        self._ranks = {}
        web_request = (os.getenv("QOBUZ_WEB_REQUEST") or "").strip()
        self._browser_mode = bool(web_request)
        if web_request:
            try:
                credentials = parse_web_request(web_request)
            except ValueError as exc:
                raise RuntimeError(f"Invalid QOBUZ_WEB_REQUEST: {exc}") from exc
            self._app_id = credentials["app_id"]
            self._user_token = credentials["user_auth_token"]
            self._user_id = credentials.get("user_id")
        else:
            # Backward-compatible approved partner configuration.
            self._app_id = required_env("QOBUZ_APP_ID")
            self._user_token = required_env("QOBUZ_USER_AUTH_TOKEN")
            self._user_id = required_env("QOBUZ_USER_ID")
        self._session = requests.Session()

    def _request(self, method, endpoint, *, params=None):
        query = dict(params or {})
        url = endpoint if str(endpoint).startswith("http") else f"{API}/{str(endpoint).lstrip('/')}"
        short = url.split("?", 1)[0].removeprefix(API + "/")
        if self._browser_mode:
            headers = {"X-App-Id": self._app_id, "X-User-Auth-Token": self._user_token}
            request_args = {"params": query} if method == "GET" else {"data": query}
        else:
            headers = None
            query.update({"app_id": self._app_id, "user_auth_token": self._user_token})
            request_args = {"params": query}
        attempts = 4
        for attempt in range(attempts):
            try:
                response = self._session.request(
                    method,
                    url,
                    **request_args,
                    headers=headers,
                    timeout=REQUEST_TIMEOUT,
                )
            except requests.RequestException as exc:
                if method == "GET" and attempt < attempts - 1:
                    time.sleep(min(2**attempt, 12) + random.uniform(0, 1))
                    continue
                raise TargetTransientError(
                    f"Qobuz transport failure for {method} {short}."
                ) from None
            if response.status_code == 429:
                if attempt < attempts - 1:
                    time.sleep(float(response.headers.get("Retry-After") or 2**attempt) + random.uniform(0.5, 1.5))
                    continue
                raise TargetTransientError(f"Qobuz kept returning HTTP 429 for {method} {short}")
            if response.status_code in (401, 403):
                raise TargetAuthError(
                    f"Qobuz rejected the web API session ({response.status_code}); reconnect Qobuz in Accounts."
                )
            if response.status_code >= 500:
                if method == "GET" and attempt < attempts - 1:
                    time.sleep(min(2**attempt, 12) + random.uniform(0, 1))
                    continue
                raise TargetTransientError(
                    f"Qobuz kept returning HTTP {response.status_code} for {method} {short}"
                )
            if response.status_code >= 400:
                detail = _error_message(response) or response.reason or "no details"
                raise QobuzRequestRejected(
                    response.status_code,
                    f"Qobuz returned HTTP {response.status_code} for {method} {short}: {detail}",
                )
            body = response.json()
            if isinstance(body, dict) and body.get("code") and body.get("message"):
                code, message = body.get("code"), body.get("message")
                code_text = str(code)
                if code_text.startswith("5"):
                    raise TargetTransientError(f"Qobuz API temporary failure ({message}).")
                if code_text.startswith("4"):
                    raise TargetAuthError(f"Qobuz API rejected the credentials ({message}).")
                raise RuntimeError(f"Qobuz API error {code}: {message}")
            return body
        raise TargetTransientError("Qobuz request retry budget exhausted")

    def list_playlists(self):
        return self._first_playlists_by_name(self.browse_playlists())

    def browse_playlists(self):
        """The account's playlists with each shard group collapsed into one row."""
        return _collapse_shards(self._user_playlists())

    def _user_playlists(self):
        out, offset = [], 0
        while True:
            params = {"limit": 100, "offset": offset}
            if self._user_id:
                params["user_id"] = self._user_id
            body = self._request(
                "GET", "playlist/getUserPlaylists", params=params
            )
            container = body.get("playlists") or body
            items = container.get("items") or []
            for playlist in items:
                image = playlist.get("image_rectangle") or playlist.get("image")
                if image and not playlist.get("images"):
                    playlist = {**playlist, "images": [{"url": image}]}
                if (playlist.get("name") or "").strip():
                    out.append(playlist)
            offset += len(items)
            total = container.get("total")
            if total is not None:
                total = int(total)
                if offset >= total:
                    return out
                if not items:
                    raise RuntimeError(
                        f"Qobuz playlist listing incomplete: stopped at {offset} of {total}"
                    )
            elif not items or len(items) < 100:
                return out

    @classmethod
    def creates_public_playlists(cls):
        return True

    @classmethod
    def editable_details(cls):
        return frozenset({"name", "description", "public"})

    def update_details(self, playlist, changes):
        params = {"playlist_id": str(self.playlist_id(playlist))}
        params.update({key: changes[key] for key in ("name", "description") if key in changes})
        marker = _marker_line(playlist.get("description"))
        if "description" in changes and marker:
            text = _strip_marker(changes["description"])
            params["description"] = f"{text}\n\n{marker}" if text else marker
            lay = getattr(self, "_layouts", {}).get(str(self.playlist_id(playlist)))
            if lay:
                lay["shards"][0]["description"] = params["description"]
        if "public" in changes:
            params["is_public"] = _flag(changes["public"])
        self._request("POST", "playlist/update", params=params)
        if "public" in changes:
            self._update_shard_visibility(playlist, bool(changes["public"]))

    def _update_shard_visibility(self, playlist, public):
        """Give shards 2..N the visibility just set on shard 1, and remember it for new shards."""
        lay = self._layout_map().get(str(self.playlist_id(playlist)))
        if lay:
            lay["public"] = public
        failed = []
        for shard in (playlist.get("_shards") or [])[1:]:
            try:
                self._request("POST", "playlist/update",
                              params={"playlist_id": str(shard["id"]), "is_public": _flag(public)})
            except Exception as exc:
                failed.append(f'"{shard.get("name")}" ({exc})')
        if failed:
            raise RuntimeError(f"Qobuz kept the old visibility on {len(failed)} shard(s): {'; '.join(failed)}")

    def playlist_public(self, playlist):
        public = playlist.get("is_public")
        return public if isinstance(public, bool) else None

    def create(self, source_playlist):
        name, description = source_playlist_details(source_playlist)
        public = _flag(self._create_public(source_playlist))
        playlist = self._request(
            "POST", "playlist/create", params={"name": name, "description": description, "is_public": public}
        )
        polite_sleep(0.4)
        if isinstance(playlist, dict) and playlist.get("id") is not None:
            self._remember_layout(playlist, [(playlist, [])])
        return playlist

    def fetch_playlist(self, playlist_id):
        """A playlist by id, public ones included. `playlist/get` is not scoped
        to the caller's own playlists."""
        try:
            playlist = self._request(
                "GET", "playlist/get", params={"playlist_id": str(playlist_id)})
        except Exception:
            return None
        return playlist if isinstance(playlist, dict) and playlist.get("id") is not None else None

    @staticmethod
    def playlist_page_reference(playlist_id, expected_count=None):
        return {
            "id": str(playlist_id),
            "name": "",
            "description": "",
            "tracks_count": expected_count,
        }

    def playlist_tracks_page(self, playlist, cursor=None):
        try:
            offset = 0 if cursor is None else int(cursor)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Qobuz playlist cursor is not a valid offset") from exc
        if offset < 0:
            raise RuntimeError("Qobuz playlist cursor is not a valid offset")
        if playlist.get("_shards"):
            return self._sharded_page(playlist["_shards"], offset)
        return self._page(playlist["id"], offset)

    def _sharded_page(self, shards, offset):
        """One page of a group, addressed by an offset across its concatenated shards."""
        start = 0
        for shard in shards:
            count = shard.get("tracks_count") or 0
            if offset < start + count:
                rows, cursor = self._page(shard["id"], offset - start)
                rows = _tag_entries(rows, shard["id"])
                if cursor is None and shard is not shards[-1]:
                    cursor = str(start + count)
                elif cursor is not None:
                    cursor = str(start + int(cursor))
                return rows, cursor
            start += count
        return [], None

    def _page(self, playlist_id, offset):
        body = self._request(
            "GET",
            "playlist/get",
            params={
                "playlist_id": playlist_id,
                "extra": "tracks",
                "limit": 20,
                "offset": offset,
            },
        )
        container = body.get("tracks") or {}
        items = container.get("items") or []
        if any(track.get("id") is None for track in items):
            raise RuntimeError(
                "Qobuz playlist read incomplete: a playlist item is missing its track id"
            )
        next_offset = offset + len(items)
        total = container.get("total")
        if total is not None:
            total = int(total)
            if not items and next_offset < total:
                raise RuntimeError(
                    f"Qobuz playlist read incomplete: stopped at {offset} of {total} tracks"
                )
            next_cursor = str(next_offset) if next_offset < total else None
        else:
            next_cursor = str(next_offset) if len(items) == 20 else None
        return [_normalized_track(track) for track in items], next_cursor

    def playlist_tracks(self, playlist):
        """Every track of the playlist; a shard group reads as its shards concatenated.
        The shard layout is remembered for the writes that follow."""
        shards = playlist.get("_shards")
        if not shards:
            tracks = self._read_shard(playlist["id"])
            self._remember_layout(playlist, [(playlist, tracks)])
            return tracks
        rows = [(shard, _tag_entries(self._read_shard(shard["id"]), shard["id"])) for shard in shards]
        self._remember_layout(playlist, rows)
        return [track for _shard, tracks in rows for track in tracks]

    def _remember_layout(self, playlist, rows):
        marker = _parse_marker(playlist.get("description"))
        shards = [{"id": str(shard["id"]), "name": shard.get("name", ""), "n": shard.get("_shard_n") or 1,
                   "description": shard.get("description") or "", "entries": list(tracks)}
                  for shard, tracks in rows]
        self._layout_map()[str(playlist["id"])] = {
            "cap": playlist.get("_shard_cap") or (marker[2] if marker else None),
            "public": playlist.get("is_public"), "shards": shards, "dry": False,
            "stats": {"adds": 0, "moves": 0, "cascades": 0, "created": 0, "dedupe": 0}}

    def _layout_map(self):
        return self.__dict__.setdefault("_layouts", {})

    def _read_shard(self, playlist_id, offset=0, limit=100):
        tracks = []
        while True:
            body = self._request(
                "GET",
                "playlist/get",
                params={"playlist_id": playlist_id, "extra": "tracks", "limit": limit, "offset": offset},
            )
            container = body.get("tracks") or {}
            items = container.get("items") or []
            if any(track.get("id") is None for track in items):
                raise RuntimeError(
                    "Qobuz playlist read incomplete: a playlist item is missing its track id"
                )
            tracks.extend(_normalized_track(track) for track in items)
            offset += len(items)
            total = container.get("total")
            if total is not None:
                total = int(total)
                if offset >= total:
                    return tracks
                if not items:
                    raise RuntimeError(
                        f"Qobuz playlist read incomplete: stopped at {offset} of {total} tracks"
                    )
            elif not items or len(items) < limit:
                return tracks

    def favorite_tracks(self):
        tracks, offset = [], 0
        while True:
            body = self._request(
                "GET",
                "favorite/getUserFavorites",
                params={"type": "tracks", "limit": 100, "offset": offset},
            )
            container = body.get("tracks") or {}
            items = container.get("items") or []
            tracks.extend(_normalized_track(track) for track in items if track.get("id") is not None)
            offset += len(items)
            total = container.get("total")
            if total is not None:
                if offset >= int(total):
                    return tracks
                if not items:
                    raise RuntimeError(
                        f"Qobuz favorites read incomplete: stopped at {offset} of {int(total)} tracks"
                    )
            elif not items or len(items) < 100:
                return tracks

    def add_favorite_tracks(self, target_ids):
        for target_id in target_ids:
            self._request(
                "POST",
                "favorite/create",
                params={"track_ids": str(target_id)},
            )
            polite_sleep(0.3)

    def remove_favorite_track(self, track):
        target_id = self.track_id(track)
        if not target_id:
            return
        self._request(
            "POST",
            "favorite/delete",
            params={"track_ids": target_id},
        )
        polite_sleep(0.3)

    def track_id(self, track):
        return str(track.get("id")) if track.get("id") is not None else None

    def playlist_count(self, playlist):
        shards = playlist.get("_shards")
        if shards:
            counts = [shard.get("tracks_count") for shard in shards]
            return None if None in counts else sum(counts)
        return playlist.get("tracks_count")

    def playlist_name(self, playlist):
        return playlist.get("name", "")

    def playlist_description(self, playlist):
        """The user's description; the shard marker line is internal and hidden."""
        description = playlist.get("description", "") or ""
        return _strip_marker(description) if _marker_line(description) else description

    def _search(self, query, limit=20):
        body = self._request("GET", "catalog/search", params={"query": query, "type": "tracks", "limit": limit})
        items = (body.get("tracks") or {}).get("items") or []
        return [_normalized_track(track) for track in items if _available(track)]

    def search_candidates(self, query, *, limit=5):
        query = str(query or "").strip()
        if not query:
            return []
        try:
            rows = self._search(query, limit=max(limit, 1))
        except TargetAuthError:
            raise
        except TargetTransientError:
            raise
        except Exception:
            return []
        out = []
        seen = set()
        for candidate in rows:
            target_id = candidate.get("id")
            if not target_id or str(target_id) in seen:
                continue
            seen.add(str(target_id))
            row = dict(candidate)
            row["external_url"] = f"https://open.qobuz.com/track/{target_id}"
            out.append(row)
            if len(out) >= limit:
                break
        return out

    def search_by_isrc(self, isrc):
        isrc = str(isrc or "").strip()
        if not isrc:
            return []
        return [
            candidate
            for candidate in self.search_candidates(isrc, limit=10)
            if str(candidate.get("isrc") or "") == isrc
        ]

    def prefetch(self, source_tracks, cache, *, should_continue=None):
        for isrc in sorted({t.get("isrc") for t in source_tracks if t.get("isrc")}):
            if should_continue and should_continue() != "run":
                return
            if isrc in cache["isrc"]:
                continue
            candidates = [candidate for candidate in self._search(isrc, 10) if candidate.get("isrc") == isrc]
            cache["isrc"][isrc] = candidates
            cache["dirty"] = True
            polite_sleep(0.2)
        # Tracks already in the destination never reach resolve(), so this is
        # the only place a remaster/reissue of an existing pick is looked for.
        for track in source_tracks:
            if should_continue and should_continue() != "run":
                return
            if self._is_manual(track, cache):
                continue
            key = self._key(track)
            pick = self._current_pick(track, cache, key)
            if pick is None:
                continue
            if _is_hires(pick):
                self._void_upgrade(cache, key, pick)
                continue
            upgrade = self._upgrade(track, cache, pick)
            if upgrade is None:
                self._drop_reissue(cache, key, pick)
            elif not upgrade.get("_cached"):
                self._remember_reissue(cache, key, pick, upgrade)

    @staticmethod
    def _key(track):
        return track_key(track.get("name", ""), " ".join(track.get("artists") or []))

    @staticmethod
    def _is_manual(track, cache):
        key = QobuzTarget._key(track)
        return key in cache.get("manual", ()) and bool(cache.get("search", {}).get(key))

    @staticmethod
    def _isrc_pick(track, cache):
        """The ISRC-matched edition resolve() would choose; no network."""
        candidates = compatible_isrc_candidates(track, cache)
        if not candidates:
            return None
        acceptable = []
        for candidate in candidates:
            score, ok = _score(track, candidate)
            if ok:
                acceptable.append((score, _resolution_rank(candidate), candidate))
        if acceptable:
            # Quality first, score second; catalog order breaks full ties.
            return max(acceptable, key=lambda row: (row[1], row[0]))[2]
        return max(candidates, key=_resolution_rank)

    @staticmethod
    def _search_pick(cache, key):
        """Quality facts of a cached text-search pick, or None when unknown."""
        found = cache.get("search", {}).get(key)
        if not found:
            return None
        record = (cache.get("quality") or {}).get(key)
        if isinstance(record, dict) and str(record.get("id")) == str(found) and record.get("via") != "reissue":
            return record
        if isinstance(record, dict) and record.get("via") == "reissue" and str(record.get("superseded_id")) == str(found):
            base = record.get("base")
            if isinstance(base, dict) and str(base.get("id")) == str(found):
                return base
            # The CD row is gone; an upgrade only happens off a non-hi-res pick.
            return {"id": str(found), "bit_depth": 16, "sampling_rate": 44.1, "hires": False}
        return None

    def _current_pick(self, track, cache, key):
        return self._isrc_pick(track, cache) or self._search_pick(cache, key)

    @staticmethod
    def _entry_fits(entry, track, pick):
        """Whether a cached upgrade entry was found for this very recording and base edition."""
        if pick is None or not isinstance(entry, dict) or str(entry.get("base")) != str(pick["id"]):
            return False
        duration, cached = _positive_number(track.get("duration_ms")), _positive_number(entry.get("duration_ms"))
        if duration and cached:
            return abs(duration - cached) <= UPGRADE_DURATION_TOLERANCE_MS
        return not duration and not cached

    @staticmethod
    def _upgrade_id(track, cache):
        key = QobuzTarget._key(track)
        entry = (cache.get("upgrade") or {}).get(key)
        found = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(found, str) or not found or QobuzTarget._is_manual(track, cache):
            return None
        pick = QobuzTarget._isrc_pick(track, cache) or QobuzTarget._search_pick(cache, key)
        if pick is None or _is_hires(pick):
            return None  # refreshed ISRC data already offers hi-res; never swap it away
        return found if QobuzTarget._entry_fits(entry, track, pick) else None

    def forget_rejected_upgrade(self, track, target_id, cache):
        """The target permanently refused `target_id`: stop offering it for this recording."""
        key = self._key(track)
        entry = (cache.get("upgrade") or {}).get(key)
        if not isinstance(entry, dict) or not entry.get("id") or entry["id"] != str(target_id):
            return
        negative = {"checked": _today().isoformat(), "id": None}
        negative.update({name: entry[name] for name in ("base", "duration_ms") if name in entry})
        cache["upgrade"][key] = negative
        cache["dirty"] = True
        record = (cache.get("quality") or {}).get(key)
        pick = self._current_pick(track, cache, key)
        if pick is None and isinstance(record, dict) and record.get("superseded_id"):
            pick = {"id": record["superseded_id"]}
        if pick is not None:
            self._drop_reissue(cache, key, pick)

    @staticmethod
    def _void_upgrade(cache, key, pick):
        """The current pick is hi-res: forget any upgrade recorded for `key`."""
        if (cache.get("upgrade") or {}).pop(key, None) is not None:
            cache["dirty"] = True
        QobuzTarget._drop_reissue(cache, key, pick)

    def _upgrade(self, track, cache, pick, results=None):
        """A same-recording edition ranking above `pick`, else None.

        Returns a candidate row, or `{"id", "_cached": True}` when a fresh
        cached answer is used. Checks are cached for 30 days, negatives too."""
        if pick is None or _is_hires(pick) or self._is_manual(track, cache):
            return None
        key = self._key(track)
        today = _today()
        entry = (cache.get("upgrade") or {}).get(key)
        if isinstance(entry, dict):
            try:
                age = (today - datetime.date.fromisoformat(str(entry.get("checked")))).days
            except ValueError:
                age = None
            if age is not None and 0 <= age <= UPGRADE_RECHECK_DAYS and self._entry_fits(entry, track, pick):
                return {"id": entry["id"], "_cached": True} if entry.get("id") else None
        searched = results is None
        if searched:
            try:
                results = self._search(self._upgrade_query(track)) or []
            except TargetTransientError:
                # Best effort: keep the earlier answer and retry on the next pass.
                if isinstance(entry, dict) and entry.get("id") and self._entry_fits(entry, track, pick):
                    return {"id": entry["id"], "_cached": True}
                return None
        eligible = [row for row in results if _upgrade_eligible(track, pick, row)]
        best = max(eligible, key=lambda row: (_resolution_rank(row), _score(track, row)[0]), default=None)
        cache.setdefault("upgrade", {})[key] = {
            "checked": today.isoformat(), "id": str(best["id"]) if best else None,
            "base": str(pick["id"]), "duration_ms": _positive_number(track.get("duration_ms")) or None}
        cache["dirty"] = True
        if searched:
            polite_sleep(0.2)
        return best

    @staticmethod
    def _upgrade_query(track):
        primary = (track.get("artists") or [""])[0]
        return f"{track.get('name', '')} {primary}".strip()

    @staticmethod
    def _remember_reissue(cache, key, pick, upgrade, via=None):
        base = _quality_record(pick, via=pick.get("via") or via or "isrc")
        _remember_quality(cache, key, upgrade, via="reissue", superseded_id=pick["id"],
                          album=upgrade.get("album"), base=base)

    @staticmethod
    def _drop_reissue(cache, key, pick):
        """The upgrade lapsed: stop describing the key as a reissue."""
        record = (cache.get("quality") or {}).get(key)
        if not isinstance(record, dict) or record.get("via") != "reissue":
            return
        if pick.get("name") is not None:
            _remember_quality(cache, key, pick, via="isrc")
            return
        base = record.get("base")
        if isinstance(base, dict) and str(base.get("id")) == str(pick["id"]):
            cache["quality"][key] = dict(base)
            cache["dirty"] = True
        else:
            _remember_quality(cache, key, {"id": pick["id"]}, via="search")

    def superseded_ids(self, source_tracks, cache):
        """{source id: {CD id}} for tracks served by a cached reissue upgrade. No network."""
        out = {}
        for track in source_tracks:
            upgrade_id = self._upgrade_id(track, cache)
            if not upgrade_id:
                continue
            key = self._key(track)
            pick = self._isrc_pick(track, cache)
            found = pick["id"] if pick else cache.get("search", {}).get(key)
            if not found:
                record = (cache.get("quality") or {}).get(key)
                found = record.get("superseded_id") if isinstance(record, dict) else None
            if found and str(found) != upgrade_id:
                out[track.get("id")] = {str(found)}
        return out

    def native_isrc_map(self, cache):
        return {
            str(candidate["id"]): isrc
            for isrc, candidates in cache.get("isrc", {}).items()
            for candidate in candidates
            if candidate.get("id")
        }

    def expected_ids(self, source_tracks, links, cache):
        out = {}
        for track in source_tracks:
            if upgrade_id := self._upgrade_id(track, cache):
                # Archive links record the old CD id automatically; the upgrade
                # alone satisfies the track so the CD favorite is swapped out.
                out[track.get("id")] = {upgrade_id}
                continue
            ids = {str(c["id"]) for c in compatible_isrc_candidates(track, cache)}
            if links.get(track.get("id")):
                ids.add(str(links[track["id"]]))
            if ids:
                out[track.get("id")] = ids
        return out

    def validate_link(self, track, target_id, cache):
        """An archived CD link yields to a cached reissue upgrade."""
        if upgrade_id := self._upgrade_id(track, cache):
            return upgrade_id, "link"
        return target_id, "link"

    def _resolve_upgraded(self, track, cache, key, pick, method, results=None):
        """`(id, method)` after considering an upgrade of `pick`, or None to keep it."""
        if _is_hires(pick):
            self._void_upgrade(cache, key, pick)
            return None
        upgrade = self._upgrade(track, cache, pick, results)
        if upgrade is None:
            return None
        if upgrade.get("_cached"):
            return str(upgrade["id"]), method
        self._remember_reissue(cache, key, pick, upgrade, via="search" if method == "search" else None)
        return str(upgrade["id"]), method

    def resolve(self, track, cache):
        if manual := self.manual_resolution(track, cache):
            return manual
        key = self._key(track)
        pick = self._isrc_pick(track, cache)
        if pick is not None:
            if upgraded := self._resolve_upgraded(track, cache, key, pick, "isrc"):
                return upgraded
            _remember_quality(cache, key, pick, via="isrc")
            return str(pick["id"]), "isrc"
        if key in cache["search"]:
            cached = self._cached_id(key, cache)
            search_pick = self._search_pick(cache, key)
            if cached and search_pick is not None:
                upgraded = self._resolve_upgraded(track, cache, key, search_pick, "search")
                if upgraded:
                    return upgraded
                self._drop_reissue(cache, key, search_pick)
            return cached, "search"
        primary = (track.get("artists") or [""])[0]
        queries = [f"{track.get('name', '')} {primary}".strip()]
        roman = f"{romanized(track.get('name'))} {romanized(primary)}".strip()
        if roman and roman != normalize_text(queries[0]):
            queries.append(roman)
        best, results, ran = None, [], None
        for query in queries:
            results, ran = self._search(query), query
            best = best_candidate(track, results)
            if best:
                break
        chosen = next((row for row in results if best and row.get("id") == best), None)
        cache["search"][key] = best
        cache["dirty"] = True
        polite_sleep(0.2)
        if chosen is not None:
            reuse = results if ran == self._upgrade_query(track) else None
            if upgraded := self._resolve_upgraded(track, cache, key, chosen, "search", reuse):
                return upgraded
        _remember_quality(cache, key, chosen, via="search")
        return best, "search"

    def _track_unavailable(self, target_id):
        try:
            track = self._request("GET", "track/get", params={"track_id": str(target_id)})
        except QobuzRequestRejected as exc:
            if exc.status == 404:
                return True
            raise
        return (isinstance(track, dict)
                and self.track_id(track) == str(target_id)
                and not _available(track))

    def add(self, playlist, target_ids):
        """Add tracks at their source-order position and return the ids Qobuz accepted.

        A playlist this target has neither read nor created takes the plain append
        path. Otherwise each track goes to the shard its slice belongs to, with
        cascades and new shards when a shard is full."""
        if "_shards" not in playlist and str(playlist["id"]) not in self._layout_map():
            return self._add_plain(playlist, target_ids)
        lay = self._layout(playlist)
        if lay is None:
            return self._add_plain(playlist, target_ids)
        ids = [str(target_id) for target_id in target_ids]
        rank = self._rank_map().get(str(playlist["id"]), {})
        # Already in some shard: Qobuz's no_duplicate only sees one shard, so skip it
        # here and report it accepted, as the single-playlist add did.
        placed = {e["id"] for shard in lay["shards"] for e in shard["entries"]} & set(ids)
        queue = sorted(dict.fromkeys(t for t in ids if t not in placed),
                       key=lambda t: (t not in rank, rank.get(t, 0)))
        single, moves = len(lay["shards"]) == 1, lay["stats"]["moves"]
        lay.pop("presort", None)
        for left, tid in enumerate(queue):
            if self._place(lay, tid, rank, len(queue) - left):
                placed.add(tid)
        if single and len(lay["shards"]) == 1 and lay["stats"]["moves"] > moves:
            accepted = [tid for tid in queue if tid in placed]
            if accepted:
                self._restore_append_order(lay, accepted)
            else:
                self._restore_order(lay, lay.get("presort"))
        self._refresh_markers(lay)
        return [tid for tid in ids if tid in placed]

    def _restore_order(self, lay, original):
        """The attempted split accepted nothing: put shard 1 back in the order it had before."""
        shard = lay["shards"][0]
        try:
            for at, entry in enumerate(original or []):
                if shard["entries"][at] is not entry:
                    self._op_move(lay, shard, entry, at + 1, note=False)
        except Exception as exc:
            log_warn(f'could not restore the order of "{shard["name"]}" ({exc})', tag=self.tag)

    def _restore_append_order(self, lay, tids):
        """A write expected to create shard 2 stayed in one shard (Qobuz refused some tracks):
        put this call's tracks back at the end in add order, as a plain append leaves them."""
        shard = lay["shards"][0]
        try:
            self._resolve(lay, shard)
            for tid in tids:
                entry = next(e for e in reversed(shard["entries"]) if e["id"] == tid)
                self._op_move(lay, shard, entry, len(shard["entries"]) + 1, note=False)
        except Exception as exc:
            log_warn(f'could not restore append order in "{shard["name"]}"; its new tracks stay '
                     f"at their source positions ({exc})", tag=self.tag)

    def _add_plain(self, playlist, target_ids):
        """Add tracks one at a time and return the ids Qobuz accepted.

        A 400 skips a track only when a fresh catalog lookup reports it missing
        or explicitly unavailable. Playlist and unclassified request failures
        still raise, including when the batch contains only one track."""
        confirmed = []
        for target_id in target_ids:
            try:
                self._request(
                    "POST",
                    "playlist/addTracks",
                    params={
                        "playlist_id": playlist["id"],
                        "track_ids": str(target_id),
                        "no_duplicate": "true",
                    },
                )
            except QobuzRequestRejected as exc:
                if exc.status != 400 or not self._track_unavailable(target_id):
                    raise
                log_warn(f"Qobuz refused track {target_id}: {exc}", tag=self.tag)
            else:
                confirmed.append(str(target_id))
            polite_sleep(0.3)
        return confirmed

    def remove(self, playlist, track):
        entry_id = track.get("relationship_id")
        if entry_id is None:
            raise RuntimeError(f"Qobuz did not return the playlist_track_id for track {track.get('id')}")
        lay = self._layout_map().get(str(playlist["id"]))
        if lay is None and playlist.get("_shards") and not track.get("_shard_id"):
            lay = self._layout(playlist)  # an occurrence id alone does not say which shard holds it
        moved = lay.get("moved", {}) if lay else {}
        while str(entry_id) in moved:  # a cascade this pass re-added it in the next shard
            entry_id = moved[str(entry_id)]
            track = {**track, "relationship_id": entry_id, "_shard_id": None}
        shard = self._shard_of(lay, track) if lay else None
        if shard is not None and shard["id"] != str(playlist["id"]):
            shard_id = shard["id"]
        elif shard is None and track.get("_shard_id"):
            shard_id = track["_shard_id"]
        else:
            shard_id = playlist["id"]
        self._request(
            "POST",
            "playlist/deleteTracks",
            params={"playlist_id": shard_id, "playlist_track_ids": str(entry_id)},
        )
        polite_sleep(0.3)
        if shard is not None:
            shard["entries"][:] = [e for e in shard["entries"] if str(e["relationship_id"]) != str(entry_id)]
            if len(lay["shards"]) >= 2:
                self._sync_marker(lay, shard)

    @staticmethod
    def _shard_of(lay, track):
        """The layout shard a track lives in: its `_shard_id` tag, else whoever holds its entry."""
        tagged = track.get("_shard_id")
        return next((s for s in lay["shards"]
                     if (s["id"] == str(tagged) if tagged is not None
                         else any(str(e["relationship_id"]) == str(track.get("relationship_id"))
                                  for e in s["entries"]))), None)

    # --- sharding engine -------------------------------------------------

    def move_tracks(self, playlist_id, playlist_track_ids, insert_before):
        """Move entries within one playlist; `insert_before` is a 1-based position as before the move."""
        self._request(
            "POST",
            "playlist/updateTracksPosition",
            params={"playlist_id": str(playlist_id),
                    "playlist_track_ids": ",".join(str(i) for i in playlist_track_ids),
                    "insert_before": int(insert_before)},
        )
        polite_sleep(0.3)

    def _rank_map(self):
        return self.__dict__.setdefault("_ranks", {})

    def _layout(self, playlist):
        """The group's layout, reading it if needed; None when the read registered none."""
        key = str(playlist["id"])
        if key not in self._layout_map():
            self.playlist_tracks(playlist)
        return self._layout_map().get(key)

    def _limit(self, lay):
        """Most tracks a shard is filled to: the effective cap less headroom (at most a tenth of it)."""
        cap = self._effective_cap(lay)
        return max(1, cap - min(self._headroom, cap // 10))

    def _effective_cap(self, lay):
        return min(self._cap, lay["cap"]) if lay.get("cap") else self._cap

    def arrange_source_order(self, playlist, ordered_ids, pending_ids, *, execute, removal_budget):
        """Pre-write hook from mirror_pair: remember the source order for add(),
        drop cross-shard duplicates and re-stamp markers (execute), or log the
        planned adds, moves, cascades and shard creations without writing (dry run)."""
        lay = self._layout_map().get(str(playlist["id"]))
        if lay is None:
            return None
        rank = {}
        for position, tid in enumerate(ordered_ids):
            rank.setdefault(str(tid), position)
        self._rank_map()[str(playlist["id"])] = rank
        work = lay if execute else copy.deepcopy(lay)
        work["dry"] = not execute
        work["stats"] = dict.fromkeys(("adds", "moves", "cascades", "created", "dedupe"), 0)
        work["stats"]["dedupe"] = self._dedupe(work, removal_budget)
        if execute:
            work["stats"].update(adds=len(pending_ids), restamped=self._refresh_markers(work))
        else:
            queue = sorted(dict.fromkeys(str(t) for t in pending_ids), key=lambda t: rank.get(t, len(rank)))
            for left, tid in enumerate(queue):
                self._place(work, tid, rank, len(queue) - left)
        return dict(work["stats"])

    def _dedupe(self, lay, budget):
        """Delete copies of a track held by more than one shard, keeping the earliest shard's."""
        seen, extras = set(), []
        for shard in lay["shards"]:
            extras += [(shard, e) for e in shard["entries"] if e["id"] in seen]
            seen.update(e["id"] for e in shard["entries"])
        for shard, entry in extras[:budget]:
            if lay["dry"]:
                log_note(f'would remove duplicate {entry["id"]} from "{shard["name"]}"', tag=self.tag)
            else:
                log_remove(f'duplicate {entry["id"]} from "{shard["name"]}"', dry=False, tag=self.tag)
            self._op_delete(lay, shard, entry)
        if len(extras) > budget:
            log_warn(f"{len(extras) - budget} duplicate track(s) across shards left for a later pass "
                     "(removal budget used)", tag=self.tag)
        return min(len(extras), budget)

    def _ranked(self, lay, incoming):
        """Source ranks apply to a group of two or more shards, or to a write that will create shard 2."""
        return len(lay["shards"]) > 1 or len(lay["shards"][0]["entries"]) + incoming > self._limit(lay)

    @staticmethod
    def _insert_index(lay, tid, rank, ranked):
        """Logical position for `tid`: just after the nearest lower-ranked track present, else the end."""
        entries = [e for shard in lay["shards"] for e in shard["entries"]]
        if not ranked or tid not in rank:
            return len(entries)
        best, at = None, -1
        for index, entry in enumerate(entries):
            other = rank.get(entry["id"])
            if other is not None and other < rank[tid] and (best is None or other > best):
                best, at = other, index
        return at + 1

    def _locate(self, lay, index):
        """(shard index, position) for a logical index; a full shard spills the end slot forward."""
        limit = self._limit(lay)
        for k, shard in enumerate(lay["shards"]):
            size = len(shard["entries"])
            if index < size or (index == size and size < limit):
                return k, index
            if index == size and not self._spill_exists(lay, k):
                return self._spill(lay, k), 0
            index -= size
        last = len(lay["shards"]) - 1
        return last, len(lay["shards"][last]["entries"])

    @staticmethod
    def _spill_exists(lay, k):
        shards = lay["shards"]
        return k + 1 < len(shards) and shards[k + 1]["n"] == shards[k]["n"] + 1

    def _spill(self, lay, k):
        """Index of the shard after `k` that takes its overflow, created when missing."""
        if not self._spill_exists(lay, k):
            self._op_create_shard(lay, k, lay["shards"][k]["n"] + 1)
        return k + 1

    def _place(self, lay, tid, rank, incoming):
        """Put `tid` at its source-order position, cascading or creating shards as needed; False if
        Qobuz refuses it. `incoming` counts the tracks this write still has to place, `tid` included.

        An unexplained 400 on a well-filled shard is taken as a lower Qobuz cap: retry once
        with it (the position is chosen again under the lower limit), and persist it in
        shard 1's marker only if the retry succeeds."""
        try:
            return self._place_at(lay, tid, self._index(lay, tid, rank, incoming),
                                  lambda: self._insert_index(lay, tid, rank, self._ranked(lay, incoming)))
        except QobuzRequestRejected as exc:
            size = getattr(exc, "shard_size", None)
            if exc.status != 400 or size is None or not max(1, self._cap // 4) <= size < self._effective_cap(lay):
                raise
            previous = lay.get("cap")
            log_warn(f"Qobuz refused an add at {size} tracks; treating {size} as this playlist's cap",
                     tag=self.tag)
            lay["cap"] = size
            try:
                placed = self._place_at(lay, tid, self._index(lay, tid, rank, incoming),
                                        lambda: self._insert_index(lay, tid, rank, self._ranked(lay, incoming)))
            except Exception:
                lay["cap"] = previous
                raise
            if placed:
                self._sync_marker(lay, lay["shards"][0])
            return placed

    def _index(self, lay, tid, rank, incoming):
        """`tid`'s insert index. A full lone shard is about to spill into shard 2: first put its
        entries in source order, since under-cap passes appended without regard to rank."""
        shard = lay["shards"][0]
        if len(lay["shards"]) == 1 and len(shard["entries"]) >= self._limit(lay):
            self._resolve(lay, shard)
            lay.setdefault("presort", list(shard["entries"]))
            wanted = sorted(shard["entries"], key=lambda e: (e["id"] not in rank, rank.get(e["id"], 0)))
            for at, entry in enumerate(wanted):
                if shard["entries"][at] is not entry:
                    lay["stats"]["moves"] += 1
                    self._op_move(lay, shard, entry, at + 1)
        return self._insert_index(lay, tid, rank, self._ranked(lay, incoming))

    def _place_at(self, lay, tid, index, reindex=None):
        """Add `tid` at logical `index`. `reindex` recomputes it after a cascade: parking a removed
        track shifts positions, so the index chosen earlier would be stale."""
        start = list(lay["shards"])
        while True:
            k, at = self._locate(lay, index)
            shard = lay["shards"][k]
            before = len(shard["entries"])
            if before >= self._limit(lay):
                self._cascade_out(lay, k)
                if reindex:
                    index = reindex()
                continue
            if lay["dry"]:
                log_note(f'would add {tid} to "{shard["name"]}" at {at + 1}', tag=self.tag)
            try:
                lazy = len(lay["shards"]) == 1 and at >= before and before + 1 < self._limit(lay)
                entry = self._op_append(lay, shard, tid, lazy=lazy, undo=at < before)
            except QobuzRequestRejected as exc:
                if exc.status == 400 and self._track_unavailable(tid):
                    log_warn(f"Qobuz refused track {tid}: {exc}", tag=self.tag)
                    if not shard["entries"] and all(s is not shard for s in start):
                        self._drop_shard(lay, shard)
                    return False
                exc.shard_size = before
                raise
            lay["stats"]["adds"] += 1
            if at < before:
                lay["stats"]["moves"] += 1
                try:
                    self._op_move(lay, shard, entry, at + 1)
                except Exception:
                    # Left at the tail, a later pass would find it present and never move it:
                    # undo the append so that pass adds it again at its position.
                    try:
                        self._op_delete(lay, shard, entry)
                    except Exception as undo:
                        log_warn(f'could not undo the add of {tid} to "{shard["name"]}" after its move '
                                 f"failed; it stays at the end of the shard ({undo})", tag=self.tag)
                    raise
            return True

    def _cascade_out(self, lay, k):
        """Move shard k's last track to the front of the next shard (add there first, then delete here).

        A track Qobuz has since removed from its catalogue still sits in the playlist but cannot be
        added anywhere; it is parked at the front of its own shard (where an unranked track sorts
        anyway) and the next-to-last track cascades instead."""
        shard = lay["shards"][k]
        self._resolve(lay, shard)
        t = self._spill(lay, k)
        target = lay["shards"][t]
        if len(target["entries"]) >= self._limit(lay):
            self._cascade_out(lay, t)
        parked = 0
        while not self._cascade_last(lay, shard, target, shard["entries"][-1], parked):
            parked += 1

    def _cascade_last(self, lay, shard, target, last, parked):
        """Cascade `last` into `target`; False if it was parked instead and the next one should go."""
        lay["stats"]["cascades"] += 1
        if lay["dry"]:
            log_note(f'would cascade {last["id"]} from "{shard["name"]}" to the front of "{target["name"]}"',
                     tag=self.tag)
        if not any(e["id"] == last["id"] for e in target["entries"]):
            self._resolve(lay, target)
            before = len(target["entries"])
            try:
                entry = self._op_append(lay, target, last["id"])
            except QobuzRequestRejected as exc:
                if (exc.status != 400 or lay["dry"] or parked >= len(shard["entries"]) - 1
                        or not self._track_unavailable(last["id"])):
                    raise
                log_warn(f'track {last["id"]} is gone from the Qobuz catalogue; parking it at the front of '
                         f'"{shard["name"]}" instead of moving it to the next playlist', tag=self.tag)
                lay["stats"]["cascades"] -= 1
                self._op_move(lay, shard, last, 1, note=False)
                return False
            if before:
                self._op_move(lay, target, entry, 1, note=False)
            if not lay["dry"]:  # a removal planned from the pre-pass read must follow the track
                lay.setdefault("moved", {})[str(last["relationship_id"])] = entry["relationship_id"]
        self._op_delete(lay, shard, last)
        return True

    def _op_create_shard(self, lay, after_index, n):
        shards = lay["shards"]
        name = f'{shards[0]["name"]} ({n})'
        shard = {"id": f"new-{n}", "name": name, "n": n, "description": "", "entries": []}
        shard["description"] = self._describe(lay, shard, shards)
        lay["stats"]["created"] += 1
        if lay["dry"]:
            log_note(f'would create shard "{name}"', tag=self.tag)
        else:
            created = self._request("POST", "playlist/create", params={
                "name": name, "description": shard["description"], "is_public": _flag(lay.get("public"))})
            shard["id"] = str(created["id"])
            polite_sleep(0.4)
            log_note(f'created shard "{name}"', tag=self.tag)
        shards.insert(after_index + 1, shard)
        if len(shards) == 2:
            lay["unsharded"] = shards[0]["description"]
            self._sync_marker(lay, shards[0])

    def _drop_shard(self, lay, shard):
        """Delete a shard this write created empty, and shard 1's marker if it was the only other."""
        if not lay["dry"]:
            self._request("POST", "playlist/delete", params={"playlist_id": shard["id"]})
            polite_sleep(0.3)
            log_note(f'deleted empty shard "{shard["name"]}"', tag=self.tag)
        lay["shards"].remove(shard)
        lay["stats"]["created"] -= 1
        first = lay["shards"][0]
        if len(lay["shards"]) == 1 and first["description"] != lay.get("unsharded", first["description"]):
            if not lay["dry"]:
                self._request("POST", "playlist/update",
                              params={"playlist_id": first["id"], "description": lay["unsharded"]})
                polite_sleep(0.3)
            first["description"] = lay["unsharded"]

    def _op_append(self, lay, shard, tid, *, lazy=False, undo=False):
        """Add `tid` at the end of `shard` and return its entry. With `lazy` the
        playlist_track_id is not fetched yet (see _resolve). With `undo`, an add whose
        entry cannot be read back is deleted again before the read error is raised."""
        entries = shard["entries"]
        if lay["dry"]:
            entries.append({"id": tid, "relationship_id": None, "release_date": None})
            return entries[-1]
        before = len(entries)
        self._request("POST", "playlist/addTracks",
                      params={"playlist_id": shard["id"], "track_ids": tid, "no_duplicate": "true"})
        polite_sleep(0.3)
        if lazy:
            entries.append({"id": tid, "relationship_id": None, "release_date": None,
                            "_shard_id": shard["id"], "_lazy": True})
            return entries[-1]
        try:
            fresh = self._read_shard(shard["id"], before, 50)
            entry = next((row for row in reversed(fresh) if row["id"] == tid), None)
            if entry is not None:
                entries.append(_tag_entries([entry], shard["id"])[0])
                return entry
            entries[:] = _tag_entries(self._read_shard(shard["id"]), shard["id"])
        except Exception:
            if undo:
                self._undo_unread_add(shard, tid)
            raise
        entry = next((row for row in reversed(entries) if row["id"] == tid), None)
        if entry is None:
            raise RuntimeError(f"Qobuz did not return the playlist_track_id for track {tid}")
        return entry

    def _undo_unread_add(self, shard, tid):
        """Best effort: delete a positioned add whose entry could not be read back. Left at the
        tail, a later pass would find it present and never move it; deleted, it is added again."""
        try:
            landed = [str(row["relationship_id"]) for row in self._read_shard(shard["id"]) if row["id"] == tid]
            if landed:
                self._request("POST", "playlist/deleteTracks",
                              params={"playlist_id": shard["id"], "playlist_track_ids": ",".join(landed)})
        except Exception as undo:
            log_warn(f'could not undo the add of {tid} to "{shard["name"]}" after its entry could not be '
                     f"read back; it stays at the end of the shard ({undo})", tag=self.tag)

    def _op_move(self, lay, shard, entry, insert_before, *, note=True):
        entries = shard["entries"]
        origin = next(i for i, e in enumerate(entries) if e is entry)
        target = insert_before - 1 - (origin < insert_before - 1)
        if lay["dry"]:
            if note:
                log_note(f'would move {entry["id"]} to position {target + 1} in "{shard["name"]}"', tag=self.tag)
        else:
            self.move_tracks(shard["id"], [entry["relationship_id"]], insert_before)
        entries.pop(origin)
        entries.insert(target, entry)

    def _op_delete(self, lay, shard, entry):
        if not lay["dry"]:
            self._request("POST", "playlist/deleteTracks",
                          params={"playlist_id": shard["id"], "playlist_track_ids": str(entry["relationship_id"])})
            polite_sleep(0.3)
        shard["entries"][:] = [e for e in shard["entries"] if e is not entry]

    def _resolve(self, lay, shard):
        """Re-read a shard whose entries were added without their playlist_track_id."""
        if not lay["dry"] and any(e.get("_lazy") for e in shard["entries"]):
            shard["entries"][:] = _tag_entries(self._read_shard(shard["id"]), shard["id"])

    def _describe(self, lay, shard, shards):
        """Description for a shard: its own text (shard 1) or "Part n" text, plus the marker line."""
        first = shards[0]
        text = _strip_marker(shard["description"])
        if not text and shard is not first:
            text = f'Part {shard["n"]} of "{first["name"]}".'
        marker = _format_marker(first["id"], shard["n"], lay.get("cap") if shard is first else None,
                                _years_range(shard["entries"]), _today())
        return f"{text}\n\n{marker}" if text else marker

    def _sync_marker(self, lay, shard):
        """Rewrite the shard's marker when its group, number, cap or year range changed. True if it did."""
        self._resolve(lay, shard)
        description = self._describe(lay, shard, lay["shards"])
        if _same_marker(_marker_line(shard["description"]), _marker_line(description)):
            return False
        if not lay["dry"]:
            self._request("POST", "playlist/update",
                          params={"playlist_id": shard["id"], "description": description})
            polite_sleep(0.3)
        shard["description"] = description
        return True

    def _refresh_markers(self, lay):
        """Re-stamp every shard of a group of two or more whose marker is missing or outdated."""
        if len(lay["shards"]) < 2:
            return 0
        return sum(self._sync_marker(lay, shard) for shard in list(lay["shards"]))

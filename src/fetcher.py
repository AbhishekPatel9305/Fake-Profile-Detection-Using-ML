"""Official public API profile parser and live fetcher.

Deliberately avoids HTML scraping, login-wall workarounds, and anti-bot bypasses.
Supports live zero-key fetching from platforms with official public read APIs
(Bluesky, Mastodon/Fediverse, GitHub), optional BYOK official X API v2 support,
and clean handle parsing with honest fallback guidance for walled-garden sites
(Instagram, LinkedIn, TikTok, Facebook).
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import unescape
from typing import Any
from urllib.parse import urlparse

import requests

REQUEST_TIMEOUT_SECONDS = 8
USER_AGENT = "FakeProfileDetector/1.0 (+https://github.com/AbhishekPatel9305/Fake-Profile-Detection-Using-ML)"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_DOMAIN_RE = re.compile(r"^[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

WALLED_PLATFORMS: dict[str, tuple[str, str]] = {
    "instagram": (
        "Instagram",
        "Instagram restricts automated profile reads behind a login wall. Use the quick 3-count check (Posts, Followers, Following) below — takes ~5 seconds.",
    ),
    "linkedin": (
        "LinkedIn",
        "LinkedIn prohibits unauthorized automated scraping and requires approved partner APIs. Enter public activity counts below if available.",
    ),
    "tiktok": (
        "TikTok",
        "TikTok blocks unauthenticated automated fetches. Use the quick 3-count check (Videos, Followers, Following) below.",
    ),
    "facebook": (
        "Facebook",
        "Facebook requires user authentication and Graph API permissions. Enter visible public counts below instead.",
    ),
}


@dataclass(frozen=True)
class ParsedProfileUrl:
    """Normalized platform and handle extracted from a pasted URL or handle."""

    platform: str  # bluesky | mastodon | github | x | instagram | linkedin | tiktok | facebook | unknown
    platform_label: str
    handle: str
    canonical_url: str
    host: str = ""
    live_fetch_supported: bool = False
    reason: str = ""


@dataclass(frozen=True)
class FetchedProfile:
    """Structured public profile data returned by an official API."""

    status: str  # ok | gated | not_found | rate_limited | error | unsupported
    parsed: ParsedProfileUrl
    message: str = ""
    display_name: str = ""
    handle: str = ""
    bio: str = ""
    avatar_url: str = ""
    created_at: str = ""
    account_age_days: float | None = None
    statuses_count: int | None = None
    followers_count: int | None = None
    friends_count: int | None = None
    listed_count: int | None = None
    is_verified: bool | None = None
    is_declared_bot: bool = False
    source_api: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _strip_html(text: str) -> str:
    return unescape(_HTML_TAG_RE.sub(" ", text or "")).strip()


def _parse_age_days(iso_timestamp: str | None) -> float | None:
    if not iso_timestamp:
        return None
    try:
        cleaned = iso_timestamp.replace("Z", "+00:00")
        created = datetime.fromisoformat(cleaned)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        delta = (datetime.now(timezone.utc) - created).total_seconds() / 86400.0
        return max(1.0, round(delta, 1))
    except Exception:
        return None


def is_safe_public_host(host: str) -> bool:
    """Block loopback, private IP literals, and malformed hostnames (SSRF guard)."""
    cleaned = host.strip().lower().rstrip(".")
    if not cleaned or cleaned in {"localhost"} or cleaned.endswith(".local"):
        return False
    # Reject bare IP literals that fall in private/loopback/link-local ranges
    try:
        ip = ipaddress.ip_address(cleaned)
        return ip.is_global
    except ValueError:
        pass
    return bool(_DOMAIN_RE.match(cleaned))


def parse_profile_url(raw_input: str) -> ParsedProfileUrl:
    """Parse a pasted social media URL or handle into a platform + username."""
    text = (raw_input or "").strip()
    if not text:
        return ParsedProfileUrl(
            platform="unknown",
            platform_label="Unknown",
            handle="",
            canonical_url="",
            reason="Paste a public profile URL or handle to inspect.",
        )

    # Support shorthand Fediverse handles like @Gargron@mastodon.social
    if text.startswith("@") and text.count("@") == 2:
        _, user, host = text.split("@", 2)
        if _USERNAME_RE.match(user) and is_safe_public_host(host):
            return ParsedProfileUrl(
                platform="mastodon",
                platform_label="Mastodon / Fediverse",
                handle=f"@{user}@{host.lower()}",
                canonical_url=f"https://{host.lower()}/@{user}",
                host=host.lower(),
                live_fetch_supported=True,
            )

    # Support shorthand Bluesky handles like jay.bsky.team or user.bsky.social
    if "/" not in text and " " not in text and text.lstrip("@").endswith(".bsky.social"):
        handle = text.lstrip("@").lower()
        return ParsedProfileUrl(
            platform="bluesky",
            platform_label="Bluesky",
            handle=handle,
            canonical_url=f"https://bsky.app/profile/{handle}",
            host="bsky.app",
            live_fetch_supported=True,
        )

    # Ensure scheme for URL parsing
    normalized = text if text.startswith(("http://", "https://")) else f"https://{text}"
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("mobile.")
    segments = [seg for seg in parsed.path.split("/") if seg]

    # Bluesky: https://bsky.app/profile/{handle}
    if host == "bsky.app" and len(segments) >= 2 and segments[0] == "profile":
        handle = segments[1].lstrip("@")
        return ParsedProfileUrl(
            platform="bluesky",
            platform_label="Bluesky",
            handle=handle,
            canonical_url=f"https://bsky.app/profile/{handle}",
            host=host,
            live_fetch_supported=True,
        )

    # GitHub: https://github.com/{username}
    if host == "github.com" and len(segments) >= 1 and _USERNAME_RE.match(segments[0]):
        user = segments[0]
        return ParsedProfileUrl(
            platform="github",
            platform_label="GitHub",
            handle=user,
            canonical_url=f"https://github.com/{user}",
            host=host,
            live_fetch_supported=True,
        )

    # X / Twitter: https://x.com/{username} or https://twitter.com/{username}
    if host in {"x.com", "twitter.com"} and len(segments) >= 1:
        user = segments[0].lstrip("@")
        return ParsedProfileUrl(
            platform="x",
            platform_label="X (Twitter)",
            handle=f"@{user}",
            canonical_url=f"https://x.com/{user}",
            host="x.com",
            live_fetch_supported=False,
            reason=(
                "X (Twitter) requires a paid official API v2 Bearer Token for live reads. "
                "Add a token in the optional field below, or use the quick count check."
            ),
        )

    # Instagram: https://instagram.com/{username}
    if host == "instagram.com" and len(segments) >= 1:
        reserved = {"p", "reel", "reels", "stories", "explore", "accounts", "tv", "direct"}
        if segments[0].lower() in reserved:
            return ParsedProfileUrl(
                platform="unknown",
                platform_label="Instagram post/reel",
                handle=text[:48],
                canonical_url="",
                host=host,
                live_fetch_supported=False,
                reason="That looks like an Instagram post/reel/page link, not a user profile. Paste a profile link like `https://www.instagram.com/username/`.",
            )
        user = segments[0].lstrip("@")
        return ParsedProfileUrl(
            platform="instagram",
            platform_label="Instagram",
            handle=f"@{user}",
            canonical_url=f"https://www.instagram.com/{user}/",
            host=host,
            live_fetch_supported=False,
            reason=WALLED_PLATFORMS["instagram"][1],
        )

    # LinkedIn: https://linkedin.com/in/{slug}
    if host == "linkedin.com" and len(segments) >= 2 and segments[0] in {"in", "company"}:
        slug = segments[1]
        return ParsedProfileUrl(
            platform="linkedin",
            platform_label="LinkedIn",
            handle=slug,
            canonical_url=f"https://www.linkedin.com/{segments[0]}/{slug}/",
            host=host,
            live_fetch_supported=False,
            reason=WALLED_PLATFORMS["linkedin"][1],
        )

    # TikTok: https://tiktok.com/@{username}
    if host == "tiktok.com" and len(segments) >= 1 and segments[0].startswith("@"):
        user = segments[0]
        return ParsedProfileUrl(
            platform="tiktok",
            platform_label="TikTok",
            handle=user,
            canonical_url=f"https://www.tiktok.com/{user}",
            host=host,
            live_fetch_supported=False,
            reason=WALLED_PLATFORMS["tiktok"][1],
        )

    # Facebook: https://facebook.com/{username}
    if host in {"facebook.com", "fb.com"} and len(segments) >= 1:
        user = segments[0]
        return ParsedProfileUrl(
            platform="facebook",
            platform_label="Facebook",
            handle=user,
            canonical_url=f"https://www.facebook.com/{user}",
            host=host,
            live_fetch_supported=False,
            reason=WALLED_PLATFORMS["facebook"][1],
        )

    # Mastodon / Fediverse: https://{any-public-instance}/@{username}
    if len(segments) == 1 and segments[0].startswith("@") and is_safe_public_host(host):
        user = segments[0].lstrip("@")
        if _USERNAME_RE.match(user):
            return ParsedProfileUrl(
                platform="mastodon",
                platform_label="Mastodon / Fediverse",
                handle=f"@{user}@{host}",
                canonical_url=f"https://{host}/@{user}",
                host=host,
                live_fetch_supported=True,
            )

    return ParsedProfileUrl(
        platform="unknown",
        platform_label="Unsupported URL",
        handle=text[:48],
        canonical_url="",
        host=host,
        live_fetch_supported=False,
        reason=(
            "Could not recognize a supported profile URL. Supported live links: "
            "Bluesky (bsky.app/profile/...), Mastodon (mastodon.social/@...), GitHub (github.com/...). "
            "For X, Instagram, TikTok, or LinkedIn, paste the full profile link."
        ),
    )


def _fetch_bluesky(parsed: ParsedProfileUrl, session: requests.Session) -> FetchedProfile:
    url = "https://public.api.bsky.app/xrpc/app.bsky.actor.getProfile"
    resp = session.get(url, params={"actor": parsed.handle}, timeout=REQUEST_TIMEOUT_SECONDS)
    if resp.status_code == 400 or resp.status_code == 404:
        return FetchedProfile(status="not_found", parsed=parsed, message=f"Bluesky account `{parsed.handle}` was not found.")
    if resp.status_code == 429:
        return FetchedProfile(status="rate_limited", parsed=parsed, message="Bluesky public API rate limit reached. Try again shortly.")
    resp.raise_for_status()
    data = resp.json()
    created = data.get("createdAt", "")
    return FetchedProfile(
        status="ok",
        parsed=parsed,
        display_name=data.get("displayName") or data.get("handle", ""),
        handle=f"@{data.get('handle', parsed.handle)}",
        bio=data.get("description") or "",
        avatar_url=data.get("avatar") or "",
        created_at=created,
        account_age_days=_parse_age_days(created),
        statuses_count=int(data.get("postsCount", 0)),
        followers_count=int(data.get("followersCount", 0)),
        friends_count=int(data.get("followsCount", 0)),
        source_api="Bluesky Public AppView API",
    )


def _fetch_mastodon(parsed: ParsedProfileUrl, session: requests.Session) -> FetchedProfile:
    if not is_safe_public_host(parsed.host):
        return FetchedProfile(status="unsupported", parsed=parsed, message="Blocked unsafe or private instance hostname.")
    acct = parsed.handle.lstrip("@").split("@")[0]
    url = f"https://{parsed.host}/api/v1/accounts/lookup"
    resp = session.get(url, params={"acct": acct}, timeout=REQUEST_TIMEOUT_SECONDS)
    if resp.status_code == 404:
        return FetchedProfile(status="not_found", parsed=parsed, message=f"Mastodon account `{parsed.handle}` was not found on `{parsed.host}`.")
    if resp.status_code == 429:
        return FetchedProfile(status="rate_limited", parsed=parsed, message="Mastodon instance rate limit reached. Try again shortly.")
    resp.raise_for_status()
    data = resp.json()
    created = data.get("created_at", "")
    return FetchedProfile(
        status="ok",
        parsed=parsed,
        display_name=data.get("display_name") or data.get("acct", ""),
        handle=f"@{data.get('acct', acct)}@{parsed.host}",
        bio=_strip_html(data.get("note", "")),
        avatar_url=data.get("avatar") or "",
        created_at=created,
        account_age_days=_parse_age_days(created),
        statuses_count=int(data.get("statuses_count", 0)),
        followers_count=int(data.get("followers_count", 0)),
        friends_count=int(data.get("following_count", 0)),
        is_declared_bot=bool(data.get("bot", False)),
        source_api=f"Mastodon API ({parsed.host})",
        extra={"locked": bool(data.get("locked", False))},
    )


def _fetch_github(parsed: ParsedProfileUrl, session: requests.Session) -> FetchedProfile:
    url = f"https://api.github.com/users/{parsed.handle}"
    resp = session.get(
        url,
        headers={"Accept": "application/vnd.github+json"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    if resp.status_code == 404:
        return FetchedProfile(status="not_found", parsed=parsed, message=f"GitHub user `{parsed.handle}` was not found.")
    if resp.status_code in {403, 429}:
        return FetchedProfile(status="rate_limited", parsed=parsed, message="GitHub unauthenticated API rate limit reached (60 req/hr).")
    resp.raise_for_status()
    data = resp.json()
    created = data.get("created_at", "")
    return FetchedProfile(
        status="ok",
        parsed=parsed,
        display_name=data.get("name") or data.get("login", ""),
        handle=f"@{data.get('login', parsed.handle)}",
        bio=data.get("bio") or "",
        avatar_url=data.get("avatar_url") or "",
        created_at=created,
        account_age_days=_parse_age_days(created),
        statuses_count=int(data.get("public_repos", 0)),
        followers_count=int(data.get("followers", 0)),
        friends_count=int(data.get("following", 0)),
        source_api="GitHub Public REST API",
        extra={
            "public_gists": int(data.get("public_gists", 0)),
            "company": data.get("company") or "",
            "blog": data.get("blog") or "",
            "location": data.get("location") or "",
            "type": data.get("type") or "User",
        },
    )


def _fetch_x_api(parsed: ParsedProfileUrl, bearer_token: str, session: requests.Session) -> FetchedProfile:
    username = parsed.handle.lstrip("@")
    url = f"https://api.twitter.com/2/users/by/username/{username}"
    resp = session.get(
        url,
        params={"user.fields": "public_metrics,created_at,description,verified,profile_image_url"},
        headers={"Authorization": f"Bearer {bearer_token}"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    if resp.status_code in {401, 403}:
        return FetchedProfile(status="error", parsed=parsed, message="X API rejected the provided Bearer Token (check plan/permissions).")
    if resp.status_code == 429:
        return FetchedProfile(status="rate_limited", parsed=parsed, message="X API rate limit reached.")
    resp.raise_for_status()
    payload = resp.json()
    if "data" not in payload:
        return FetchedProfile(status="not_found", parsed=parsed, message=f"X account `{parsed.handle}` was not found.")
    data = payload["data"]
    metrics = data.get("public_metrics", {})
    created = data.get("created_at", "")
    return FetchedProfile(
        status="ok",
        parsed=parsed,
        display_name=data.get("name") or data.get("username", ""),
        handle=f"@{data.get('username', username)}",
        bio=data.get("description") or "",
        avatar_url=data.get("profile_image_url") or "",
        created_at=created,
        account_age_days=_parse_age_days(created),
        statuses_count=int(metrics.get("tweet_count", 0)),
        followers_count=int(metrics.get("followers_count", 0)),
        friends_count=int(metrics.get("following_count", 0)),
        listed_count=int(metrics.get("listed_count", 0)),
        is_verified=bool(data.get("verified", False)),
        source_api="Official X API v2",
    )


def fetch_profile_from_url(
    raw_input: str,
    *,
    x_bearer_token: str | None = None,
    session: requests.Session | None = None,
) -> FetchedProfile:
    """Parse a pasted URL/handle and fetch live data via official public APIs only."""
    parsed = parse_profile_url(raw_input)
    if parsed.platform == "unknown":
        return FetchedProfile(status="unsupported", parsed=parsed, message=parsed.reason)

    http = session or requests.Session()
    http.headers.setdefault("User-Agent", USER_AGENT)

    try:
        if parsed.platform == "bluesky":
            return _fetch_bluesky(parsed, http)
        if parsed.platform == "mastodon":
            return _fetch_mastodon(parsed, http)
        if parsed.platform == "github":
            return _fetch_github(parsed, http)
        if parsed.platform == "x" and x_bearer_token:
            return _fetch_x_api(parsed, x_bearer_token.strip(), http)
        if parsed.platform in {"x", "instagram", "linkedin", "tiktok", "facebook"}:
            return FetchedProfile(
                status="gated",
                parsed=parsed,
                handle=parsed.handle,
                message=parsed.reason,
            )
    except requests.Timeout:
        return FetchedProfile(status="error", parsed=parsed, message=f"Request to {parsed.platform_label} timed out after {REQUEST_TIMEOUT_SECONDS}s.")
    except requests.RequestException as exc:
        return FetchedProfile(status="error", parsed=parsed, message=f"Network error while contacting {parsed.platform_label}: {exc}")

    return FetchedProfile(status="unsupported", parsed=parsed, message=parsed.reason)


def analyze_handle_signals(handle: str) -> list[dict[str, str]]:
    """Compute factual, non-ML username pattern checks for any pasted profile handle."""
    clean = handle.strip().lstrip("@").split("@")[0]
    if not clean:
        return []

    length = len(clean)
    digits = sum(ch.isdigit() for ch in clean)
    digit_ratio = digits / length if length else 0.0
    lower = clean.lower()
    promo_hits = [kw for kw in ("bot", "promo", "giveaway", "free", "crypto", "click", "follow", "dealz", "spam", "earn") if kw in lower]

    signals: list[dict[str, str]] = [
        {
            "check": "Handle length",
            "status": "Normal" if 3 <= length <= 20 else "Unusual",
            "detail": f"{length} characters (`{clean}`).",
        },
        {
            "check": "Digits in handle",
            "status": "High" if digit_ratio >= 0.4 else ("Moderate" if digits >= 3 else "Low"),
            "detail": f"{digits} digit(s) ({digit_ratio * 100:.0f}% of handle). Automated accounts often append many random digits.",
        },
        {
            "check": "Promotional / bot keywords",
            "status": "Flagged" if promo_hits else "None",
            "detail": f"Matched: {', '.join(promo_hits)}" if promo_hits else "No common spam/bot keywords detected in username.",
        },
    ]
    return signals


def evaluate_github_trust_signals(profile: FetchedProfile) -> list[dict[str, str]]:
    """Compute transparent developer-account trust checks for GitHub profiles.

    GitHub accounts behave differently from social media feeds, so we surface
    factual account signals instead of forcing a Twitter-trained ML label.
    """
    repos = profile.statuses_count or 0
    followers = profile.followers_count or 0
    age = profile.account_age_days or 0
    extra = profile.extra

    signals: list[dict[str, str]] = []
    if age >= 365:
        signals.append({"signal": "Account age", "status": "Strong", "detail": f"{int(age):,} days old (~{age / 365:.1f} years)."})
    elif age >= 90:
        signals.append({"signal": "Account age", "status": "Moderate", "detail": f"{int(age):,} days old."})
    else:
        signals.append({"signal": "Account age", "status": "New", "detail": f"Only {int(age):,} days old — inspect activity carefully."})

    if repos >= 5:
        signals.append({"signal": "Public repositories", "status": "Strong", "detail": f"{repos:,} public repositories published."})
    elif repos >= 1:
        signals.append({"signal": "Public repositories", "status": "Moderate", "detail": f"{repos:,} public repository(ies)."})
    else:
        signals.append({"signal": "Public repositories", "status": "Empty", "detail": "No public repositories yet."})

    completeness = sum(
        bool(val)
        for val in [profile.display_name, profile.bio, extra.get("blog"), extra.get("company"), extra.get("location")]
    )
    if completeness >= 3:
        signals.append({"signal": "Profile completeness", "status": "Strong", "detail": f"{completeness}/5 optional profile fields filled."})
    elif completeness >= 1:
        signals.append({"signal": "Profile completeness", "status": "Moderate", "detail": f"{completeness}/5 optional profile fields filled."})
    else:
        signals.append({"signal": "Profile completeness", "status": "Minimal", "detail": "Bio, website, company, and location are all blank."})

    if followers >= 10:
        signals.append({"signal": "Community reach", "status": "Strong", "detail": f"{followers:,} followers."})
    else:
        signals.append({"signal": "Community reach", "status": "Low", "detail": f"{followers:,} followers (common for new or private contributors)."})

    return signals

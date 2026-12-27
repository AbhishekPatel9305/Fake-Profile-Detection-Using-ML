/**
 * Read-only DOM profile extractor injected on demand via chrome.scripting.executeScript
 * ONLY when the user clicks the extension icon (activeTab permission).
 * Reads already-visible profile stats — zero network calls, zero login bypasses.
 */

(() => {
  function parseCompactCount(raw) {
    if (raw === null || raw === undefined) return null;
    const text = String(raw)
      .replace(/[\u00a0\u202f\s]/g, "")
      .replace(/,/g, "")
      .trim();
    const match = text.match(/(\d+(?:\.\d+)?)([KMBkmb])?/);
    if (!match) return null;
    let value = parseFloat(match[1]);
    const suffix = (match[2] || "").toUpperCase();
    if (suffix === "K") value *= 1_000;
    else if (suffix === "M") value *= 1_000_000;
    else if (suffix === "B") value *= 1_000_000_000;
    if (!Number.isFinite(value)) return null;
    return Math.round(value);
  }

  function extractFromMetaText(text) {
    const out = { posts: null, followers: null, following: null };
    if (!text) return out;
    const followersM = text.match(/([\d.,]+\s*[KMBkmb]?)\s+followers?/i);
    const followingM = text.match(/([\d.,]+\s*[KMBkmb]?)\s+following/i);
    const postsM = text.match(/([\d.,]+\s*[KMBkmb]?)\s+(?:posts?|tweets?|videos?)/i);
    if (followersM) out.followers = parseCompactCount(followersM[1]);
    if (followingM) out.following = parseCompactCount(followingM[1]);
    if (postsM) out.posts = parseCompactCount(postsM[1]);
    return out;
  }

  function extractInstagram() {
    const pathSegs = location.pathname.split("/").filter(Boolean);
    const reserved = new Set(["p", "reel", "reels", "stories", "explore", "accounts", "direct", "tv"]);
    const handle = pathSegs.length && !reserved.has(pathSegs[0].toLowerCase()) ? `@${pathSegs[0]}` : "";

    let posts = null;
    let followers = null;
    let following = null;

    // 1. Check meta[name="description"] — reliable even across layout refreshes
    const metaDesc = document.querySelector('meta[name="description"]')?.getAttribute("content") || "";
    const metaOg = document.querySelector('meta[property="og:description"]')?.getAttribute("content") || "";
    const fromMeta = extractFromMetaText(`${metaDesc} ${metaOg}`);
    posts = fromMeta.posts;
    followers = fromMeta.followers;
    following = fromMeta.following;

    // 2. Fallback / override with visible header text (more accurate when live counts update)
    const header = document.querySelector("header");
    if (header) {
      const fromHeader = extractFromMetaText(header.innerText || header.textContent || "");
      if (fromHeader.posts !== null) posts = fromHeader.posts;
      if (fromHeader.followers !== null) followers = fromHeader.followers;
      if (fromHeader.following !== null) following = fromHeader.following;

      // Exact title attribute on rounded follower/following spans (e.g. title="1,234,567")
      const followerLink = header.querySelector('a[href$="/followers/"] span[title], span[title]');
      if (followerLink && followers === null) {
        followers = parseCompactCount(followerLink.getAttribute("title"));
      }
    }

    return { platform: "Instagram", handle, posts, followers, following };
  }

  function extractX() {
    const pathSegs = location.pathname.split("/").filter(Boolean);
    const reserved = new Set(["home", "explore", "notifications", "messages", "search", "settings", "i", "compose"]);
    const handle = pathSegs.length && !reserved.has(pathSegs[0].toLowerCase()) ? `@${pathSegs[0]}` : "";

    let posts = null;
    let followers = null;
    let following = null;

    const followingEl = document.querySelector('a[href$="/following"]');
    if (followingEl) following = parseCompactCount(followingEl.innerText || followingEl.textContent);

    const followersEl =
      document.querySelector('a[href$="/verified_followers"]') ||
      document.querySelector('a[href$="/followers"]');
    if (followersEl) followers = parseCompactCount(followersEl.innerText || followersEl.textContent);

    // Header subtitle shows e.g. "1,234 posts"
    const primaryCol = document.querySelector('[data-testid="primaryColumn"]') || document;
    const headerCandidates = primaryCol.querySelectorAll('div[dir="ltr"], h2 + div');
    for (const el of headerCandidates) {
      const txt = (el.textContent || "").trim();
      if (/^[\d.,]+\s*[KMBkmb]?\s+posts?$/i.test(txt)) {
        posts = parseCompactCount(txt);
        break;
      }
    }
    if (posts === null) {
      const fromText = extractFromMetaText(primaryCol.innerText?.slice(0, 1200) || "");
      if (fromText.posts !== null) posts = fromText.posts;
      if (followers === null) followers = fromText.followers;
      if (following === null) following = fromText.following;
    }

    return { platform: "X (Twitter)", handle, posts, followers, following };
  }

  function extractBluesky() {
    const match = location.pathname.match(/^\/profile\/([^/]+)/);
    const handle = match ? `@${match[1].replace(/^@/, "")}` : "";
    const body = document.body?.innerText?.slice(0, 2000) || "";
    const stats = extractFromMetaText(body);
    return { platform: "Bluesky", handle, ...stats };
  }

  function extractMastodon() {
    const match = location.pathname.match(/^\/@([^/]+)/);
    const handle = match ? `@${match[1]}@${location.hostname}` : "";
    const header = document.querySelector(".account__header, .account__header__tabs, main") || document.body;
    const stats = extractFromMetaText((header?.innerText || "").slice(0, 1600));
    return { platform: "Mastodon", handle, ...stats };
  }

  function extractTikTok() {
    const match = location.pathname.match(/^\/@([^/]+)/);
    const handle = match ? `@${match[1]}` : "";
    const followers = parseCompactCount(document.querySelector('[data-e2e="followers-count"]')?.textContent);
    const following = parseCompactCount(document.querySelector('[data-e2e="following-count"]')?.textContent);
    const posts = parseCompactCount(document.querySelector('[data-e2e="video-count"]')?.textContent);
    const fallback = extractFromMetaText((document.body?.innerText || "").slice(0, 1600));
    return {
      platform: "TikTok",
      handle,
      posts: posts ?? fallback.posts,
      followers: followers ?? fallback.followers,
      following: following ?? fallback.following,
    };
  }

  const host = location.hostname.toLowerCase().replace(/^www\./, "").replace(/^mobile\./, "");
  let result;
  if (host === "instagram.com") result = extractInstagram();
  else if (host === "x.com" || host === "twitter.com") result = extractX();
  else if (host === "bsky.app") result = extractBluesky();
  else if (host === "tiktok.com") result = extractTikTok();
  else if (location.pathname.startsWith("/@")) result = extractMastodon();
  else result = { platform: "Unsupported page", handle: "", posts: null, followers: null, following: null };

  return { ...result, url: location.href };
})();

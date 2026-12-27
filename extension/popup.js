/**
 * Popup controller: loads local model.json, reads active tab's visible profile
 * counts via content.js, runs offline Random Forest inference, and renders UI.
 */

const CIRCUMFERENCE = 2 * Math.PI * 42; // r = 42 -> ~263.89

let modelCache = null;
let currentHandle = "";

const el = (id) => document.getElementById(id);

async function loadModel() {
  if (modelCache) return modelCache;
  const resp = await fetch(chrome.runtime.getURL("model.json"));
  modelCache = await resp.json();
  return modelCache;
}

function showBanner(msg) {
  const banner = el("statusBanner");
  banner.textContent = msg;
  banner.classList.remove("hidden");
}

function hideBanner() {
  el("statusBanner").classList.add("hidden");
}

function formatNum(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}K`;
  return Math.round(n).toLocaleString();
}

function renderResult(result, handle) {
  const card = el("resultCard");
  card.classList.remove("hidden");

  const fakePct = result.fakeProbability * 100;
  el("fakePct").textContent = `${fakePct.toFixed(1)}%`;

  const arc = el("ringArc");
  const offset = CIRCUMFERENCE * (1 - result.fakeProbability);
  arc.style.strokeDasharray = String(CIRCUMFERENCE.toFixed(2));
  arc.style.strokeDashoffset = String(offset.toFixed(2));

  const tierEl = el("riskTier");
  tierEl.textContent = result.riskBand;
  tierEl.className = "tier";

  if (result.riskBand === "High risk") {
    tierEl.classList.add("tier-high");
    arc.style.stroke = "var(--high)";
  } else if (result.riskBand === "Moderate risk") {
    tierEl.classList.add("tier-mod");
    arc.style.stroke = "var(--mod)";
  } else {
    tierEl.classList.add("tier-low");
    arc.style.stroke = "var(--low)";
  }

  el("verdictTitle").textContent = `Likely ${result.label}`;
  el("handleText").textContent = handle || "Active profile";
  el("confidenceText").textContent = `Model confidence: ${(result.confidence * 100).toFixed(1)}%`;

  el("ratioFollow").textContent = result.ratios.followersToFollowing.toFixed(2);
  el("ratioPosts").textContent = result.ratios.postsPerFollower.toFixed(2);
  const bal = result.ratios.networkBalance;
  el("ratioBalance").textContent = `${bal >= 0 ? "+" : ""}${bal.toFixed(2)}`;

  const list = el("reasonsList");
  list.innerHTML = "";
  for (const row of result.explanations) {
    const div = document.createElement("div");
    div.className = "reason-row";

    const name = document.createElement("span");
    name.textContent = `${row.label} (${formatNum(row.value)})`;

    const val = document.createElement("span");
    val.className = "reason-val";
    if (row.impactPp >= 1.5) {
      val.classList.add("impact-up");
      val.textContent = `+${row.impactPp.toFixed(1)} pp risk`;
    } else if (row.impactPp <= -1.5) {
      val.classList.add("impact-down");
      val.textContent = `${row.impactPp.toFixed(1)} pp`;
    } else {
      val.classList.add("impact-flat");
      val.textContent = "Neutral";
    }

    div.appendChild(name);
    div.appendChild(val);
    list.appendChild(div);
  }
}

async function runScanFromActiveTab() {
  hideBanner();
  const model = await loadModel();
  const badge = el("platformBadge");

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id || !tab.url || !tab.url.startsWith("http")) {
    badge.textContent = "No profile page";
    badge.className = "badge badge-neutral";
    showBanner("Open an Instagram, X/Twitter, Bluesky, Mastodon, or TikTok profile page first — or enter counts manually below.");
    return;
  }

  let extracted = null;
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["content.js"],
    });
    extracted = results?.[0]?.result || null;
  } catch (err) {
    badge.textContent = "Read blocked";
    badge.className = "badge badge-neutral";
    showBanner("Could not read this browser tab. Enter the 3 visible counts below and click Re-score.");
    return;
  }

  if (!extracted || extracted.platform === "Unsupported page") {
    badge.textContent = "Unsupported";
    badge.className = "badge badge-neutral";
    showBanner("Navigate to a profile on Instagram, X (Twitter), Bluesky, Mastodon, or TikTok — or enter counts manually below.");
    return;
  }

  badge.textContent = extracted.platform;
  badge.className = "badge badge-ok";
  currentHandle = extracted.handle || "";

  if (extracted.posts !== null) el("inputPosts").value = extracted.posts;
  if (extracted.followers !== null) el("inputFollowers").value = extracted.followers;
  if (extracted.following !== null) el("inputFollowing").value = extracted.following;

  const missing = [];
  if (extracted.posts === null) missing.push("Posts");
  if (extracted.followers === null) missing.push("Followers");
  if (extracted.following === null) missing.push("Following");

  if (missing.length > 0) {
    showBanner(
      `Could not auto-read ${missing.join(", ")} on this layout. Fill the missing box(es) below and click Re-score.`
    );
    return;
  }

  const result = scoreProfile(model, extracted.posts, extracted.followers, extracted.following);
  renderResult(result, currentHandle);
}

async function rescoreFromInputs() {
  hideBanner();
  const model = await loadModel();
  const p = el("inputPosts").value;
  const fo = el("inputFollowers").value;
  const fr = el("inputFollowing").value;

  if (p === "" || fo === "" || fr === "") {
    showBanner("Enter Posts, Followers, and Following to score this profile.");
    return;
  }
  const result = scoreProfile(model, Number(p), Number(fo), Number(fr));
  renderResult(result, currentHandle || "Manual check");
}

document.addEventListener("DOMContentLoaded", () => {
  el("rescoreBtn").addEventListener("click", rescoreFromInputs);
  el("rescanBtn").addEventListener("click", runScanFromActiveTab);
  runScanFromActiveTab();
});

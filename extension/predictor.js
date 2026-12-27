/**
 * Pure JavaScript inference engine for the exported scikit-learn Random Forest.
 * Runs 100% offline inside the extension popup — matches Python predictions
 * on the 6 universal language-agnostic behavioral features.
 */

const RISK_LOW = 0.30;
const RISK_HIGH = 0.65;

function buildPublicFeatures(statuses, followers, friends) {
  const s = Math.max(0, Number(statuses) || 0);
  const fo = Math.max(0, Number(followers) || 0);
  const fr = Math.max(0, Number(friends) || 0);

  return [
    s,
    fo,
    fr,
    fo / (fr + 1.0),
    s / (fo + 1.0),
    (fo - fr) / (fo + fr + 1.0),
  ];
}

function predictTreeFakeProb(tree, features) {
  let node = 0;
  // Iterative traversal to stay stack-safe even on deep trees
  while (tree.feature[node] !== -2) {
    const featIdx = tree.feature[node];
    node = features[featIdx] <= tree.threshold[node]
      ? tree.left[node]
      : tree.right[node];
  }
  return tree.prob[node];
}

function predictFakeProbability(model, statuses, followers, friends) {
  const feats = buildPublicFeatures(statuses, followers, friends);
  let sum = 0;
  for (let i = 0; i < model.trees.length; i += 1) {
    sum += predictTreeFakeProb(model.trees[i], feats);
  }
  return sum / model.trees.length;
}

function getRiskBand(fakeProb) {
  if (fakeProb >= RISK_HIGH) return "High risk";
  if (fakeProb >= RISK_LOW) return "Moderate risk";
  return "Low risk";
}

function explainProfile(model, statuses, followers, friends, baseFakeProb) {
  const inputs = {
    statuses_count: Math.max(0, Number(statuses) || 0),
    followers_count: Math.max(0, Number(followers) || 0),
    friends_count: Math.max(0, Number(friends) || 0),
  };

  const rows = model.raw_features.map((key) => {
    const meta = model.medians[key] || { label: key, genuine_median: 0, fake_median: 0 };
    const perturbed = { ...inputs, [key]: meta.genuine_median };
    const perturbedProb = predictFakeProbability(
      model,
      perturbed.statuses_count,
      perturbed.followers_count,
      perturbed.friends_count
    );
    const impactPp = Number(((baseFakeProb - perturbedProb) * 100).toFixed(1));
    let direction = "Neutral";
    if (impactPp >= 1.5) direction = "Raises fake risk";
    else if (impactPp <= -1.5) direction = "Supports genuine";

    return {
      key,
      label: meta.label,
      value: inputs[key],
      genuineMedian: meta.genuine_median,
      fakeMedian: meta.fake_median,
      impactPp,
      direction,
    };
  });

  rows.sort((a, b) => Math.abs(b.impactPp) - Math.abs(a.impactPp));
  return rows;
}

function scoreProfile(model, statuses, followers, friends) {
  const feats = buildPublicFeatures(statuses, followers, friends);
  const fakeProbability = predictFakeProbability(model, statuses, followers, friends);
  const genuineProbability = 1 - fakeProbability;
  const label = fakeProbability >= 0.5 ? "Fake" : "Genuine";
  const riskBand = getRiskBand(fakeProbability);
  const explanations = explainProfile(model, statuses, followers, friends, fakeProbability);

  return {
    label,
    riskBand,
    fakeProbability,
    genuineProbability,
    confidence: Math.max(fakeProbability, genuineProbability),
    ratios: {
      followersToFollowing: feats[3],
      postsPerFollower: feats[4],
      networkBalance: feats[5],
    },
    explanations,
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { buildPublicFeatures, predictFakeProbability, scoreProfile };
}

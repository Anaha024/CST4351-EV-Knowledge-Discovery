# CST4351 - Electric Vehicle Information and Knowledge Discovery
# Run this file in the same folder as ev-data.csv.
# I have kept the steps separate so it is easier to follow the calculations.

from pathlib import Path
from itertools import combinations
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
output = folder / "results"
output.mkdir(exist_ok=True)

# 1. Read and check the dataset
data = pd.read_csv(folder / "ev-data.csv", index_col=0)
print("Number of EVs:", len(data))
print("Number of attributes:", len(data.columns))
print("Missing values:", data.isna().sum().sum())
if data.isna().any().any():
    raise ValueError("Please deal with missing values before running the analysis.")

# 2. Information analysis
# I use three quantile groups for continuous columns.
# Drive and seat count are already discrete and are kept as categories.
discrete = pd.DataFrame(index=data.index)
for col in data.columns:
    if col in ["Drive", "NumberofSeats"]:
        discrete[col] = data[col]
    else:
        discrete[col] = pd.qcut(data[col], q=3, labels=False, duplicates="drop")

def entropy(values):
    p = values.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()

def mutual_information(x, y):
    # Calculate MI from a joint frequency table (in bits).
    joint = pd.crosstab(x, y, normalize=True)
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    result = 0.0
    for i in joint.index:
        for j in joint.columns:
            p = joint.loc[i, j]
            if p > 0:
                result += p * np.log2(p / (px[i] * py[j]))
    return result

entropy_table = pd.DataFrame({"Entropy (bits)": discrete.apply(entropy)})
entropy_table.to_csv(output / "entropy.csv")
print("\nEntropy (bits):\n", entropy_table.round(3))

mi = pd.DataFrame(index=discrete.columns, columns=discrete.columns, dtype=float)
for x in discrete.columns:
    for y in discrete.columns:
        mi.loc[x, y] = mutual_information(discrete[x], discrete[y])
mi.to_csv(output / "mutual_information.csv")
corr = data.corr()
corr.to_csv(output / "pearson_correlation.csv")

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(mi, cmap="YlGnBu", vmin=0)
ax.set_xticks(range(len(mi)), mi.columns, rotation=45, ha="right")
ax.set_yticks(range(len(mi)), mi.index)
for i in range(len(mi)):
    for j in range(len(mi)):
        v = mi.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                fontsize=9, color="white" if v > 1.0 else "#18364a")
fig.colorbar(im, ax=ax, label="Mutual information (bits)")
ax.set_title("Mutual information between EV attributes")
fig.tight_layout()
fig.savefig(output / "mutual_information_heatmap.png", dpi=220)
plt.close(fig)

# 3. Convert the vehicle attributes into binary items for rule mining
# Thresholds are simple rounded business categories, not official standards.
items = pd.DataFrame(index=data.index)
items["Large battery"] = data["Battery"] >= 75
items["Long range"] = data["Range"] >= 400
items["Quick acceleration"] = data["To100sec"] <= 6
items["High top speed"] = data["TopSpeed"] >= 200
items["Premium price"] = data["Price"] >= 60000
items["Fast charge"] = data["FastChargeSpeed"] >= 650
items["AWD"] = data["Drive"] == 2
items["High energy use"] = data["WhperKm"] >= 200
items["5+ seats"] = data["NumberofSeats"] >= 5
items.astype(int).to_csv(output / "binary_context.csv")
items.sum().rename("Number of EVs").to_csv(output / "item_counts.csv")

# 4. Association rules
# Try one or two items on the left and one on the right.
# This is direct counting, rather than using a complicated Apriori package.
rules = []
for size in [1, 2]:
    for left in combinations(items.columns, size):
        condition = items[list(left)].all(axis=1)
        left_count = int(condition.sum())
        if left_count == 0:
            continue
        for right in items.columns:
            if right in left:
                continue
            both = int((condition & items[right]).sum())
            support = both / len(items)
            confidence = both / left_count
            base_rate = items[right].mean()
            lift = confidence / base_rate
            if support >= 0.10 and confidence >= 0.75 and lift >= 1.20:
                rules.append({
                    "Antecedent": " AND ".join(left),
                    "Consequent": right,
                    "Antecedent count": left_count,
                    "Both count": both,
                    "Support": support,
                    "Confidence": confidence,
                    "Lift": lift
                })

rules = pd.DataFrame(rules).sort_values(
    ["Lift", "Confidence", "Support"], ascending=False).reset_index(drop=True)
rules.to_csv(output / "association_rules.csv", index=False)
print("\nNumber of rules meeting thresholds:", len(rules))
print(rules.head(10).round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))
p = ax.scatter(rules["Support"] * 100, rules["Confidence"] * 100,
               c=rules["Lift"], cmap="viridis", alpha=0.8, edgecolor="white")
fig.colorbar(p, ax=ax, label="Lift")
ax.set(xlabel="Support (%)", ylabel="Confidence (%)",
       title="Association rules retained by the three thresholds")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(output / "association_rules.png", dpi=220)
plt.close(fig)

# 5. Formal concept analysis (small context of four performance/price attributes)
# A = acceleration, S = speed, P = price, E = energy use
mapping = {"A": "Quick acceleration", "S": "High top speed",
           "P": "Premium price", "E": "High energy use"}
context = items[list(mapping.values())].copy()
context.columns = list(mapping)
context.astype(int).to_csv(output / "fca_context.csv")
attributes = list(context.columns)

def extent_for(group):
    if not group:
        return pd.Series(True, index=context.index)
    return context[list(group)].all(axis=1)

def closure(group):
    extent = extent_for(group)
    # All the attributes shared by every EV in the extent.
    return frozenset(a for a in attributes if context.loc[extent, a].all())

# Generate every subset. Only its closure is a concept intent.
concepts = {}
subsets = []
for size in range(len(attributes) + 1):
    for group in combinations(attributes, size):
        group = frozenset(group)
        subsets.append(group)
        intent = closure(group)
        extent = extent_for(intent)
        concepts[intent] = list(context.index[extent])

ordered = sorted(concepts, key=lambda x: (len(x), sorted(x)))
ids = {intent: f"C{i+1}" for i, intent in enumerate(ordered)}

def label(group):
    return ", ".join(a for a in attributes if a in group) or "(none)"

concept_table = pd.DataFrame([
    {"Concept": ids[x], "Intent": label(x), "Extent count": len(concepts[x]),
     "Extent members": " | ".join(concepts[x])} for x in ordered])
concept_table.to_csv(output / "formal_concepts.csv", index=False)

# Every non-empty premise that has an additional attribute in its closure
# is a valid implication in this finite context. Keep only minimal premises.
implications = []
for group in subsets:
    ext = extent_for(group)
    if not group or ext.sum() == 0:
        continue
    for extra in closure(group) - group:
        if any(smaller < group and extra not in smaller and extra in closure(smaller)
               for smaller in subsets):
            continue
        implications.append({"Premise": label(group), "Conclusion": extra,
                             "Count": int(ext.sum()), "Support": ext.mean(),
                             "Confidence": 1.0})
pd.DataFrame(implications).to_csv(output / "fca_implications.csv", index=False)
print("\nFormal concepts:", len(concepts))
print(concept_table[["Concept", "Intent", "Extent count"]].to_string(index=False))
print("\nMinimal one-conclusion implications:")
print(pd.DataFrame(implications).to_string(index=False))

# Hasse diagram: link only direct concept covers (no redundant edges)
edges = []
for upper in ordered:
    for lower in ordered:
        if upper < lower and not any(upper < mid < lower for mid in ordered):
            edges.append((upper, lower))
pd.DataFrame([(ids[u], ids[l]) for u, l in edges],
             columns=["Upper concept", "Lower concept"]).to_csv(output / "lattice_edges.csv", index=False)

# Lay out concepts from general at the top to specific at the bottom.
positions = {}
# Explicit ordering reduces crossing lines while keeping all concepts.
for level in range(len(attributes) + 1):
    row = [x for x in ordered if len(x) == level]
    if row:
        for x, node in zip(np.linspace(0.1, 0.9, len(row)) if len(row) > 1 else [0.5], row):
            positions[node] = (x, -level)

fig, ax = plt.subplots(figsize=(12, 7.5))
for upper, lower in edges:
    x1, y1 = positions[upper]
    x2, y2 = positions[lower]
    ax.plot([x1, x2], [y1, y2], color="#a1b1bf", linewidth=1.2, zorder=1)
for node, (x, y) in positions.items():
    ax.text(x, y, f"{ids[node]}: {label(node)}\nn = {len(concepts[node])}",
            ha="center", va="center", fontsize=10, zorder=2,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#e4f3f2",
                      edgecolor="#297f80", linewidth=1.3))
ax.set(xlim=(-0.07, 1.07), ylim=(-5.0, 0.6))
ax.axis("off")
ax.set_title("Formal concept lattice: performance, price and energy use", fontsize=15)
ax.text(0.5, -4.7, "A: 0–100 km/h ≤ 6 s   |   S: top speed ≥ 200 km/h\n"
        "P: price ≥ £60,000   |   E: energy use ≥ 200 Wh/km",
        ha="center", fontsize=10)
fig.tight_layout()
fig.savefig(output / "formal_concept_lattice.png", dpi=230)
plt.close(fig)

# 6. Link the rules to the original numerical plots
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
pairs = [("Battery", "Range", 75, 400, "Large battery", "Long range",
          "Battery (kWh)", "Range (km)"),
         ("TopSpeed", "To100sec", 200, 6, "High top speed", "Quick acceleration",
          "Top speed (km/h)", "0–100 km/h (s)"),
         ("TopSpeed", "Price", 200, 60000, "High top speed", "Premium price",
          "Top speed (km/h)", "Price (£)"),
         ("TopSpeed", "WhperKm", 200, 200, "High top speed", "High energy use",
          "Top speed (km/h)", "Energy consumption (Wh/km)")]
for ax, (x, y, xt, yt, a, b, xl, yl) in zip(axes.flat, pairs):
    selected = items[a] & items[b]
    ax.scatter(data.loc[~selected, x], data.loc[~selected, y],
               color="#b0bec5", s=18, alpha=0.7)
    ax.scatter(data.loc[selected, x], data.loc[selected, y],
               color="#00796b", s=22, alpha=0.85, label=f"Both items: {selected.sum()}")
    if x == "TopSpeed" and y == "WhperKm":
        quick = int((selected & items["Quick acceleration"]).sum())
        ax.text(0.03, 0.96, f"{quick}/{selected.sum()} also accelerate in ≤ 6 s",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.9, edgecolor="#dddddd"))
    ax.axvline(xt, color="#b85c38", linestyle="--")
    ax.axhline(yt, color="#b85c38", linestyle="--")
    ax.set(xlabel=xl, ylabel=yl, title=f"Pearson r = {corr.loc[x, y]:.3f}")
    ax.legend(loc="lower right" if y == "WhperKm" else "best", fontsize=9)
    ax.grid(alpha=0.15)
fig.suptitle("Comparing numeric relationships with symbolic rule conditions", fontsize=15)
fig.tight_layout()
fig.savefig(output / "rule_correlation_comparison.png", dpi=220)
plt.close(fig)

# Pairwise comparison for reporting
links = [("Battery", "Range"), ("TopSpeed", "To100sec"),
         ("TopSpeed", "Price"), ("WhperKm", "TopSpeed"),
         ("WhperKm", "To100sec"), ("WhperKm", "Price")]
print("\nPearson r and mutual information for selected pairs:")
for x, y in links:
    print(f"{x} - {y}: r={corr.loc[x,y]:.3f}, MI={mi.loc[x,y]:.3f} bits")
print("\nResults saved in", output)

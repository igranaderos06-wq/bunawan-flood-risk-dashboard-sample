"""Data mining functions: K-Means, hierarchical clustering, association rules,
risk watchlist, and plain-language insights. No Streamlit code lives here, so
every function can be tested on its own."""
import importlib.util
import math

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

HAS_MLXTEND = importlib.util.find_spec("mlxtend") is not None

DEFAULT_FEATURES = ["depth_m", "duration_days", "persons_displaced",
                    "houses_damaged", "damage_php_m", "casualty_rate"]
OUTCOME_PREFIXES = ("Severity=", "Casualties=", "Cluster=")


# ----------------------------------------------------------------- clustering
def _cluster_names(k):
    if k == 2:
        return ["Lower impact", "Severe impact"]
    if k == 3:
        return ["Low impact", "Moderate impact", "Severe impact"]
    names = [f"Tier {i + 1}" for i in range(k)]
    names[0] += " (lowest)"
    names[-1] += " (most severe)"
    return names


def run_kmeans(df, features, k, seed=42):
    """K-Means on Z-score standardized features. Clusters are named by their
    mean damage index, lowest to highest."""
    X = StandardScaler().fit_transform(df[features])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    raw = km.labels_
    order = df.groupby(raw)["damage_index"].mean().sort_values().index.tolist()
    names = _cluster_names(k)
    mapping = {old: names[rank] for rank, old in enumerate(order)}
    labels = pd.Series(raw, index=df.index).map(mapping)
    return {
        "X": X, "raw_labels": raw, "labels": labels, "names": names,
        "silhouette": float(silhouette_score(X, raw)),
        "davies_bouldin": float(davies_bouldin_score(X, raw)),
        "inertia": float(km.inertia_),
    }


def k_scan(df, features, k_max=6, seed=42):
    """Elbow / silhouette scan for k = 2..k_max."""
    X = StandardScaler().fit_transform(df[features])
    rows = []
    for k in range(2, min(k_max, len(df) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_),
                     "davies_bouldin": davies_bouldin_score(X, km.labels_)})
    return pd.DataFrame(rows)


def run_hierarchical(X, k, kmeans_raw_labels):
    """Ward-linkage hierarchical clustering as a cross-check on K-Means."""
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    return {"silhouette": float(silhouette_score(X, hc.labels_)),
            "agreement_ari": float(adjusted_rand_score(kmeans_raw_labels, hc.labels_))}


def cluster_profile(df, labels, features, names):
    out = df.assign(Cluster=labels).groupby("Cluster")[features + ["damage_index"]].mean().round(2)
    out.insert(0, "Events", df.assign(Cluster=labels).groupby("Cluster").size())
    return out.reindex([n for n in names if n in out.index])


# ------------------------------------------------------- association rules
def to_transactions(df, cluster_labels=None):
    """Discretize event attributes into boolean 'Key=Value' items."""
    cols = {
        "Cause": df["cause"],
        "Season": df["season"],
        "Onset": df["onset"],
        "Purok": df["purok"],
        "Depth": pd.cut(df["depth_m"], [0, 1.0, 1.5, 99], right=False,
                        labels=["Shallow (<1.0 m)", "Moderate (1.0-1.5 m)", "Deep (1.5 m+)"]).astype(str),
        "Duration": np.where(df["duration_days"] <= 3, "Short (3 days or less)", "Long (over 3 days)"),
        "Rainfall": pd.cut(df["rainfall_mm"], [0, 180, 260, 9999], right=False,
                           labels=["Moderate (<180 mm)", "Heavy (180-259 mm)", "Extreme (260 mm+)"]).astype(str),
        "Casualties": np.where(df["casualties"] > 0, "Some", "None"),
        "Severity": df["severity"],
    }
    if cluster_labels is not None:
        cols["Cluster"] = cluster_labels
    T = pd.DataFrame(index=df.index)
    for key, series in cols.items():
        series = pd.Series(series, index=df.index)
        for val in sorted(series.dropna().unique()):
            T[f"{key}={val}"] = (series == val).values
    return T


def apriori_builtin(T, min_support, max_len=3):
    """Level-wise Apriori over a boolean DataFrame. Returns {frozenset: support}."""
    cols = list(T.columns)
    masks = {i: T[c].values for i, c in enumerate(cols)}
    level = {(i,): masks[i].mean() for i in masks if masks[i].mean() >= min_support}
    found = dict(level)
    prev = sorted(level)
    size = 1
    while prev and size < max_len:
        prev_set = set(prev)
        cands = set()
        for a in prev:
            for b in prev:
                if a[:-1] == b[:-1] and a[-1] < b[-1]:
                    c = a + (b[-1],)
                    if all(tuple(x for x in c if x != y) in prev_set for y in c):
                        cands.add(c)
        new = {}
        for c in cands:
            m = masks[c[0]].copy()
            for j in c[1:]:
                m &= masks[j]
            s = m.mean()
            if s >= min_support:
                new[c] = s
        found.update(new)
        prev = sorted(new)
        size += 1
    return {frozenset(cols[i] for i in key): float(v) for key, v in found.items()}


def mine_itemsets(T, min_support, algorithm="Apriori (built-in)", max_len=3):
    if algorithm.startswith("FP-Growth") and HAS_MLXTEND:
        from mlxtend.frequent_patterns import fpgrowth
        res = fpgrowth(T, min_support=min_support, use_colnames=True, max_len=max_len)
        return {frozenset(r.itemsets): float(r.support) for r in res.itertuples()}
    return apriori_builtin(T, min_support, max_len)


def build_rules(itemsets, targets, min_conf=0.6, min_lift=1.0):
    """Rules {conditions} -> outcome. Consequents come from `targets`;
    antecedents never contain outcome-type items (severity, casualties, cluster)."""
    rows = []
    targets = set(targets)
    for items, supp in itemsets.items():
        if len(items) < 2:
            continue
        for cons in items & targets:
            ante = items - {cons}
            if any(a.startswith(OUTCOME_PREFIXES) for a in ante):
                continue
            ante_supp = itemsets.get(ante)
            cons_supp = itemsets.get(frozenset([cons]))
            if not ante_supp or not cons_supp:
                continue
            conf = supp / ante_supp
            lift = conf / cons_supp
            if conf < min_conf or lift < min_lift:
                continue
            conv = math.inf if conf >= 1 else (1 - cons_supp) / (1 - conf)
            rows.append({"Conditions (if)": " + ".join(sorted(ante)), "Outcome (then)": cons,
                         "Support": round(supp, 3), "Confidence": round(conf, 3),
                         "Lift": round(lift, 2),
                         "Conviction": round(conv, 2) if math.isfinite(conv) else math.inf})
    cols = ["Conditions (if)", "Outcome (then)", "Support", "Confidence", "Lift", "Conviction"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return (pd.DataFrame(rows).sort_values(["Lift", "Confidence", "Support"], ascending=False)
            .reset_index(drop=True))


# --------------------------------------------------------------- decision support
def _norm(s):
    span = s.max() - s.min()
    return (s - s.min()) / span if span else s * 0


def build_watchlist(df, window_years=3, high_cut=60, med_cut=30):
    """Purok risk score from events in the most recent `window_years`."""
    ref = int(df["year"].max())
    recent = df[df["year"] > ref - window_years]
    puroks = sorted(df["purok"].unique())
    g = recent.groupby("purok")
    t = pd.DataFrame(index=puroks)
    t["Events"] = g.size().reindex(puroks).fillna(0).astype(int)
    t["High events"] = g["severity"].apply(lambda s: (s == "High").sum()).reindex(puroks).fillna(0).astype(int)
    t["Casualties"] = g["casualties"].sum().reindex(puroks).fillna(0).astype(int)
    t["Avg damage index"] = g["damage_index"].mean().reindex(puroks).fillna(0).round(1)
    t["Main cause"] = g["cause"].agg(lambda s: s.mode().iat[0]).reindex(puroks).fillna("None recorded")
    t["Usual onset"] = g["onset"].agg(lambda s: s.mode().iat[0]).reindex(puroks).fillna("-")
    score = (0.20 * _norm(t["Events"]) + 0.30 * _norm(t["High events"])
             + 0.25 * _norm(t["Casualties"]) + 0.25 * _norm(t["Avg damage index"])) * 100
    t["Risk score"] = score.round(1)
    t["Priority"] = np.where(t["Risk score"] >= high_cut, "High",
                             np.where(t["Risk score"] >= med_cut, "Medium", "Low"))
    action = {
        "High": "Pre-position boats and relief goods; start preemptive evacuation on heavy-rain advisories.",
        "Medium": "Verify evacuation routes; monitor creek levels; send door-to-door advisories.",
        "Low": "Keep baseline monitoring and community drills.",
    }
    office = {"High": "MDRRMO, BDRRMC, MSWDO", "Medium": "BDRRMC, MDRRMO", "Low": "BDRRMC"}
    t["Recommended action"] = t["Priority"].map(action)
    t["Responsible office"] = t["Priority"].map(office)
    t = t.reset_index(names="Purok").sort_values("Risk score", ascending=False).reset_index(drop=True)
    return t, f"{ref - window_years + 1}-{ref}"


# ---------------------------------------------------------------------- insights
def annual_summary(df):
    return (df.groupby("year").agg(
        Events=("event_id", "count"), Families=("families_affected", "sum"),
        Displaced=("persons_displaced", "sum"), Houses=("houses_damaged", "sum"),
        Damage_PHP_M=("damage_php_m", "sum"), Dead=("dead", "sum"),
        Injured=("injured", "sum"), Missing=("missing", "sum")).round(1).reset_index())


def build_insights(df):
    """List of (level, title, text); level is info | warning | error | success."""
    out = []
    if df.empty:
        return out
    m = df.groupby("month_name").size()
    top_m = m.sort_values(ascending=False).head(3)
    share = top_m.sum() / len(df)
    out.append(("info", "Peak flood months",
                f"{', '.join(top_m.index)} account for {share:.0%} of recorded events."))
    dmg = df.groupby("cause")["damage_php_m"].sum().sort_values(ascending=False)
    out.append(("warning", "Costliest cause",
                f"{dmg.index[0]} floods caused PHP {dmg.iloc[0]:.1f}M of damage "
                f"({dmg.iloc[0] / dmg.sum():.0%} of the total)."))
    pk = df.groupby("purok").size().sort_values(ascending=False)
    out.append(("error", "Most frequently flooded purok",
                f"{pk.index[0]} recorded {pk.iloc[0]} events, the most of any purok."))
    worst = df.loc[df["damage_index"].idxmax()]
    out.append(("error", "Worst event on record",
                f"{worst['event_id']} ({worst['event_date']:%b %d, %Y}): {worst['cause']}, "
                f"{worst['depth_m']} m deep, {int(worst['persons_displaced']):,} persons displaced, "
                f"{int(worst['casualties'])} casualties."))
    night = df[df["onset"] == "Night"]
    day = df[df["onset"] == "Day"]
    if len(night) and len(day):
        out.append(("warning", "Night onset is riskier",
                    f"Night floods averaged {night['casualties'].mean():.1f} casualties per event "
                    f"versus {day['casualties'].mean():.1f} for daytime floods."))
    last = int(df["year"].max())
    recent = (df["year"] > last - 3).sum()
    before = ((df["year"] <= last - 3) & (df["year"] > last - 6)).sum()
    if before:
        change = (recent - before) / before
        word = "up" if change > 0 else "down" if change < 0 else "unchanged"
        out.append(("success" if change <= 0 else "warning", "Recent trend",
                    f"{recent} events in {last - 2}-{last} versus {before} in {last - 5}-{last - 3} "
                    f"({word} {abs(change):.0%})." if change else
                    f"{recent} events in both three-year windows."))
    return out


def executive_brief(df, watch, window_label, rules, cluster_counts):
    lines = [
        "# Executive Risk Brief: Bunawan Brook, Agusan del Sur",
        "",
        f"- Records analysed: {len(df)} flood events, {int(df['year'].min())}-{int(df['year'].max())}.",
        f"- Total impact: {int(df['persons_affected'].sum()):,} persons affected, "
        f"{int(df['houses_damaged'].sum()):,} houses damaged, PHP {df['damage_php_m'].sum():.1f}M damage, "
        f"{int(df['dead'].sum())} dead / {int(df['injured'].sum())} injured / {int(df['missing'].sum())} missing.",
    ]
    if cluster_counts is not None:
        lines.append("- Severity clusters: " + "; ".join(f"{k}: {v}" for k, v in cluster_counts.items()) + ".")
    hi = watch[watch["Priority"] == "High"]
    lines.append(f"- Watchlist ({window_label}): "
                 + (f"{len(hi)} high-priority purok(s): {', '.join(hi['Purok'])}." if len(hi)
                    else "no high-priority puroks."))
    if rules is not None and len(rules):
        r = rules.iloc[0]
        lines.append(f"- Strongest pattern: if {r['Conditions (if)']} then {r['Outcome (then)']} "
                     f"(confidence {r['Confidence']:.0%}, lift {r['Lift']}).")
    lines += ["", "Recommended actions: pre-position resources in high-priority puroks before forecast "
              "heavy rain, and prioritize night-time early warning. Validate all flags with MDRRMO "
              "field assessment before committing budgets.",
              "", "Note: indicators are descriptive decision aids, not predictions."]
    return "\n".join(lines)

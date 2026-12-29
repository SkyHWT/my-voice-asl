"""Paired phrase-bank comparisons. No pose files, labels or weights ship here."""
import numpy as np

if __package__:
    from .metrics import draw, evaluate, rejection, resample
    from .phrase_ranker import score
else:
    from metrics import draw, evaluate, rejection, resample
    from phrase_ranker import score

BASE = "3-ext-mean"
REFERENCES = ("0-ext-mean", BASE, "5-ext-mean", "3-short10-mean", "5-short10-mean")
GRID = tuple(f"{v}-{bg}-{f}" for v in (3,5) for bg in ("ext","short10","short25")
             for f in ("mean","median","normalized","calibrated"))
SIZES = (10,30)


def best_method(results):
    def objective(name):
        m = results[name]
        return (.5*m["30"]["top1"]["mean"] + .25*m["30"]["top3"]["mean"]
                + .15*m["10"]["top1"]["mean"] + .1*m["10"]["top3"]["mean"])
    def preference(name):
        n, bg, method = name.split("-")
        return (int(n), 10 if bg == "short10" else 25, method != "mean", name)
    peak = max(objective(name) for name in GRID)
    return min((name for name in GRID if objective(name) >= peak-.002), key=preference)


def rank_report(labels, sources, valid, n_intents, make_features, weights, subgroups,
                policy=None):
    """Fit thresholds on validation, or use only fixed methods and thresholds for final scoring."""
    y = np.asarray(labels)
    sources = np.asarray(sources)
    valid = np.asarray(valid, dtype=bool)
    if y.shape != sources.shape or y.shape != valid.shape or not len(y):
        raise ValueError("Every attempted clip needs a target, source and validity flag")
    if not np.issubdtype(y.dtype, np.integer) or (y < 0).any() or (y >= n_intents).any():
        raise ValueError("Unrecognized target index")
    is_tune = policy is None
    names = list(dict.fromkeys(REFERENCES + GRID)) if is_tune else list(policy["methods"])
    draws = {k:draw(y,k,n_intents) for k in SIZES}
    predictions = {}
    summaries = {}
    for name in names:
        v,bg,method = name.split("-")
        x = score(make_features(int(v), bg),method,weights.get(v+"-"+bg))
        if x.shape != (len(y), n_intents) or not np.isfinite(x).all():
            raise ValueError("Invalid score matrix")
        predictions[name] = {}
        summaries[name] = {}
        for k,scene in draws.items():
            z = evaluate(x,scene,valid)
            rows = predictions[name][str(k)] = {m:z[m] for m in ("top1","top3")}
            item = summaries[name][str(k)] = {m:resample(r,sources) for m,r in rows.items()}
            threshold = None if is_tune else policy["thresholds"][name][str(k)]
            item["gate"] = rejection(z,threshold)
    if is_tune:
        winner = best_method(summaries)
        matched = winner.rsplit("-",1)[0]+"-mean"
        methods = list(dict.fromkeys((*REFERENCES,matched,winner)))
        thresholds = {name:{k:z["gate"]["threshold"] for k,z in summaries[name].items()} for name in methods}
        policy = dict(chosen=winner,matched=matched,methods=methods,thresholds=thresholds)
    chosen = policy["chosen"]
    baseline = policy["matched"]
    changes = {}
    for comparator in dict.fromkeys([BASE,baseline]):
        changes[comparator] = {}
        for k,p in predictions[chosen].items():
            changes[comparator][k] = {m:resample(row-predictions[comparator][k][m],sources)
                                      for m,row in p.items()}
    groups = {}
    for label,idx in subgroups.items():
        if not np.any(idx): continue
        groups[label] = {name:{m:resample(row[idx],sources[idx])
                               for m,row in predictions[name]["30"].items()}
                         for name in dict.fromkeys((BASE,chosen))}
    return dict(clips=len(y),intents=int(n_intents),sources=len(set(sources)),
                missing=int((~valid).sum()),results=summaries,
                chosen=chosen,matched=baseline,paired_delta=changes,subgroups30=groups),policy

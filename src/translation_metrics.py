"""Automatic diagnostics for unprompted translations, plus anonymous rating summaries."""
from collections import Counter
import re
import numpy as np
if __package__:
    from .metrics import resample
else:
    from metrics import resample


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text.casefold().replace("’","'"))


def edits(a,b):
    last = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row = [i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,last[j]+1,last[j-1]+(x!=y)))
        last = row
    return last[-1]


def compare(refs,translations):
    if len(refs)!=len(translations) or not refs:
        raise ValueError("Expected one translation per reference, including failures")
    distances,words,overlap,exact,blank = 0,0,0.,0,0
    for reference,hypothesis in zip(refs,translations):
        a,b = tokens(reference),tokens(hypothesis)
        distances += edits(a,b)
        words += len(a)
        overlap += 2*sum((Counter(a)&Counter(b)).values())/max(1,len(a)+len(b))
        exact += int(a==b and bool(a))
        blank += int(not b)
    return dict(n=len(refs),empty=blank,exact=exact,edits=distances,words=words,
                WER=distances/max(words,1),F1=overlap/len(refs))


def select_decoder(first,consensus):
    if consensus["WER"] < first["WER"] and consensus["F1"] >= first["F1"]:
        return "consensus"
    return "first"


def summarize_votes(keys, vote_a, vote_b, sources, groups):
    a,b = [[votes[k] if k else "X" for k in keys] for votes in (vote_a,vote_b)]
    if not set(a+b) <= {"S","M","X"} or len(keys)!=len(sources):
        raise ValueError("Unexpected grade or denominator")
    correct = np.array([x==y=="S" and bool(k) for x,y,k in zip(a,b,keys)])
    sub = {label:resample(correct[mask],np.asarray(sources)[mask])
           for label,mask in groups.items() if np.any(mask)}
    return dict(full=int(correct.sum()),agreement=sum(x==y for x,y in zip(a,b)),
                partial_or_full=sum(x!="X" and y!="X" for x,y in zip(a,b)),
                strict=resample(correct,sources),subgroups=sub)

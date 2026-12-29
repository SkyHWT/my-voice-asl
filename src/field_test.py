"""Local enrollment pilot. Ten intents, three independent takes, no speech or file output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

if __package__:
    from .matcher import Clip, PhraseBank
else:
    from matcher import Clip, PhraseBank


def _check_shape(rows):
    if len(rows) != 10 or any(not isinstance(row, (list, tuple)) or len(row) != 3
                              for row in rows):
        raise ValueError("Supply ten rows with three takes each. Use None for failed takes.")


def _digest(a):
    data = np.ascontiguousarray(a, dtype=np.float32)
    h = sha256(str(data.shape).encode())
    h.update(data.tobytes())
    return h.hexdigest()


def _validate(rows):
    _check_shape(rows)
    sources, fingerprints, states, widths = set(), set(), set(), set()
    for row in rows:
        for c in row:
            if c is None:
                continue
            if not isinstance(c, Clip) or not c.source.strip() or not c.fingerprint.strip():
                raise ValueError("Use Clip.from_hidden for each successful take")
            if (c.frames.ndim != 2 or not all(c.frames.shape)
                    or c.mean.shape != (c.frames.shape[1],)
                    or not np.isfinite(c.frames).all() or not np.isfinite(c.mean).all()):
                raise ValueError("Invalid clip. Use None for failed takes.")
            source = c.source.strip()
            fingerprint = c.fingerprint.strip()
            signature = (_digest(c.frames), _digest(c.mean))
            if source in sources or fingerprint in fingerprints or signature in states:
                raise ValueError("Each take must use a separate, non-duplicated recording")
            sources.add(source)
            fingerprints.add(fingerprint)
            states.add(signature)
            widths.add(c.frames.shape[1])
    if len(widths) > 1:
        raise ValueError("All states must come from the same encoder")


def _arm(rows, count):
    refs = {f"p{i:02d}": row[:count] for i, row in enumerate(rows, 1)}
    missing = sum(c is None for takes in refs.values() for c in takes)
    bank = None if missing else PhraseBank(refs)
    top1 = top3 = failures = 0
    for target, (_, _, query) in zip(refs, rows):
        if bank is None or query is None:
            failures += 1
            continue
        try:
            choices = [s.text for s in bank.suggest(query, method="cosine")]
        except (FloatingPointError, ValueError):
            failures += 1
            continue
        if not choices:
            failures += 1
            continue
        top1 += int(choices[0] == target)
        top3 += int(target in choices[:3])
    return dict(queries=len(rows), failures=failures, missing_references=missing,
                bank_ready=bank is not None, top1=top1, top3=top3,
                top1_rate=top1/len(rows), top3_rate=top3/len(rows))


def evaluate(takes):
    """Rows are independent intents, each holding (reference 1, reference 2, query) or None slots."""
    rows = list(takes)
    _validate(rows)
    return dict(intents=len(rows), attempts=3*len(rows), auto_speak=False,
                missing_queries=sum(row[2] is None for row in rows),
                one_reference=_arm(rows, 1), two_references=_arm(rows, 2))


def _load_clip(path, source):
    try:
        with np.load(path, allow_pickle=False) as z:
            h = np.asarray(z["hidden"], dtype=np.float32)
        return Clip.from_hidden(source, _digest(h), h)
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError, FloatingPointError):
        return None


def read_manifest(manifest):
    """Read a trusted local manifest and existing sibling NPZ files, returning no paths or text."""
    manifest = Path(manifest).resolve()
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Expected an array of ten rows")
    _check_shape(rows)
    sources, paths = set(), set()
    for row in rows:
        for i, entry in enumerate(row):
            if entry is None:
                continue
            if (not isinstance(entry, dict) or set(entry) != {"source", "file"}
                    or not all(isinstance(v, str) and v.strip() for v in entry.values())):
                raise ValueError("Each entry needs a source and file, or null for a failed take")
            source = entry["source"].strip()
            name = Path(entry["file"])
            path = (manifest.parent / name).resolve()
            if (name.is_absolute() or path.suffix.lower() != ".npz"
                    or manifest.parent not in path.parents):
                raise ValueError("Use a relative NPZ path inside the manifest directory")
            if source in sources or path in paths:
                raise ValueError("Repeated source or path")
            sources.add(source)
            paths.add(path)
            row[i] = _load_clip(path, source)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(read_manifest(args.manifest))
    except (OSError, ValueError) as error:
        if isinstance(error, OSError):
            parser.error("Cannot read the local manifest")
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

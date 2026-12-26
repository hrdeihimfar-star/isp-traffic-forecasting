"""Check the original snapshot, optionally also the restored archive inventory."""
from pathlib import Path
import argparse, hashlib, json
root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--restored', action='store_true')
args = parser.parse_args()
errors = []
def digest(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
        return h.hexdigest()
lines = (root / 'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
for line in lines:
    expected, name = line.split('  ', 1)
    p = root / name
    if not p.is_file() or digest(p) != expected:
        errors.append(name)
if args.restored:
    files = json.loads((root / 'provenance/restored_sizes.json').read_text())
    for name, size in files.items():
        p = root / name
        if not p.is_file() or p.stat().st_size != size:
            errors.append(name)
    p = root / 'results_v2/main_full_h6/locked.json'
    if not p.is_file() or digest(p) != '5266c5fe319c964e9c3534e486e5b189283e724e0be55f28d5169fd0615f2a7a':
        errors.append('Restored H6 lock mismatch')
if errors:
    raise SystemExit('Missing or changed:\n' + '\n'.join(errors))
print('SHA-256 OK:', len(lines), 'files')
if args.restored:
    print('Restored file sizes OK:', len(files), 'files; H6 lock SHA-256 OK')

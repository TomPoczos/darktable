#!/bin/bash
# Installs the digitized spektrafilm profiles (the PoLUT spectrafilm-digitizer's
# Tri-X / T-Max / Tech Pan / Ilford films and Multigrade / Polymax papers) into
# every data pack the spektrafilm module can load, so they show up in its film
# and paper lists.
#
# Where the module looks: _pack_dir() in src/iop/spektrafilm.c builds
# g_get_user_data_dir()/darktable/spektrafilm, i.e.
# ${XDG_DATA_HOME:-~/.local/share}/darktable/spektrafilm, and the pack it uses
# is either that directory itself (installed by hand) or one of its
# packs/<lut hash>/ subdirectories (downloaded). --configdir does not move it,
# so devconfig/spektrafilm is NOT read by the dev build.
#
# A profile is "registered" by existing as <pack>/profiles/<stock>.json:
# _scan_profiles() globs that directory, and the render path opens
# profiles/<stock>.json by the stock name from the profile's own info.stock,
# so the file is named after info.stock, not after its source path. Stocks
# that pack.json does not know render with the module's fallbacks (C0 M50 Y50
# neutral print filtration, generic halation / grain / couplers).
#
# A newly downloaded pack is a new packs/<hash>/ directory without these
# profiles: re-run this script after a download. Restart darktable after
# running it; there is no live reload.
#
# Usage:
#   ./import-spektrafilm-profiles.sh [--dry-run] [--source DIR] [SPEKTRAFILM_DIR...]
#
#   --source DIR       where the profiles come from: a digitizer outputs/ tree
#                      (.../<stock>/profile.json) or any directory of profile
#                      *.json files, searched recursively. Default:
#                      $SPEKTRAFILM_PROFILES_SRC, else the PoLUT digitizer's outputs/
#   SPEKTRAFILM_DIR    spektrafilm data dir(s) to install into, instead of the
#                      default ${XDG_DATA_HOME:-~/.local/share}/darktable/spektrafilm.
#                      Flatpak darktable, for instance:
#                      ~/.var/app/org.darktable.Darktable/data/darktable/spektrafilm

set -euo pipefail

SOURCE="${SPEKTRAFILM_PROFILES_SRC:-$HOME/Pictures/LUTs/PoLUT/tools/spectrafilm-digitizer/outputs}"
DRY_RUN=0
ROOTS=()

while [ $# -gt 0 ]; do
  case "$1" in
    -n|--dry-run) DRY_RUN=1 ;;
    -s|--source)  shift; SOURCE="${1:?--source needs a directory}" ;;
    -h|--help)    sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    -*)           echo "error: unknown option $1" >&2; exit 1 ;;
    *)            ROOTS+=("$1") ;;
  esac
  shift
done

[ ${#ROOTS[@]} -eq 0 ] && ROOTS=("${XDG_DATA_HOME:-$HOME/.local/share}/darktable/spektrafilm")

if [ ! -d "$SOURCE" ]; then
  echo "error: profile source not found: $SOURCE" >&2
  echo "       (run the digitizer's 'uv run main.py' first, or pass --source)" >&2
  exit 1
fi

# every loadable pack under the given roots: the root itself when it holds a
# pack, plus each downloaded packs/<hash>/. sf_fetch requires all three of
# pack.json, spectra_lut.f32 and profiles/ before it will use a pack.
PACKS=()
for root in "${ROOTS[@]}"; do
  for dir in "$root" "$root"/packs/*; do
    [ -f "$dir/pack.json" ] && [ -f "$dir/spectra_lut.f32" ] && [ -d "$dir/profiles" ] \
      && PACKS+=("$dir")
  done
done

if [ ${#PACKS[@]} -eq 0 ]; then
  echo "error: no spektrafilm data pack under: ${ROOTS[*]}" >&2
  echo "       install one first (the module's download button does that)," >&2
  echo "       then re-run this script to add the profiles to it" >&2
  exit 1
fi

mapfile -t SOURCES < <(find "$SOURCE" -type f -name '*.json' | sort)
if [ ${#SOURCES[@]} -eq 0 ]; then
  echo "error: no *.json profiles under $SOURCE" >&2
  exit 1
fi

# One python pass validates every source and prints "<stock>\t<path>" for the
# profiles to install. Rejected: files without info.stock / info.stage / data
# (not profiles), stock names that are not a plain file name, and two sources
# claiming one stock with different contents.
mapfile -t PLAN < <(python3 -I - "${SOURCES[@]}" <<'PY'
import json, re, sys
seen = {}
bad = False
other = 0
for path in sys.argv[1:]:
    try:
        with open(path, 'rb') as fh:
            raw = fh.read()
        prof = json.loads(raw)
    except (OSError, ValueError) as e:
        print(f'skipping {path}: {e}', file=sys.stderr)
        continue
    # the digitizer keeps its intermediate curve data as json beside the
    # profiles; anything without an info header is that, not a broken profile
    if not isinstance(prof, dict) or 'info' not in prof:
        other += 1
        continue
    info = prof['info']
    stock = info.get('stock') if isinstance(info, dict) else None
    if not stock or info.get('stage') not in ('filming', 'printing') or 'data' not in prof:
        print(f'skipping {path}: profile without stock, stage or data', file=sys.stderr)
        continue
    if not re.fullmatch(r'[A-Za-z0-9_.+-]+', stock):
        print(f'error: {path}: stock name {stock!r} is not a plain file name', file=sys.stderr)
        bad = True
        continue
    if stock in seen:
        if seen[stock][1] != raw:
            print(f'error: {seen[stock][0]} and {path} both claim stock {stock!r}', file=sys.stderr)
            bad = True
        continue
    seen[stock] = (path, raw)
if bad:
    sys.exit(1)
if other:
    print(f'({other} non-profile json file(s) ignored)', file=sys.stderr)
for stock, (path, _) in sorted(seen.items()):
    print(f'{stock}\t{path}')
PY
)

if [ ${#PLAN[@]} -eq 0 ]; then
  echo "error: nothing to install from $SOURCE" >&2
  exit 1
fi

echo "source: $SOURCE (${#PLAN[@]} profile(s))"

for pack in "${PACKS[@]}"; do
  # stocks pack.json names (render defaults, neutral filters) are the pack's
  # own upstream profiles: refuse to replace one of those with a digitized file
  mapfile -t UPSTREAM < <(python3 -I -c '
import json, sys
p = json.load(open(sys.argv[1]))
for k in ("film_render_defaults", "neutral_print_filters"):
    for s in (p.get(k) or {}):
        print(s)' "$pack/pack.json")

  added=0 updated=0 same=0 refused=0
  for entry in "${PLAN[@]}"; do
    stock="${entry%%$'\t'*}"
    src="${entry#*$'\t'}"
    dest="$pack/profiles/$stock.json"
    if [ -f "$dest" ] && cmp -s "$src" "$dest"; then
      same=$((same + 1))
      continue
    fi
    if printf '%s\n' "${UPSTREAM[@]}" | grep -qxF -- "$stock"; then
      echo "  refusing $stock: the pack ships its own profile of that name" >&2
      refused=$((refused + 1))
      continue
    fi
    if [ -f "$dest" ]; then
      updated=$((updated + 1))
    else
      added=$((added + 1))
    fi
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "  [dry-run] $src -> $dest"
    else
      # copy then rename, so darktable never reads a half-written profile
      cp "$src" "$dest.tmp.$$"
      mv -f "$dest.tmp.$$" "$dest"
    fi
  done
  echo "$pack: $added added, $updated updated, $same unchanged, $refused refused"
done

if [ "$DRY_RUN" -eq 1 ]; then
  echo "dry run: nothing was written"
else
  echo "restart darktable to pick up the profiles"
fi

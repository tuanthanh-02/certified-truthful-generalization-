#!/usr/bin/env bash
# Fetch the public inputs every result in the paper was computed on, from their own distributors, and
# check each against the sha256 or commit it was used at.  Nothing here is redistributed by this project.
#   TAB (Pilan et al. 2022)        -> data/tab      (git, pinned commit; or $TAB_ROOT)
#   SPIA                           -> data/spia     (git, pinned commit; or $SPIA_ROOT)
#   UCI Adult (CC BY 4.0)          -> data/adult/raw
#   DB-Bio (Apache-2.0, HF, pinned revision) -> data/dbbio/raw
#   ICD-10-CM FY2026 (CDC, public domain) and ISCO-08 (ILO) -> data/taxonomies/raw
# Needs git, curl, unzip and sha256sum.
set -euo pipefail
cd "$(dirname "$0")/.."

clone() {  # dir url commit
  [ -d "$1/.git" ] || git clone -q "$2" "$1"
  git -C "$1" -c advice.detachedHead=false checkout -q "$3"
  echo "$1 at $(git -C "$1" rev-parse --short HEAD)"
}
clone data/tab  https://github.com/NorskRegnesentral/text-anonymization-benchmark.git 558e09e26d6b36f5f78440074e6a233946d98bd9
clone data/spia https://github.com/maisonOP/spia.git 3fa78a1b3c75788c6294f40024fc79e1ef42923f

check() {  # file sha256
  echo "$2  $1" | sha256sum -c --quiet - || { echo "$1 is not the file the results were computed on"; exit 1; }
  echo "$1 ok"
}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir -p data/adult/raw data/taxonomies/raw data/dbbio/raw

if [ ! -f data/adult/raw/adult.data ] || [ ! -f data/adult/raw/adult.test ]; then
  curl -fsSL -o "$tmp/adult.zip" https://archive.ics.uci.edu/static/public/2/adult.zip
  unzip -p "$tmp/adult.zip" adult.data > data/adult/raw/adult.data
  unzip -p "$tmp/adult.zip" adult.test > data/adult/raw/adult.test
fi
check data/adult/raw/adult.data 5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d
check data/adult/raw/adult.test a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05

if [ ! -f data/taxonomies/raw/icd10cm-tabular-2026.xml ]; then
  curl -fsSL -o "$tmp/icd.zip" "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2026/icd10cm-table%20and%20index-2026.zip"
  unzip -p "$tmp/icd.zip" '*icd10cm-tabular-2026.xml' > data/taxonomies/raw/icd10cm-tabular-2026.xml
fi
check data/taxonomies/raw/icd10cm-tabular-2026.xml 81f928efebb8f83d89e7265d6ba9fb72c9f853c80b92723021a9bfdde000d266

[ -f data/taxonomies/raw/isco08_structure_en.xlsx ] || curl -fsSL -o data/taxonomies/raw/isco08_structure_en.xlsx   "https://www.ilo.org/ilostat-files/ISCO/newdocs-08-2021/ISCO-08/ISCO-08%20EN%20Structure%20and%20definitions.xlsx"
check data/taxonomies/raw/isco08_structure_en.xlsx df10744491b4216ed3580e8263b6324502e774c16667a1d7ecdbee50e85505e7

DBBIO=https://huggingface.co/datasets/gabrielloiseau/DB-Bio/resolve/1f0465475dfe87197f37fa55928dae5ca8e0cca0
for sp in train:36962e85aa8a74f0da9cbfb470f111596bcb59c13ac9ad5ace7395f25d64ade9 \
          val:640e34fd580e9728070f2adc44111e0591e0da58778aed322939a496dc5a42e0 \
          test:7d6146d70a423ec48b46d25c2de0ec18d88242cb1370b4ac09dc5f3e57c855a0; do
  f=data/dbbio/raw/${sp%%:*}.jsonl
  [ -f "$f" ] || curl -fsSL -o "$f" "$DBBIO/${sp%%:*}.jsonl"
  check "$f" "${sp#*:}"
done

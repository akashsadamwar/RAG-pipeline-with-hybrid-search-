#!/usr/bin/env bash
# Downloads part of the public GitLab handbook, pinned so evaluation scores stay comparable.
set -euo pipefail

commit=3648f36ca0cbccf725678428a8d1e6a5fb123053
dest="${1:-data/handbook}"
sections=(communication hiring people-group people-policies security total-rewards)

mkdir -p "$dest"
cd "$dest"
[ -d .git ] || git init -q
git remote get-url origin >/dev/null 2>&1 ||
  git remote add origin https://gitlab.com/gitlab-com/content-sites/handbook.git
git sparse-checkout set "${sections[@]/#/content/handbook/}"
git fetch -q --depth 1 --filter=blob:none origin "$commit"
git checkout -q "$commit"
echo "$(find content/handbook -name '*.md' | wc -l) pages in $dest/content/handbook"

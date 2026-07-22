#!/usr/bin/env bash
set -euo pipefail

OWNER="${GITHUB_OWNER:-Chester-031}"
REPO="${GITHUB_REPO:-Isaac-Go2-Low-Level-RL}"
REMOTE_URL="git@github.com:${OWNER}/${REPO}.git"

if [[ ! -d .git ]]; then
  git init -b main
fi

git add README.md .gitignore init_git_remote.sh cluster scripts source

if ! git diff --cached --quiet; then
  git commit -m "Initialize self-trained Go2 low-level RL mainline"
fi

if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  if gh repo view "${OWNER}/${REPO}" >/dev/null 2>&1; then
    if ! git remote get-url origin >/dev/null 2>&1; then
      git remote add origin "${REMOTE_URL}"
    fi
    git push -u origin main
  else
    gh repo create "${OWNER}/${REPO}" \
      --private \
      --source=. \
      --remote=origin \
      --push
  fi
else
  cat <<EOF
Git repository initialized and committed.

Create an EMPTY private GitHub repository:
  ${OWNER}/${REPO}

Then run:
  git remote add origin ${REMOTE_URL}
  git push -u origin main
EOF
fi

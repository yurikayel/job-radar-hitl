# Public Release Checklist — `job-radar-hitl`

> **Current Status:** **Option B (Clean Orphan Snapshot) has already been executed.** `main` was rewritten to the clean orphan root `7d491c5`, initial commit `68b9329` is absent from `main`, **45/45 blobs** passed the full-blob scan, and the repository remains `isPrivate: true`.
>
> **Only remaining decision before flipping visibility:** choose how to handle server-side `refs/pull/*` and GitHub Actions logs that may still reference pre-rewrite history:
> 1. **Stay private** (`isPrivate: true`, no further action),
> 2. **Publish a brand-new public repository** from the clean orphan snapshot and archive/delete this private repo, or
> 3. **Request GitHub Support GC** to purge unreachable server-side `refs/pull/*` and delete old Actions logs before flipping visibility.
>
> Do NOT flip visibility until the owner explicitly authorizes one of those options.

The procedure below is retained as the reproducible record of how initial commit `68b9329` was purged and how to re-verify before any visibility change.

## 1. Pre-Flight & Mirror Backup

- [ ] Confirm the repository is still private:
  ```bash
  gh repo view <OWNER>/job-radar-hitl --json nameWithOwner,isPrivate,defaultBranchRef
  ```
- [ ] Freeze concurrent pushes and close/merge any open PRs targeting `main`.
- [ ] Create an offline mirror backup **outside** the repository working directory (never commit the backup):
  ```bash
  git clone --mirror https://github.com/<OWNER>/job-radar-hitl.git ../job-radar-hitl-backup.git
  git -C ../job-radar-hitl-backup.git show-ref > ../job-radar-hitl-refs-backup.txt
  ```
- [ ] Record the current `main` SHA before any rewrite so you can verify tree parity afterward:
  ```bash
  git fetch origin main
  git rev-parse origin/main
  ```
- [ ] Ensure local private files (`profile.yaml`, `seed_companies.local.yaml`, `data/`, `*.jsonl`) are backed up separately outside git and remain ignored by `.gitignore`.

## 2. Choose One History Purge Strategy

Pick **Option B (Clean Orphan Snapshot)** if you want zero possibility of retaining legacy commit metadata or residual blobs from initial commit `68b9329`. Pick **Option A (`git-filter-repo`)** only if preserving post-initial PR commit lineage is required.

### Option A — Targeted Rewrite with `git-filter-repo`

1. Install `git-filter-repo` in an isolated environment and work on a **fresh clone** (never on your primary checkout with local private files):
   ```bash
   git clone https://github.com/<OWNER>/job-radar-hitl.git ../job-radar-hitl-rewrite
   cd ../job-radar-hitl-rewrite
   ```
2. Create a temporary replacement file **outside** the repository (e.g. `../replacements.txt`) containing exact literals to redact in `literal:OLD==>REDACTED` format, then delete it after verification. Do **not** commit `replacements.txt`.
3. Run `git-filter-repo` to rewrite all blobs and commit messages (and remove any unintended historical paths if discovered in Step 3):
   ```bash
   git filter-repo --replace-text ../replacements.txt --replace-message ../replacements.txt
   ```
4. Note: `git-filter-repo` rewrites every commit SHA and removes the `origin` remote as a safety guard.

### Option B — Clean Orphan Snapshot (Recommended)

1. Work in a fresh clone containing **only** the verified current `main` tree:
   ```bash
   git clone --depth 1 --branch main https://github.com/<OWNER>/job-radar-hitl.git ../job-radar-hitl-clean
   cd ../job-radar-hitl-clean
   ```
2. Confirm no ignored/local files are present (`git status --ignored`), and inspect the exact tracked file list:
   ```bash
   git ls-files
   ```
3. Create a brand-new orphan root commit with no parent linking back to `68b9329`:
   ```bash
   git checkout --orphan clean-main
   git add -A
   git commit -m "feat: initial public release of job-radar-hitl"
   git branch -M clean-main main
   ```
4. Verify tree equality against the original `origin/main` from the backup mirror (must return empty output):
   ```bash
   git diff --stat $(git -C ../job-radar-hitl-backup.git rev-parse main) HEAD
   ```
   *(If comparing across separate repos, compare sorted SHA-256 manifests of `git ls-files` rather than raw commit SHAs.)*

## 3. Exhaustive History & Blob Verification (Required)

- [ ] Confirm initial commit `68b9329` is no longer reachable or present in the rewritten repo:
  ```bash
  git cat-file -e 68b9329^{commit} 2>/dev/null && echo "FAIL: 68b9329 still exists" || echo "OK: 68b9329 absent"
  ```
- [ ] Confirm zero sensitive local paths ever existed in any commit in the new history:
  ```bash
  git log --all --stat -- '*.local.yaml' 'profile.yaml' 'master_profile.yaml' 'data/*' '.env' '.env.*'
  ```
- [ ] Run a full-blob PII digest scan across **every reachable git blob and commit message** (not just the working tree), reusing the same rules as `tests/test_pii_guard.py`:
  ```bash
  python - <<'PY'
  import subprocess, sys
  from pathlib import Path
  sys.path.insert(0, "tests")
  import test_pii_guard as guard

  objs = subprocess.check_output(["git", "rev-list", "--objects", "--all"], text=True).splitlines()
  hits = []
  for line in objs:
      sha = line.split()[0]
      kind = subprocess.check_output(["git", "cat-file", "-t", sha], text=True).strip()
      if kind not in {"blob", "commit", "tag"}:
          continue
      raw = subprocess.check_output(["git", "cat-file", "-p", sha]).decode("utf-8", errors="ignore")
      tokens = guard.TOKEN_RE.findall(guard._strip_accents(raw).lower())
      for tok in tokens:
          if guard._digest(tok) in guard.BLOCKED_SINGLE_HASHES:
              hits.append(f"{sha[:10]}: blocked token digest")
      for idx in range(len(tokens) - 1):
          if guard._digest(f"{tokens[idx]} {tokens[idx + 1]}") in guard.BLOCKED_BIGRAM_HASHES:
              hits.append(f"{sha[:10]}: blocked bigram digest")
      for m in guard.EMAIL_RE.finditer(raw):
          if m.group(1).lower() not in guard.ALLOWED_EMAIL_DOMAINS:
              hits.append(f"{sha[:10]}: non-example email domain '{m.group(1)}'")
      if guard.LOCAL_WORKSPACE_RE.search(raw):
          hits.append(f"{sha[:10]}: hardcoded local workspace path")
      if guard.TAX_ID_FORMAT_RE.search(raw):
          hits.append(f"{sha[:10]}: tax ID pattern")
  assert not hits, "History PII scan failed:\n" + "\n".join(sorted(set(hits))[:50])
  print("OK: zero PII/path/digest hits across all git objects")
  PY
  ```
- [ ] Check commit author/committer emails across all commits (`git log --all --format='%h %an <%ae> | %cn <%ce>'`) and decide whether to use GitHub noreply addresses before rewriting.
- [ ] Manually search all git blobs for any private company names or board tokens that are not covered by `BLOCKED_SINGLE_HASHES` (run the list from an external file outside the repo, then delete that temporary file).
- [ ] Note on GitHub server-side refs: old `refs/pull/*` commits, Actions logs, and cached views referencing `68b9329` may remain readable on GitHub even after a force-push. Consider either contacting GitHub Support for GC or creating a **brand-new public repository** from the clean orphan snapshot and archiving/deleting the private history repo.

## 4. Local & CI Quality Gates on Rewritten Repo

- [ ] Install and run every gate matching `.github/workflows/ci.yml`:
  ```bash
  python -m pip install -e ".[dev]"
  ruff check .
  ruff format --check .
  mypy src/job_radar
  pytest -v
  python evals/run_evals.py
  python evals/benchmark.py --iterations 5 --check
  python evals/mutate_grounding.py
  ```
- [ ] Confirm `tests/test_pii_guard.py`, `tests/test_ast_quality.py`, and `tests/test_cli_smoke.py` all pass.
- [ ] Verify GitHub Actions passes on **both** Python 3.11 and Python 3.12 after pushing the clean branch/repo.

## 5. GitHub Metadata, Docs & Visibility Flip

- [ ] Delete stale feature branches on GitHub that still point to pre-rewrite history (e.g. branches branched before the purge).
- [ ] Confirm GitHub Actions logs/artifacts do not expose private target lists, real emails, or tokens (delete old workflow runs if needed).
- [ ] Verify `README.md`, `SECURITY.md`, `LICENSE`, and `docs/ARCHITECTURE.md` accurately reflect code behavior (offline defaults vs. opt-in API adapters).
- [ ] Remove any temporary `../replacements.txt` file containing sensitive literals.
- [ ] Obtain **explicit human sign-off** from the repository owner, then flip visibility manually:
  ```bash
  # Manual final step ONLY after every box above is checked:
  gh repo edit <OWNER>/job-radar-hitl --visibility public --accept-visibility-change-consequences
  ```

## 6. Post-Publication Hardening & Rollback

- [ ] Enable **branch protection** on `main` (require PR + passing CI on Python 3.11 & 3.12).
- [ ] Enable **Private Vulnerability Reporting**, **Secret Scanning**, and **Push Protection** in GitHub Settings if available on the account tier.
- [ ] Keep `../job-radar-hitl-backup.git` offline only as long as needed for rollback verification, then securely remove it if no longer required.
- [ ] **Rollback:** If any check fails after flipping visibility, immediately run `gh repo edit <OWNER>/job-radar-hitl --visibility private` and restore from `../job-radar-hitl-backup.git`.

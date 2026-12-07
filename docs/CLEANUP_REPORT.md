# Repository cleanup report

The pre-cleanup snapshot is preserved by the local branch `backup-before-repository-audit-2026-12-07`, at `d10be09`. The private manifest under `archive/.audit/` records original paths, byte sizes and Git status of 41,098 working files. Archive moves have a separate checksum manifest. There is one Git worktree and there are no nested repositories or submodules.

## Project layout

| Before | After |
| --- | --- |
| Root application folders plus private manuscripts and generated bundles | Root README and setup files. Manuscripts and bundles preserved in the local archive. |
| `unwanted/` held an existing V1 and script archive | `archive/legacy/unwanted/` preserves its internal layout. |
| Entire `data/`, most `docs/`, `tests/`, and `scripts/` were ignored | Public documentation, test and pipeline code, and offline contract files are trackable. The workbook and compact runtime datasets remain local. |
| The Git index included a virtual environment, experimental checkpoints, and bulky generated exports | The index excludes these artifacts. Runtime dataset and application paths stay in place. |
| Farmer recommendation setup asked for additional information | The farmer flow uses state, district, budget and acres. Advanced evidence inputs remain available through the existing advanced API. |

## Moves and preservation

| Original group | New directory | Files |
| --- | --- | ---: |
| `unwanted/` | `archive/legacy/unwanted/` | 23 |
| Generated root file inventory | `archive/temporary/` | 1 |
| Review bundle and an earlier audit report | `archive/old_reports/` | 2 |
| Private Word drafts | `archive/review_required/` | 3 |

Each of the 29 moved files retained the same SHA-256 digest. The local move manifest lists original and new paths. Runtime and research source paths were preserved. The database setup instructions now use repository-relative commands and the backup helper supports its documented import. Raw data, processed data, weather caches, checkpoints and Python environments remain on disk. The Git-only removal uses `--cached`. Vite replaced its prior generated bundle during the build check. The previous build was reconstructed from the backup source, restoring the original hashed bundle and HTML. All six original build paths and sizes were checked.

## Git state and large artifacts

Local `main`, cached `origin/main`, and the live GitHub branch all pointed to `d10be09` at audit time. The range `origin/main..HEAD` had zero commits and zero blobs. No regular blob reachable from `main` exceeds 50 MiB. The older backup branch contains six blobs above 100 MiB, including a 484 MiB soil category export. Keep historical backups local and push only the intended branch.

The original working directory occupied about 4.36 GiB, excluding `.git`. Dataset files occupied about 3.18 GiB. Git reported 308.11 MiB of loose objects and 209.64 MiB of packed objects locally. Those figures include backups and older objects. The staged removal of 8,444 paths covers 8,430 virtual-environment files, eight checkpoints, two cached weather files, one generated soil aggregate and three archived drafts. Git history remains intact.

The three previously staged runtime datasets were unstaged because redistribution rights remain unverified. Their bytes, metadata and runtime paths remain intact. The proposed Git content includes source files, docs, test contracts, lockfiles, static assets and the existing published reference datasets. The archive, private review drafts, local runtime inputs, optional offline data, environments, generated builds and checkpoints remain local. [Dataset registry](DATASET_REGISTRY.md) · [File inventory](FILE_INVENTORY.md)

## Review and validation

The full-data suite exercises local recommendations, the four-field request contract, acres-to-hectares conversion, and season selection. A code-only checkout exercises startup, the API’s missing-data error, and fixture-driven tests. Tests that need authorized real inputs skip in that checkout. ML training and the bulk raw-data pipelines are outside this validation.

The already-published legacy crop table, both soil masters and district crosswalk remain unchanged. Open provenance and redistribution questions for those references are documented in the dataset registry. No Git LFS configuration, history rewrite, commit, or push has been performed.

## Commit and push after approval

```powershell
git status --short --branch
git diff --cached --check
git diff --cached --stat --stat-count=20
git commit -m "Organize AgroNexus repository and preserve runtime setup"
git push --no-follow-tags origin refs/heads/main:refs/heads/main
```

## Reversal before committing

Run `git restore --staged -- .` to restore the previous index without modifying the working directory. For archive moves, read the private manifest, verify the archive checksums, and move each entry from `Target` back to `Source` only when that source path is vacant. The backup branch provides original tracked file content. After preserving any subsequent edits, restore selected edited tracked paths with `git restore --source=backup-before-repository-audit-2026-12-07 --worktree -- <paths>`. The new documentation can remain untracked or be moved into the local archive. This procedure keeps the original working files and does not require rewriting any history.

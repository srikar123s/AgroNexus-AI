# Git tracking policy

## Track in Git

Commit code, manifests, lockfiles, tests, schemas, migrations, selected documentation and small benchmark summaries. The previously published reference tables and crosswalk remain unchanged. Their provenance and rights review is documented in the dataset registry.

## Keep locally

The root ignore file controls credentials, SQLite files, virtual environments, dependencies, logs, local archives, checkpoints and bulk data. The `data/` rules keep the crop workbook, two runtime Parquets, raw sources and generated exports local. Set up authorized copies according to the [dataset registry](DATASET_REGISTRY.md). The frontend ignore file owns Vite outputs and frontend-specific editor or review overrides. Pytest creates its own ignored cache policy.

Private reviews, archived documents and detailed inventories remain in local storage. The offline reference Python and profile JSON are individually allowed because the third-pass contract tests depend on them. Preserve templates such as `.env.example` and set credential values through the process environment.

## External data and model artifacts

Share large inputs or experimental checkpoints only after verifying their provenance and rights. The three restricted runtime datasets stay local. Git LFS and external services also require redistribution clearance. The standard GitHub per-file limit is 100 MiB, and the per-push limit is 2 GiB. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) · [GitHub push limit](https://docs.github.com/en/get-started/using-git/troubleshooting-the-2-gb-push-limit)

Before staging new files, use `git status --short` and `git check-ignore -v -- path`. Stage by path and inspect `git diff --cached`. Verify dataset rights and sensitive configuration before publishing. Use `git rm --cached` to remove an existing tracked file from future snapshots while retaining the working copy. Previously published commits retain their original files.

The old backup branches contain oversized historical blobs. For a normal push specify only `main`. Keep those backup branches local.

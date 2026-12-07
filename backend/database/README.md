# AgroNexus database

`schema.sql` defines the persistence layer for the adaptive decision loop. It uses SQLite and only Python's standard library, so it can be initialized before the API framework is selected.

Run from the project root:

```powershell
python -m backend.database.database
```

The command initializes the ignored SQLite database at `backend/database/agronexus.db` by default. It applies the base schema and the cultivation migration. The schema also stores crop recommendation audits. `DATABASE_URL` accepts a SQLite path. A PostgreSQL deployment requires a repository adapter and a compatible migration process.

For a point-in-time SQLite backup and restore use `backend.database.maintenance.backup` and
`backend.database.maintenance.restore`. Keep the backup files locally.

## Core flow

```text
farm and field
  -> decision and evidence items
  -> ERP sufficiency result and deficits
  -> candidate actions and recommendation
  -> outcome feedback
  -> ACER record and context features
  -> CNDA attributions
  -> action-context relationship and ERP update logs
```

Every recommendation retains its ERP version, evidence values, candidate scores, decision trace, and context snapshot. Every adaptive update retains its source ACER and the before/after values. This makes experimental results reproducible and recommendations auditable.

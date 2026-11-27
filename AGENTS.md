# Start Deep Learning

## Git Rules

### Basic Rules

- Format: Conventional Commits (Angular): `feat(scope): desc`, `fix(scope): desc`, `refactor(scope): desc`, `test: desc`, `docs: desc`
- Summary: one line — headline of ALL changes since last commit (not just current session)
- Body: blank line + bullet list; anything the summary cannot carry goes into body bullets, never into a longer summary
- Language: English
- Trigger: NEVER commit unless user explicitly asks

### Amending Existing Commits

- **Always branch for amends**: When modifying or merging changes into an existing commit on a source branch (usually `master`), first create a new branch to bookmark the pre-amend state — this is the safety backup. Then amend directly on the source branch. The new branch holds the old commits; the source branch gets the new ones. Never force-overwrite or delete the source branch.
- **Report commit/branch mapping after amend**: After the amend, show a summary table: old commit hash + message, old branch (backup); new commit hash + message, new branch (source). After the table, print the exact `git branch -D <old-branch>` command for the user to run.
- **User handles branch cleanup**: The user decides when to delete the backup branch. Never delete branches automatically. Remind the user which branch is now stale.

# Publishing this local code release

The target repository is:

```text
https://github.com/infusion-zero-edit/CAPR
```

The owner requested a local code release for a later manual push. Authenticate
with an account that has write permission to that repository:

```bash
gh auth login --hostname github.com --web
```

From this release directory, inspect the files and commit if no initial commit
has been made:

```bash
git status
git add .
git commit -m "Release CAPR research code and documentation" \
  -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

For the empty target repository, publish the local main branch:

```bash
git push -u origin main
```

Do not force-push over new remote work. If the remote has changed since this
release was prepared, fetch and inspect its history before publishing.
Model weights belong on Hugging Face, not in this Git repository.

Never put access tokens in source files, command examples, or remote URLs.

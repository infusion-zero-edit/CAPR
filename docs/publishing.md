# Publishing code updates

The target repository is:

```text
https://github.com/infusion-zero-edit/CAPR
```

Authenticate with an account that has write permission to that repository:

```bash
gh auth login --hostname github.com --web
```

From the repository directory, fetch and inspect the remote before committing
and publishing changes:

```bash
git status
git fetch origin
git log --oneline --left-right main...origin/main
git add .
git commit -m "Update CAPR research code and documentation" \
  -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

After integrating any new remote commits, publish the local main branch:

```bash
git push -u origin main
```

Do not force-push over new remote work. If the remote has changed since this
release was prepared, fetch and inspect its history before publishing.
Model weights belong on Hugging Face, not in this Git repository.

Never put access tokens in source files, command examples, or remote URLs.

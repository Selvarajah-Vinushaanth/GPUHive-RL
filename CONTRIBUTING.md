# Contributing to GPUHive

Welcome to GPUHive! This guide outlines our team development workflow, commit conventions, and pull request guidelines to keep our collaboration fast, organized, and conflict-free.

---

## 1. Commit Message Conventions

We enforce the **Conventional Commits** specification. Commit messages must have a clear type, an optional scope, and a concise imperative description.

### Format
```text
<type>(<optional scope>): <subject>
```

### Allowed Types
| Type | Description | Example |
| :--- | :--- | :--- |
| `feat` | A new feature or capability | `feat: add user authentication` |
| `fix` | A bug fix | `fix: handle expired token` |
| `test` | Adding or updating unit/integration tests | `test: add login tests` |
| `docs` | Documentation and comments only | `docs: update API documentation` |
| `refactor` | Code restructuring without fixing a bug or adding a feature | `refactor: simplify database service` |
| `perf` | A code change that improves execution or network speed | `perf: optimize CUDA memory transfers` |
| `ci` | Changes to CI workflows, build scripts, GitHub Actions | `ci: update GitHub Actions` |
| `chore` | Dependency updates, tooling, config tweaks | `chore: update dependencies` |

### Disallowed Commit Messages
Vague commits make Git history difficult to audit and bisect. Do **not** use messages such as:
* ❌ `asdf`
* ❌ `update`
* ❌ `final` / `final2`
* ❌ `new code`
* ❌ `changes`
* ❌ `WIP`

---

## 2. Setting Up the Local Commit Hook

To automatically check your commit messages on your machine *before* pushing to GitHub:

```bash
# Point git to use the repository hooks
git config core.hooksPath .githooks
```

Once configured, any invalid commit message will immediately be intercepted with an informative error message:
```text
[ERROR] Invalid commit message: 'update'
Commit messages must follow Conventional Commits: <type>(<optional scope>): <subject>
```

---

## 3. Pull Request Guidelines

1. **Branch Naming**:
   * Features: `feat/<feature-name>`
   * Fixes: `fix/<bug-description>`
   * Docs/Tests: `docs/<topic>` or `test/<test-name>`
2. **Fill in the PR Template**:
   * When opening a PR on GitHub, the PR template (`.github/pull_request_template.md`) will automatically load.
   * Provide a short summary of **What changed**, **Why**, and check off the **Subsystems Affected** and **Checklist**.
3. **Verify Locally First**:
   ```bash
   # Run all unit tests across both planes
   PYTHONPATH="gpuhive-rl/src:gpuhive-runtime/src" pytest gpuhive-rl/tests/ gpuhive-runtime/tests/
   ```
4. **CI Checks**:
   * Every PR will automatically run the CI test suite and verify that the PR title and commits comply with Conventional Commits.

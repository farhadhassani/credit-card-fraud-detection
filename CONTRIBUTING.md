## Contributing Guidelines

Thank you for your interest in improving the credit-card-fraud-detection project! Contributions are welcome and appreciated. Please follow the steps below to help us review changes efficiently.

### 1. Set up your environment

```bash
git clone https://github.com/<your-username>/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python -m ipykernel install --user --name credit-card-fraud --display-name "credit-card-fraud"
```

### 2. Create a feature branch

```bash
git checkout -b feature/<short-description>
```

Keep branches focused: one feature or fix per pull request.

### 3. Run the pipeline locally

Before opening a PR, make sure the core scripts and notebook execute end-to-end:

```bash
make train
make evaluate
make visualize
make notebook
```

Inspect the regenerated artifacts in `results/` and confirm the notebook renders without errors.

### 4. Follow coding standards

- Keep Python code formatted with Black (line length 120) and linted with flake8/pylint if available.
- Prefer descriptive variable names and docstrings for public functions.
- Update or add tests/notebooks/documentation when behaviour changes.

### 5. Commit cleanly

```bash
git add <files>
git commit -m "feat: concise summary of change"
```

Write meaningful commit messages (`type: summary`). Squash trivial fixup commits before opening a PR.

### 6. Open a pull request

Include in your PR description:

- What the change does and why.
- Screenshots or tables for any new metrics/visualisations.
- Checklist showing that `make train`, `make evaluate`, and `make notebook` have been executed.

Tag @FarhadHassani for review (or the appropriate code owner). We aim to review within 2 business days.

### 7. Code review & merge

Address feedback promptly. Once approved, squash-merge the PR and ensure the main branch stays deployable.

---

Thank you for contributing! Together we can make this project a reference-quality fraud analytics toolkit.


## Updating the Library

After modifying `src/cfd_grid/grid.py`, commit and push your changes to GitHub:

```bash
cd ~/Documents/Carlos/PhD/Software/myclasses/cfd-grid

git status
git add .
git commit -m "Improve grid reading"
git push
```

`git status` is useful for checking which files have been modified.

### Local development

If you installed the package with:

```bash
pip install -e .
```

you **do not need to reinstall the package** after modifying the source code.

The editable installation points directly to your local source:

```text
cfd-grid/
└── src/
    └── cfd_grid/
        ├── __init__.py
        └── grid.py
```

Therefore, after modifying `grid.py`, the updated class is immediately available:

```python
from cfd_grid import CFDGrid
```

### Releasing a new version

When you want to mark a specific version of the library, create a Git tag:

```bash
git tag v0.2.0
git push origin v0.2.0
```

For example:

```text
v0.1.0  → initial release
v0.2.0  → new features / improvements
v1.0.0  → first stable release
```

For normal development, the workflow is simply:

```bash
git add .
git commit -m "Describe your changes"
git push
```

## Updating the Library

After modifying `src/msh_grid/*_class.py`, commit and push your changes to GitHub:

```bash
cd ~/Documents/Carlos/PhD/Software/myclasses/msh-grid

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
msh-grid/
└── src/
    └── msh_grid/
        ├── __init__.py
        └── msh_class.py
        └── cfd_class.py
        └── fem_class.py
```

Therefore, after modifying `*_class.py`, the updated class is immediately available:

```python
from msh_grid import Mesh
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
                    SimModel
                       │
             ┌─────────┴─────────┐
             │                   │
           FEMMesh             CFDMesh
             │                   │
       ┌─────┴─────┐       ┌─────┴─────┐
       │           │       │           │
    reader     operations reader    operations
       │           │       │           │
       │           │       │           │
    FEM data   algorithms CFD data  algorithms
                       │
                       │
                  coupling/
                       │
              ┌────────┴────────┐
              │                 │
          alignment          mapping

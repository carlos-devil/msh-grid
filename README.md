# msh_grid

**msh_grid** is a Python toolkit for coupling CFD and FEM meshes in turbine blade aeromechanics workflows. It reads native CalculiX (FEM) and in-house Fortran CFD grid/solution files into structured Python objects, extracts the relevant blade skin surfaces from each side, and provides the scaffolding to align and map data between the two domains (e.g. for one-way or two-way fluid–structure interaction).

> **Status:** early-stage / work in progress. APIs, file formats, and directory layout are still evolving.

## Why

Coupling a CFD flow solver to a FEM structural solver requires reconciling two very different mesh representations — an unstructured FEM mesh described in Abaqus/CalculiX `.inp` syntax, and a structured multi-block CFD grid stored as raw Fortran binary. `msh_grid` centralizes the parsing, surface extraction, and mesh-handling logic needed before any pressure mapping or displacement transfer can happen, so that downstream mapping/coupling code can work with clean, consistent PyVista meshes instead of raw solver output.

## Architecture

```
msh_grid/
├── __init__.py          # exposes SimModel
├── main.py               # example driver script
├── msh/
│   └── msh_class.py       # SimModel — top-level orchestrator (load, align)
├── fem/
│   ├── fem_class.py        # FEMMesh dataclass + CalculiX .inp/.dat parsing
│   ├── fem_definitions.py  # CalculiX <-> VTK element/face-topology maps
│   └── fem_operations.py   # skin/surface extraction (via cgx)
└── cfd/
    └── cfd_class.py         # CFDMesh dataclass + Fortran binary grid/solution parsing
```

### `SimModel` (`msh/msh_class.py`)

The top-level entry point. It owns a solid-mesh path (`spath`) and a fluid-mesh path (`fpath`), and exposes:

- `load_fem(filename)` — builds a `FEMMesh` from CalculiX output rooted at `spath`.
- `load_cfd()` — builds a `CFDMesh` from the Fortran binary grid rooted at `fpath`.
- `align()` — extracts the skin of each mesh (`get_skin()`) and computes/applies a transformation to bring the FEM and CFD surfaces into a common frame. (Alignment algorithm itself is still a stub.)

### `FEMMesh` (`fem/fem_class.py`)

A `dataclass` representing a CalculiX FEM model. `build()` runs the full parsing pipeline:

1. Reads the `.inp`/`.ccx`/`.dat` files (resolving `*INCLUDE` for the mesh input file).
2. Parses nodes (`Nall`), elements (`Eall`), named node sets, element sets, and surface sets directly from CalculiX keyword syntax (`*NODE`, `*ELEMENT`, `*NSET`, `*ELSET`, `*SURFACE`).
3. Parses the `.dat` results file for nodal displacements and matches the displacement node set back to an element/surface set (`_retrieve_set`).
4. `extract_skin()` (delegated to `fem_operations.py`) extracts the blade's outer skin as a `PyVista UnstructuredGrid`, in both the mesh's native element order and a reduced first-order representation, and validates mesh integrity.

Supporting dataclasses: `Node`, `NodeSet`, `Element`, `ElementSet` (with `+` merging by element ID), `Face`, `SurfaceSet`.

The class also includes PyVista-based interactive visualization helpers (element/surface/node set pickers, order toggling, multi-viewport comparisons) for inspecting the parsed mesh.

### `fem_definitions.py`

Static lookup tables mapping between CalculiX element types (`B31`, `S4R`, `C3D4` … `C3D20`) and:

- VTK cell types (`vtk_cell_map`)
- nodes-per-element (`elType_nconn`)
- local face connectivity per CalculiX's S1–SN face numbering (`elType_faces`)
- 2‑D "skin" cell type/node count exposed by each 3‑D element (`elType_2D`)
- linear ↔ quadratic element pairing (`eltype_2to1`) and 3‑D → 2‑D element mapping (`eltype_3to2d`)
- element dimensionality (`elType_dim`, 1 = beam, 2 = shell/plane, 3 = solid)

### `fem_operations.py`

Standalone functions bound onto `FEMMesh`:

- `exSurface` — either interactively (via a PyVista checkbox-driven block picker) or from a pre-selected element set, drives **CalculiX GraphiX (`cgx`)** in batch mode to extract the external surface of the blade and writes a `*SURFACE` definition (`blade_skin.sur`), which is then parsed back into a `SurfaceSet`.
- `extract_skin` — turns the extracted `SurfaceSet` into `PyVista UnstructuredGrid`s (both native-order and first-order), validates mesh integrity, and exports the deformed blade skin coordinates to `FEM_blade_skin.csv`.

> **External dependency:** surface extraction shells out to the `cgx` executable (part of CalculiX). It must be available and referenced by `self.cgx` on the `FEMMesh` instance.

### `CFDMesh` (`cfd/cfd_class.py`)

A `dataclass` representing a structured multi-block turbomachinery CFD case. `build()` runs:

1. `readBatchms()` — parses solver run-control parameters (`batchms`) for row/blade counts, turbulence model, grid indexing, hub/tip trim indices, etc.
2. `rmesh()` — reads the structured grid coordinates from a Plot3D-style Fortran unformatted binary file (`m3d.01`).
3. `cfd_skin()` / `cfd_skin_edges()` — extracts the structured blade-surface coordinate slice (trimmed by hub/tip indices) and its perimeter curves (root, tip, pressure/suction sides) as a PyVista point cloud.
4. `readu()` — reads the steady-state solution (`u.dat`), a packed Fortran binary record containing flow variables including surface pressure.

Additional methods support writing restart/parallel-run control files (`writBatchms_restart`, `write_par`), exporting rotated grid slices (`wmeshxyz`), averaging cell-interface pressure onto the blade surface (`extract_cfd_blpre`), and PyVista visualization of the full 3‑D grid or the extracted skin across multiple blade passages (`show_m3d`, `show_skin`).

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
          
## Typical workflow

```python
from msh.msh_class import SimModel

model = SimModel()
model.spath = "/path/to/solid/run"   # CalculiX case directory
model.fpath = "/path/to/fluid/run"   # CFD case directory

model.load_fem("case_name")   # parses case_name.inp / .dat via CalculiX
model.load_cfd()              # parses batchms / m3d.01 / u.dat

model.fem.extract_skin()
print(model.fem.report)       # PyVista mesh-validity report
```

See `main.py` for a runnable example.

## Requirements

- Python 3.11
- [PyVista](https://pyvista.org/) (mesh handling and visualization, VTK-backed)
- NumPy
- SciPy (`scipy.io.FortranFile` for binary CFD I/O)
- [CalculiX GraphiX (`cgx`)](http://www.dhondt.de/) on `PATH` (or referenced explicitly) for FEM surface extraction

## Roadmap / known gaps

- `SimModel.align()` — the FEM/CFD skin alignment/transformation step is a stub (`calculate_alignment` / `apply_transformation` not yet implemented).
- `CFDMesh.get_skin()` used by `align()` is not yet implemented as a public method.
- No automated test suite yet.
- File-format assumptions (CalculiX keyword casing, fixed-column `batchms` line offsets) are tailored to the author's current solver setup and not yet generalized.

## License

_Add a license before making the repository public, if you haven't already._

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

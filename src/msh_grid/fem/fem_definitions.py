from pyvista import  CellType

# ─── VTK cell-type map ────────────────────────────────────────────────────────
vtk_cell_map = {
    # --- beams ---
    "B31"  : CellType.LINE,
    "B32"  : CellType.QUADRATIC_EDGE,
    # --- shells / membranes (2-D) ---
    "S3"   : CellType.TRIANGLE,
    "S3R"  : CellType.TRIANGLE,
    "S4"   : CellType.QUAD,
    "S4R"  : CellType.QUAD,
    "S6"   : CellType.QUADRATIC_TRIANGLE,
    "S8"   : CellType.QUADRATIC_QUAD,
    "S8R"  : CellType.QUADRATIC_QUAD,
    "CPS3" : CellType.TRIANGLE,        # plane-stress tri
    "CPS4" : CellType.QUAD,            # plane-stress quad
    "CPS4R": CellType.QUAD,
    "CPS6" : CellType.QUADRATIC_TRIANGLE,
    "CPS8" : CellType.QUADRATIC_QUAD,
    "CPS8R": CellType.QUADRATIC_QUAD,
    "CPE3" : CellType.TRIANGLE,        # plane-strain tri
    "CPE4" : CellType.QUAD,
    "CPE4R": CellType.QUAD,
    "CPE6" : CellType.QUADRATIC_TRIANGLE,
    "CPE8" : CellType.QUADRATIC_QUAD,
    "CPE8R": CellType.QUADRATIC_QUAD,
    "TRI3" : CellType.TRIANGLE,        # generic alias
    "TRI6" : CellType.QUADRATIC_TRIANGLE,
    # --- continuum (3-D) ---
    "C3D4" : CellType.TETRA,
    "C3D6" : CellType.WEDGE,
    "C3D8" : CellType.HEXAHEDRON,
    "C3D10": CellType.QUADRATIC_TETRA,
    "C3D15": CellType.QUADRATIC_WEDGE,
    "C3D20": CellType.QUADRATIC_HEXAHEDRON,
}

# ─── nodes per element ────────────────────────────────────────────────────────
elType_nconn = {
    # beams
    "B31"  : 2,
    "B32"  : 3,
    # shells / membranes
    "S3"   : 3,
    "S3R"  : 3,
    "S4"   : 4,
    "S4R"  : 4,
    "S6"   : 6,
    "S8"   : 8,
    "S8R"  : 8,
    "CPS3" : 3,
    "CPS4" : 4,
    "CPS4R": 4,
    "CPS6" : 6,
    "CPS8" : 8,
    "CPS8R": 8,
    "CPE3" : 3,
    "CPE4" : 4,
    "CPE4R": 4,
    "CPE6" : 6,
    "CPE8" : 8,
    "CPE8R": 8,
    "TRI3" : 3,
    "TRI6" : 6,
    # continuum
    "C3D4" : 4,
    "C3D6" : 6,
    "C3D8" : 8,
    "C3D10": 10,
    "C3D15": 15,
    "C3D20": 20,
}

# ─── face connectivity ────────────────────────────────────────────────────────
# Beams have no faces (line elements).
# Shells/2-D elements ARE their own face — the face is the element itself.
# Continuum faces follow CalculiX S1-SN face numbering.
elType_faces = {
    # beams — no faces
    "B31"  : [],
    "B32"  : [],

    # shells: single face = element itself (linear)
    "S3"   : [[0, 1, 2]],
    "S3R"  : [[0, 1, 2]],
    "S4"   : [[0, 1, 2, 3]],
    "S4R"  : [[0, 1, 2, 3]],
    "TRI3" : [[0, 1, 2]],
    "CPS3" : [[0, 1, 2]],
    "CPE3" : [[0, 1, 2]],
    "CPS4" : [[0, 1, 2, 3]],
    "CPS4R": [[0, 1, 2, 3]],
    "CPE4" : [[0, 1, 2, 3]],
    "CPE4R": [[0, 1, 2, 3]],

    # shells: single face = element itself (quadratic)
    # node order: corners first, then mid-edge nodes
    "S6"   : [[0, 1, 2, 3, 4, 5]],
    "S8"   : [[0, 1, 2, 3, 4, 5, 6, 7]],
    "S8R"  : [[0, 1, 2, 3, 4, 5, 6, 7]],
    "TRI6" : [[0, 1, 2, 3, 4, 5]],
    "CPS6" : [[0, 1, 2, 3, 4, 5]],
    "CPS8" : [[0, 1, 2, 3, 4, 5, 6, 7]],
    "CPS8R": [[0, 1, 2, 3, 4, 5, 6, 7]],
    "CPE6" : [[0, 1, 2, 3, 4, 5]],
    "CPE8" : [[0, 1, 2, 3, 4, 5, 6, 7]],
    "CPE8R": [[0, 1, 2, 3, 4, 5, 6, 7]],

    # continuum — CalculiX S1-SN face numbering
    "C3D4" : [
        [0, 1, 2],              # S1
        [0, 1, 3],              # S2
        [1, 2, 3],              # S3
        [0, 2, 3],              # S4
    ],

    "C3D6" : [
        [0, 1, 2],              # S1 - bottom tri
        [3, 5, 4],              # S2 - top tri  (reversed for outward normal)
        [0, 3, 4, 1],           # S3 - quad
        [1, 4, 5, 2],           # S4 - quad
        [2, 5, 3, 0],           # S5 - quad
    ],
    "C3D8" : [
        [0, 1, 2, 3],           # S1 - bottom
        [4, 7, 6, 5],           # S2 - top
        [0, 4, 5, 1],           # S3
        [1, 5, 6, 2],           # S4
        [2, 6, 7, 3],           # S5
        [3, 7, 4, 0],           # S6
    ],
    "C3D10": [
        [0, 1, 2, 4, 5, 6],    # S1
        [0, 1, 3, 4, 8, 7],    # S2
        [1, 2, 3, 5, 9, 8],    # S3
        [0, 2, 3, 6, 9, 7],    # S4
    ],
    "C3D15": [
        [0, 1, 2,  6, 7, 8],              # S1 - bottom tri
        [3, 5, 4,  11, 10, 9],            # S2 - top tri (reversed)
        [0, 3, 4, 1,  12,  9, 13,  6],   # S3 - quad
        [1, 4, 5, 2,  13, 10, 14,  7],   # S4 - quad
        [2, 5, 3, 0,  14, 11, 12,  8],   # S5 - quad
    ],
    "C3D20": [
        [0, 1, 2, 3,   8,  9, 10, 11],   # S1 - bottom
        [4, 7, 6, 5,  15, 14, 13, 12],   # S2 - top
        [0, 4, 5, 1,  16, 12, 17,  8],   # S3
        [1, 5, 6, 2,  17, 13, 18,  9],   # S4
        [2, 6, 7, 3,  18, 14, 19, 10],   # S5
        [3, 7, 4, 0,  19, 15, 16, 11],   # S6
    ],
}

# ─── surface (2-D) cell type and node count exposed by each 3-D element ───────
# These used to be merged into a single dict keyed by both str and int
# (elType_2D), relying on VTK CellType ints never colliding with the string
# keys. Split into two explicit, unambiguous mappings instead.

# element type string → VTK CellType of its 2-D face/skin representation
elType_facetype = {
    "S8R"  : CellType.QUADRATIC_QUAD,
    "S4R"  : CellType.QUAD,
    "S4"   : CellType.QUAD,
    # linear tets → triangular faces
    "C3D4" : CellType.TRIANGLE,
    # quadratic tets → quadratic-tri faces
    "C3D10": CellType.QUADRATIC_TRIANGLE,
    # linear wedges → quad faces (dominant face type)
    "C3D6" : CellType.QUAD,
    # linear hexes → quad faces
    "C3D8" : CellType.QUAD,
    # quadratic wedges → quadratic-quad faces
    "C3D15": CellType.QUADRATIC_QUAD,
    # quadratic hexes → quadratic-quad faces
    "C3D20": CellType.QUADRATIC_QUAD,
    "TRI3" : CellType.TRIANGLE,
    "TRI6" : CellType.QUADRATIC_TRIANGLE,
}

# VTK CellType → number of nodes on that face type
facetype_nconn = {
    CellType.TRIANGLE          : 3,
    CellType.QUAD               : 4,
    CellType.QUADRATIC_TRIANGLE: 6,
    CellType.QUADRATIC_QUAD     : 8,
}

# ─── linear ↔ quadratic element pairing ──────────────────────────────────────
eltype_2to1 = {
    "C3D10": "C3D4",
    "C3D20": "C3D8",
    "C3D15": "C3D6",
    "B32"  : "B31",
    "S6"   : "S3",
    "S8"   : "S4",
    "S8R"  : "S4R",
    "TRI6" : "TRI3",
    "CPS6" : "CPS3",
    "CPS8" : "CPS4",
    "CPS8R": "CPS4R",
    "CPE6" : "CPE3",
    "CPE8" : "CPE4",
    "CPE8R": "CPE4R",
}

# ─── from 3d to 2d elem ──────────────────────────────────────
eltype_3to2d = {
    "C3D4" : "TRI3",
    "C3D10": "TRI6",
    "C3D20": "C3D8",
    "C3D15": "C3D6",
    "B32"  : "B31",
    "S4"   : "S4",
    "S4R"  : "S4R",
    "S6"   : "S6",
    "S6R"  : "S6R",
    "S8"   : "S8",
    "S8R"  : "S4R",
    "TRI3" : "TRI3",
    "TRI6" : "TRI6",
    "CPS6" : "CPS3",
    "CPS8" : "CPS4",
    "CPS8R": "CPS4R",
    "CPE6" : "CPE3",
    "CPE8" : "CPE4",
    "CPE8R": "CPE4R",
}

# ─── element dimensionality ───────────────────────────────────────────────────
# Useful for filtering/routing logic: 1 = beam, 2 = shell/plane, 3 = solid
elType_dim = {
    "B31"  : 1,  "B32"  : 1,
    "S3"   : 2,  "S3R"  : 2,
    "S4"   : 2,  "S4R"  : 2,
    "S6"   : 2,  "S8"   : 2,  "S8R"  : 2,
    "TRI3" : 2,  "TRI6" : 2,
    "CPS3" : 2,  "CPS4" : 2,  "CPS4R": 2,
    "CPS6" : 2,  "CPS8" : 2,  "CPS8R": 2,
    "CPE3" : 2,  "CPE4" : 2,  "CPE4R": 2,
    "CPE6" : 2,  "CPE8" : 2,  "CPE8R": 2,
    "C3D4" : 3,  "C3D6" : 3,  "C3D8" : 3,
    "C3D10": 3,  "C3D15": 3,  "C3D20": 3,
}


import os
import numpy as np
import pyvista as pv

from pyvista import  CellType
from pathlib import Path

from dataclasses import dataclass, field
from typing import List, Dict, Tuple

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
# Maps element type string → VTK CellType of its faces,
# and VTK CellType int → number of nodes on that face type.
elType_2D = {
    "S8R" : CellType.QUADRATIC_QUAD,
    23      : 8,             
    "S4R" : CellType.QUAD,
    9      : 4,           
    "S4" : CellType.QUAD,
    9      : 4,               
    # linear tets → triangular faces
    "C3D4"  : CellType.TRIANGLE,
    5       : 3,                   # CellType.TRIANGLE  → 3 nodes
    # quadratic tets → quadratic-tri faces
    "C3D10" : CellType.QUADRATIC_TRIANGLE,
    22      : 6,                   # CellType.QUADRATIC_TRIANGLE → 6 nodes
    # linear wedges → quad faces (dominant face type)
    "C3D6"  : CellType.QUAD,
    9       : 4,                   # CellType.QUAD → 4 nodes
    # linear hexes → quad faces
    "C3D8"  : CellType.QUAD,
    # 9 : 4 already above
    # quadratic wedges → quadratic-quad faces
    "C3D15" : CellType.QUADRATIC_QUAD,
    23      : 8,                   # CellType.QUADRATIC_QUAD → 8 nodes
    # quadratic hexes → quadratic-quad faces
    "C3D20" : CellType.QUADRATIC_QUAD,
    # 23 : 8 already above
    "TRI3"  : CellType.TRIANGLE,
    5       : 3,                   # CellType.TRIANGLE  → 3 nodes
    # quadratic tets → quadratic-tri faces
    "TRI6" : CellType.QUADRATIC_TRIANGLE,
    22      : 6,                   # CellType.QUADRATIC_TRIANGLE → 6 nodes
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

# setup checkbox function & properties
# ------------------------------------
class SetVisibilityCallback:
    """Helper callback to keep a reference to the actor being modified."""

    def __init__(self, actor):
        self.actor = actor

    def __call__(self, state):
        # self.actor.GetProperty().SetOpacity(1 if state else 0)
        self.actor.SetVisibility(state)

@dataclass
class Node:

    nID: int = 0
    x: float = 0 
    y: float = 0
    z: float = 0
    dexx: float = 0
    deyy: float = 0
    dezz: float = 0

@dataclass
class NodeSet:
    name: str = ""
    nodes: List[Node] = field(default_factory=list)
    dnall: Dict = field(default_factory=dict)

    def add_node(self, node: Node):
        self.nodes.append(node)
        self.dnall[node.nID] = node  
    
    def get_node(self, nid: int) -> Node:
        """Cerca e restituisce un nodo in base al suo nID."""
        if nid in self.dnall:
            return self.dnall[nid]
        raise ValueError(f"Nodo {nid} non trovato.")

    @property
    def numNd(self) -> int:
        """Restituisce dinamicamente il numero di nodi correnti."""
        return len(self.nodes)
    
    @property
    def nodes_id(self) -> List[int]:
        """Lista degli ID dei nodi appartenenti al NodeSet"""
        return [node.nID for node in self.nodes]

# --- MAGIC METHODS ---
    
    # to be implemented
    # -----------------
    # Converting an object into an iterator
    # def __iter__(self):
    #     return iter(self.nodes)

    # def __getitem__(self, index):
    #     """Permette l'indicizzazione e lo slicing (es. nodeset[0] o nodeset[1:3])."""
    #     return self.nodes[index]

    # def __len__(self) -> int:
    #     """Permette di usare len(nodeset) standard di Python."""
    #     return len(self.nodes)

@dataclass
class Element:

    eID: int = 0
    econn : List[int] = field(default_factory=list)

    def get_node_coords_byID(self, nid: int, node_set: NodeSet) -> Tuple[float, float, float]:
        """
        Return node coords from passed nodeID
        """
        if nid not in self.econn:
            raise ValueError(f"Errore: Il nodo {nid} non appartiene a questo elemento (eID: {self.eID}).")
        
        # 2. Se passa il controllo, andiamo a prendere i dati dal NodeSet
        node = node_set.get_node(nid)
        return (node.x, node.y, node.z)
        

    def calcola_centroide(self, node_set: NodeSet) -> Tuple[float, float, float]:
        """
        Calcola il centroide dell'elemento recuperando le coordinate 
        dei nodi dal NodeSet fornito.
        """
        if not self.econn:
            return (0.0, 0.0, 0.0)
            
        sum_x = sum_y = sum_z = 0.0
        num_nodi = len(self.econn)
        
        for nid in self.econn:
            nodo = node_set.get_node(nid)  # Qui avviene la "magia" della composizione
            sum_x += nodo.x
            sum_y += nodo.y
            sum_z += nodo.z
            
        return (sum_x / num_nodi, sum_y / num_nodi, sum_z / num_nodi)

@dataclass
class ElementSet:
    name:  str = ""
    etype: str = ""
    nconn: int = 0
    elements: List[Element] = field(default_factory=list)
    deall: Dict = field(default_factory=dict)

    def add_element(self, element: Element):
        self.elements.append(element)
        self.deall[element.eID] = element  

    def __add__(self, other: "ElementSet") -> "ElementSet":
        """
        Overload del '+' per unire due ElementSet (es. set3 = set1 + set2).
        Rimuove automaticamente gli elementi duplicati basandosi sull'eID.
        """
        # 1. Crea il nome combinato
        # new_name = f"{self.name}_{other.name}"
        
        # 2. Gestisci il tipo di elemento nel caso in cui i set siano diversi
        # Se unisci Hex8 e Tet4, il nuovo set sarà di tipo "Mixed"
        new_etype = self.etype if self.etype == other.etype else "Mixed"
        new_nconn = self.nconn if self.nconn == other.nconn else 0
        
        # 3. Usa un dizionario per filtrare i duplicati. 
        # Le chiavi sono gli eID, i valori sono gli oggetti Element.
        merged_dict = {el.eID: el for el in self.elements}
        
        for el in other.elements:
            if el.eID not in merged_dict:
                merged_dict[el.eID] = el
                
        # 4. Restituisci un nuovo ElementSet con la lista dei valori del dizionario
        return ElementSet(
            # name=new_name,
            etype=new_etype,
            nconn=new_nconn,
            elements=list(merged_dict.values())
        )

    @property
    def numEl(self) -> int:
        """Restituisce dinamicamente il numero di nodi correnti."""
        return len(self.elements)
    
@dataclass
class Face:

    eID: int = 0
    fID: int = 0
    fconn: List[int] = field(default_factory=list)

@dataclass
class SurfaceSet:
    name:  str = ""
    faces: List[Face] = field(default_factory=list)
    etype: str = ""

    def add_face(self, face: Face):
        self.faces.append(face)

@dataclass(frozen=False, slots=True)
class FEMMesh:

    # default working Dir
    # -------------------
    work_dir: Path
    inpName : str

    # File contents
    # -------------
    ccx_lines: List[str] = field(default_factory=list)
    inp_lines: List[str] = field(default_factory=list)
    
    name_inp: str = ""
    file_inp: str = ""

    # prepare Solid Mesh #
    # ================== #
    # create dataset classes
    # ----------------------
    nall : NodeSet    = field(default_factory=lambda: NodeSet(name="Nall"     ))
    eall : ElementSet = field(default_factory=lambda: ElementSet(name="MyEall"))
    bskin: SurfaceSet = field(default_factory=lambda: SurfaceSet(name="Bskin" ))

    node_sets   : Dict[str, NodeSet   ] = field(default_factory=dict)
    element_sets: Dict[str, ElementSet] = field(default_factory=dict)
    surface_sets: Dict[str, SurfaceSet] = field(default_factory=dict)

    # Other data
    # ----------
    disp_set: object | None = None
    pv_fem_skin: object | None = None
    pv_fem_skin_FO: object | None = None

    # Metrics
    # -------
    num_nodes: int = 0
    num_elements: int = 0
    bounding_box: object | None = None

    # # read ccx file to list
    # # ---------------------
    # self._read_ccx()

    # # search for inp include
    # # ----------------------
    # self._sear_inp()

    # # read inp file to list
    # # ---------------------
    # self._read_inp()

    # # read Nall node set
    # # ------------------
    # self._readNall (self.file_inp)
    
    # # read node Nset
    # # --------------
    # self._readNset (self.file_inp)

    # # read Eall elem set
    # # ------------------
    # self._readEall (self.file_inp)

    # # read elset elem set
    # # -------------------
    # self._readElset(self.file_inp)

    # # read elset elem set
    # # -------------------
    # self._readElset(self.file_ccx)

    # # read surface elem set
    # # ---------------------
    # self._readSuset(self.file_inp)

    # # update ccx main file w dload 
    # # ----------------------------
    # self.add_dlo()

    def file(self, name: str) -> Path:
        return self.work_dir / name

    @property
    def file_ccx(self) -> Path:
        return self.file(self.inpName + ".inp")
    
    @property
    def file_ccx_dlo(self) -> Path:
        return self.file(self.inpName + "-dlo.inp")
    
    def build(self):
        self._read_ccx()
        self._sear_inp()
        self._read_inp()
        self._readNall(self.file_inp)
        self._readNset(self.file_inp)
        self._readEall(self.file_inp)
        self._readElset(self.file_inp)
        self._readElset(self.file_ccx)
        self._readSuset(self.file_inp)

        self.num_nodes = self.nall.numNd
        self.num_elements = self.eall.numEl

        return self

    # -------------------------
    # FILE READING
    # -------------------------
    def _read_ccx(self):
        with open(self.file_ccx, "r", encoding='utf-8', errors='ignore') as f:
            self.ccx_lines = f.readlines()

    def _read_inp(self):
        with open(self.file_inp, "r", encoding='utf-8', errors='ignore') as f:
            self.inp_lines = f.readlines()

    def _sear_inp(self):
        
        lines = self.ccx_lines
        
        found = False
        for i, line in enumerate(lines):
            if "*include" in line.lower() and "input" in line.lower():
                idxE  = line.lower().find("input")
                self.name_inp = line[idxE:].split("=")[1].strip().split(",")[0]
                self.file_inp = os.path.join(self.work_dir, self.name_inp)
                found = True
                break
        
        # if not found assume mesh inside orig inp
        # ----------------------------------------
        if not found:
            self.file_inp = self.file_ccx
    
    # ------------------------
    # READ NALL from .inp FILE
    # ------------------------
    def _readNall(self, file: str):

        """
        Reads a Mesh.inp file, finds the start and end line indices of the *nall',
        read nall coords and ID
        """

        if file == self.file_inp: lines = self.inp_lines
        if file == self.file_ccx: lines = self.ccx_lines

        istart = None
        for i, line in enumerate(lines):
            if "*node" in line.lower() and self.nall.name.lower() in line.lower():
                istart = i
                break

        if istart is None:
            raise ValueError("Start line '*node' with 'Nall' not found")

        iend = None
        for i, line in enumerate(lines[istart + 1:], start=istart + 1):
            if line.startswith("*"):
                iend = i
                break
            
            nID, x, y, z = line.split(",")
            nID = int(nID)
            x   = float(x)
            y   = float(y)
            z   = float(z)

            new_node = Node(nID=nID, x=x, y=y, z=z)
            self.nall.add_node(new_node)

        if iend is None:
            raise ValueError("end line '*node' with 'Nall' not found")

        # self.nall.dnall = {node.nID: node for node in self.nall.nodes}

    def _readNset(self, file: str):

        """
        Reads a Mesh.inp file, finds the start and end line indices of the *nall',
        read nall coords and ID
        """

        if file == self.file_inp: lines = self.inp_lines
        if file == self.file_ccx: lines = self.ccx_lines

        istart = None
        for i, line in enumerate(lines):

            if "*nset" in line.lower() and "nset" in line.lower():
                istart = i

                idxN  = line.lower().find("nset")
                nameN = line[idxN:].split("=")[1].strip().split(",")[0]

                nset = NodeSet(name=nameN)
                for line in lines[istart + 1:]:
                    if not line.strip() or line.startswith("*"):

                        nset.dnall = {node.nID: node for node in nset.nodes}
                        self.node_sets[nameN] = nset
                        break
                    
                    ndList = line.split(",")
                    ndList = [int(x) for x in ndList if x.strip()]
                    for nID in ndList:
                        new_nd      = Node()
                        new_nd.nID  = int(nID)
                        ref_nd = self.nall.dnall.get(nID)
                        nset.add_node(ref_nd)

        # check for EOF and add nset
        # --------------------------
        try:
            if nset not in self.node_sets:
                self.node_sets[nameN] = nset
        except: pass

    def _readEall(self, file: str):

        """Reads a Mesh.inp file, finds the start and end line indices of the *nall',
           read nall coords and ID"""

        if file == self.file_inp: lines = self.inp_lines
        if file == self.file_ccx: lines = self.ccx_lines

        istart = None
        first = True
        for i, line in enumerate(lines):
            if "*element" in line.lower() and "elset" in line.lower():
                istart = i
                
                idxE  = line.lower().find("elset")
                nameE = line[idxE:].split("=")[1].strip().split(",")[0]
                # if file == self.file_inp: print("nameE", nameE)

                EallSet = ElementSet(name=nameE)
                idx = line.lower().find("type")
                if idx == -1:
                    raise ValueError("cannot find eltype of *element")
                
                elType = line[idx:].split("=")[1].strip()
                # retrieve elem node number for known types
                # ----------------------------------------- 
                nconn = None
                nconn = elType_nconn.get(elType)
                if nconn == None: raise ValueError("elem type=", elType, "not supported yet")

                # fill both my MyEall struct and the found element sets
                # -----------------------------------------------------
                if first:
                    self.eall.etype = elType
                    self.eall.nconn = nconn
                    first = False
                
                EallSet.etype = elType
                EallSet.nconn = nconn

                iend = None
    
                for i, line in enumerate(lines[istart + 1:], start=istart + 1):
                    if not line.strip() or line.startswith("*"):
                        self.element_sets[nameE] = EallSet
                        iend = i
    
                        break
                    
                    conn = line.split(",")
    
                    new_el      = Element()
                    new_el.eID  = int(conn[0])
    
                    for n in range(nconn):
                    
                        new_el.econn.append(int(conn[n+1]))
    
                    self.eall.add_element(new_el)
                    EallSet.add_element(new_el)
    
                if iend is None:
                    iend = len(lines)  # if no next '*' found, take till end
                    # break
    
        if istart is None:
            raise ValueError("Start line '*element' with 'elset' not found")
        
        # self.eall.deall = {el.eID: el for el in self.eall.elements}

    def _readElset(self, file: str):

        if file == self.file_inp: lines = self.inp_lines
        if file == self.file_ccx: lines = self.ccx_lines

        istart = None
        for i, line in enumerate(lines):
            if "*elset" in line.lower() and "elset" in line.lower():
                istart = i

                idxE  = line.lower().find("elset")
                nameE = line[idxE:].split("=")[1].strip().split(",")[0]

                fuf, elset_str = line.split(",")
                idx = elset_str.lower().find("elset")

                elSetN = elset_str[idx:].split("=")[1].strip()

                elSet = ElementSet(name=elSetN)
                elSet.etype = self.eall.etype
                elSet.nconn = self.eall.nconn

                if file == self.file_inp:

                    for line in lines[istart + 1:]:
                        if not line.strip() or line.startswith("*"):
                            self.element_sets[elSetN] = elSet
                            break
                        
                        elList = line.split(",")
                        elList = [int(x) for x in elList if x.strip()]
                        for elemID in elList:
                            new_el      = Element()
                            new_el.eID  = int(elemID)

                            # retrieve element node connectivity from eall
                            # --------------------------------------------
                            ref_el = self.eall.deall.get(elemID)
                            new_el.econn = ref_el.econn.copy()
                            elSet.add_element(new_el)

                if file == self.file_ccx:
                    for line in lines[istart + 1:]:
                        if not line.strip() or line.startswith("*"):
                            elSet.name = elSetN
                            elSet.deall = {el.eID: el for el in elSet.elements}
                            self.element_sets[elSetN] = elSet
                            break
                    
                        elsetList = line.split(",")
                        elsetList = [s.strip() for s in line.split(",") if s.strip()]
                        for els_name in elsetList:
                            elSet += self.element_sets[els_name]

        # check for EOF and add elset
        # --------------------------
        try:
            if elSet not in self.element_sets:
                self.element_sets[elSetN] = elSet
        except: pass
    
    def _readSuset(self, file: str):

        if file == self.file_inp: lines = self.inp_lines
        if file == self.file_ccx: lines = self.ccx_lines

        istart = None
        for i, line in enumerate(lines):
            if "*surface" in line.lower() and "element" in line.lower():
                istart = i

                idxS  = line.lower().find("name")
                nameS = line[idxS:].split("=")[1].strip().split(",")[0]

                suSet = SurfaceSet(name=nameS)

                for line in lines[istart + 1:]:
                    if not line.strip() or line.startswith("*"):
                        self.surface_sets[nameS] = suSet
                        break

                    elset_face, fidx = line.strip().split(",")

                    fidx = str(fidx.lstrip())
                    fidx = int(fidx[1:]) - 1

                    found = False
                    for n, elset in enumerate(self.element_sets):
                        if elset_face == elset:
                            found = True
                            break

                    if not found:
                        outMes = ' E: cannot find elset ' + elset_face + ' from surface ' + nameS + ' \n Bye!\n'
                        raise Exception(outMes)

                    for elem in self.element_sets[elset_face].elements:
                        new_face = Face(eID=elem.eID, fID=fidx)

                        ref_el = self.eall.deall.get(elem.eID)
                        econn = ref_el.econn.copy()

                        etype = self.eall.etype
                        fidxs = elType_faces.get(etype)

                        face_idx = fidxs[fidx]
                        econn = np.array(econn)
                        new_face.fconn = econn[face_idx]
                        
                        suSet.add_face(new_face)

        # check for EOF and add suset
        # --------------------------
        try:
            if suSet not in self.surface_sets:
                self.surface_sets[nameS] = suSet
        except: pass

    # -------------------------
    # EXTRA UTILITIES
    # -------------------------
    def get_all_centroids(self) -> Dict[int, Tuple[float, float, float]]:
        centroids = {}
        for es in self.element_sets.values():
            for el in es.elements:
                centroids[el.eID] = el.calcola_centroide(self.node_set)

        return centroids

    def add_dlo(self):

        # read orig main ccx file
        # -----------------------
        with open(self.file_ccx, 'r', encoding='utf-8', errors='ignore') as ccx:
            ccx_lines = ccx.readlines()
            ccx.close()

        up_lines = []
        for i, line in enumerate(ccx_lines):
            if "*dload" in line.lower():
                break
            
        up_lines = ccx_lines[:i+1]

        # add line after dload card
        # -------------------------
        newL = "*INCLUDE, INPUT=dload.dlo \n"
        up_lines.append(newL)

        for line in ccx_lines[i+1:]: 
            up_lines.append(line)

        # write upd ccx main file w dload
        # -------------------------------
        with open(self.file_ccx_dlo, 'w', encoding='utf-8') as up_ccx:
            up_ccx.writelines(up_lines)

    def summary(self):
        return {
            "num_nodes": self.num_nodes,
            "num_elements": self.num_elements,
            "num_element_sets": len(self.element_sets),
            "bounding_box": self.bounding_box,
        }

    def add_Eblocks(self, p, Eblocks, order):
        
        size = 35
        startpos = 12
        # ------------------------------------
    
        if order == 1:
            # add mesh wireframe 
            # ------------------
            p.add_mesh(Eblocks, show_edges=True, style='wireframe', color='grey', opacity=0.1, lighting=False)
    
        actors_elem = {}
        widgets_elem = {}
    
        # add each block individually for better handling
        # -----------------------------------------------
        for i in range(Eblocks.n_blocks):
            
            block = Eblocks[i]
            block_name = Eblocks.keys()[i]
            if order == 2: block_name += '_so'
    
            actor = p.add_mesh(block, label=block_name, show_edges=True, name=block_name)
            actors_elem[block_name] = actor
    
            callback = SetVisibilityCallback(actor)
            widget = p.add_checkbox_button_widget(
                callback,
                value=True,
                position=(5, startpos),
                size=size,
                border_size=1,
                color_on= actor.prop.color,
                color_off='white',
                background_color='grey',
            )
            startpos = startpos + size + (size // 10)
        
            widgets_elem[block_name] = widget  
    
        p.add_legend()
        p.show_axes()
    
        return actors_elem, widgets_elem

    def add_Sblocks(self, p: pv.Plotter, Sblocks, order):

        size = 35
        startpos = 12
        # ------------------------------------

        if order == 1:
            # add mesh wireframe 
            # ------------------
            p.add_mesh(Sblocks, show_edges=True, style='wireframe', color='black', opacity=0.2, lighting=False)

        actors_surf = {}
        widgets_surf = {}

        # if there are not Sblocks, exit
        # ------------------------------
        if not Sblocks.n_blocks: return actors_surf, widgets_surf

        # add each block individually for better handling
        # -----------------------------------------------
        for i in range(Sblocks.n_blocks):

            block = Sblocks[i]
            block_name = Sblocks.keys()[i]
            if order == 2: block_name += '_so'

            actor = p.add_mesh(block, label=block_name, show_edges=True, name=block_name)
            actors_surf[block_name] = actor

            callback = SetVisibilityCallback(actor)
            widget = p.add_checkbox_button_widget(
                callback,
                value=True,
                position=(5, startpos),
                size=size,
                border_size=1,
                color_on= actor.prop.color,
                color_off='white',
                background_color='grey',
            )
            startpos = startpos + size + (size // 10)
            widgets_surf[block_name] = widget  # 👈 store it

        p.show_axes()
        p.add_legend()    

        return actors_surf, widgets_surf

    def add_Nblocks(self, p, Nblocks):

        size = 35
        startpos = 12
        # ------------------------------------

        # add mesh wireframe 
        # ------------------
        p.add_mesh(Nblocks, show_edges=True, style='wireframe', color='black', opacity=0.1, lighting=False)

        actors_node = {}
        # add each block individually for better handling
        # -----------------------------------------------
        for i in range(Nblocks.n_blocks):
            block = Nblocks[i]
            block_name = Nblocks.keys()[i]

            actor = p.add_mesh(block, label=block_name, show_edges=True, name=block_name)
            actors_node[block_name] = actor

            callback = SetVisibilityCallback(actor)
            p.add_checkbox_button_widget(
                callback,
                value=True,
                position=(5.0, startpos),
                size=size,
                border_size=1,
                color_on= actor.prop.color,
                color_off='white',
                background_color='grey',
            )
            startpos = startpos + size + (size // 10)

        p.show_axes()
        p.add_legend()


    def show_ccx(self, nblocks=1, step=1, col="green"):

        if nblocks < 1 and nblocks != -1:
            raise ValueError("nblocks must be >= 1")

        if step < 1:
            raise ValueError("step must be >= 1")
        
            # retrieve some vars
        # ------------------
        nall = self.nall
        eall = self.eall

        # retrieve ccx sets
        # -----------------
        ndsets = self.node_sets.values()
        elsets = self.element_sets.values()
        susets = self.surface_sets.values()

        mNblocks = pv.MultiBlock()
        for n, ndset in enumerate(ndsets):

            nd_point = np.array([[nd.x, nd.y, nd.z] for nd in ndset.nodes]) 
            mNdset = pv.PolyData(nd_point)

            mNblocks.append(mNdset)
            mNblocks.set_block_name(n, ndset.name)

        # retrieve all node coordinate from Nall
        # --------------------------------------
        points  = np.array([[nd.x, nd.y, nd.z] for nd in nall.nodes])

        # Retrieve 3D element sets
        # ========================
        # finally assemble mesh FEM
        # -------------------------
        mEblocks = pv.MultiBlock()
        mEblocks_fo = pv.MultiBlock()

        for e, elset in enumerate(elsets):

            # retrieve all elem connectivity from Eall
            # ----------------------------------------
            el_conn = np.array([el.econn for el in elset.elements])  # (nelements, nconn)
            el_conn -= 1  # convert 1-based to 0-based for VTK

            # retieve elem connectivity size
            # ------------------------------
            nconn = elset.nconn

            # compute number of elem in Eall
            # ------------------------------
            num_elems = len(elset.elements)

            # prepare cell array for pyvista
            # ------------------------------
            # -> tell for each elem its connectivity
            # -> -----------------------------------
            cells = np.column_stack([np.full(num_elems, nconn), el_conn])

            # define cell type for pyvista
            # ----------------------------
            elType = vtk_cell_map.get(elset.etype)
            if elType == None: raise ValueError("elem type=", eall.etype, "not supported yet")
            celltypes = np.full(num_elems, elType, dtype=np.uint8)

            mElset = pv.UnstructuredGrid(cells, celltypes, points)

            mEblocks.append(mElset)
            mEblocks.set_block_name(e, elset.name)

            # retrieve first order element from second order
            # ----------------------------------------------
            fo_eltype  = eltype_2to1.get(elset.etype)
            fo_nconn   = elType_nconn.get(fo_eltype)
            fo_el_conn = el_conn[:, :fo_nconn]

            cells = np.column_stack([np.full(num_elems, fo_nconn), fo_el_conn])

            fo_elType  = vtk_cell_map.get(fo_eltype)
            if fo_elType == None: raise ValueError("elem type=", fo_eltype, "not supported yet")
            celltypes = np.full(num_elems, fo_elType, dtype=np.uint8)

            mElset_fo = pv.UnstructuredGrid(cells, celltypes, points)
            mEblocks_fo.append(mElset_fo)
            mEblocks_fo.set_block_name(e, elset.name)

        # # check mesh integrity
        # # --------------------
        # report = mEblocks_fo.validate_mesh(exclude_fields=['unused_points'], report_body='fields')

        # if not report.is_valid:
        #     msg ="Error in FEM Mesh"
        #     self.sim_errors.emit(msg,report)

        # elif report.is_valid:
        #     msg ="Mesh check Passed"
        #     self.sim_succes.emit(msg,report)

        def generate_report(dataset, level=0):

            # Setup spacing for nested blocks
            indent = "    " * level

            if level == 0:
                print("==================================================")
                print("          COMPOSITE MESH DETAILED REPORT          ")
                print("==================================================")
                if isinstance(dataset, pv.MultiBlock):
                    print(f"Total Top-Level Blocks: {dataset.n_blocks}\n")
                else:
                    print(f"Dataset Type: {type(dataset).__name__}\n")

            # 1. Handle MultiBlock Containers
            if isinstance(dataset, pv.MultiBlock):
                for i in range(dataset.n_blocks):
                    name = dataset.get_block_name(i) or f"Block_{i}"
                    block = dataset[i]

                    print(f"{indent}👉 Block [{i}]: '{name}'")
                    if block is None:
                        print(f"{indent}   [Empty Block]")
                        continue

                    print(f"{indent}   • Data Type: {type(block).__name__}")

                    # Recurse down into the block
                    generate_report(block, level=level + 1)
                    print(f"{indent}" + "-" * 40)

            # 2. Handle Geometric Datasets (UnstructuredGrid, PolyData, etc.)
            elif hasattr(dataset, 'distinct_cell_types'):
                print(f"{indent}   • Total Cells:  {dataset.n_cells}")
                print(f"{indent}   • Total Points: {dataset.n_points}")

                # Loop through the native PyVista CellType Enum objects
                for cell_enum in dataset.distinct_cell_types:
                    # Count occurrences by comparing the enum's underlying integer value
                    cell_count = np.sum(dataset.celltypes == cell_enum.value)
                    print(f"{indent}   • Element Types: {cell_enum.name}")

            # 3. Handle Tabular Data (Tables without geometry)
            elif isinstance(dataset, pv.Table):
                print(f"{indent}   • Columns (Arrays): {list(dataset.keys())}")
                print(f"{indent}   • Number of Rows:   {dataset.n_rows}")

            else:
                print(f"{indent}   • Metadata or Non-Standard Data Type")

        # generate_report(mEblocks_fo)

        # if not report.is_valid:
            # raise ValueError("Found Error/s in FEM Mesh\n check printed output\n")

        # Retrieve 2D surface sets
        # ========================
        mSblocks = pv.MultiBlock()
        mSblocks_fo = pv.MultiBlock()
        for s, suset in enumerate(susets):

            # define cell type for pyvista
            # ----------------------------
            elType = elType_2D.get(self.eall.etype)
            nconn  = elType_2D.get(elType)
            if nconn == None: raise ValueError("2D elem type=", elType, "not supported yet")

            # compute number of elem in blade
            # -------------------------------
            num_elems = len(suset.faces)

            # retrieve all elem connectivity from Eall
            # ----------------------------------------
            fa_conn = np.array([fa.fconn for fa in suset.faces])  # (nelements, nconn)
            fa_conn -= 1  # convert 1-based to 0-based for VTK

            # prepare cell array for pyvista
            # ------------------------------
            # -> tell for each elem its connectivity
            # -> -----------------------------------
            cells = np.column_stack([np.full(num_elems, nconn), fa_conn])

            celltypes = np.full(num_elems, elType, dtype=np.uint8)
            mSurf = pv.UnstructuredGrid(cells, celltypes, points)

            mSblocks.append(mSurf)
            mSblocks.set_block_name(s, suset.name)

            # retrieve first order element from second order
            # ----------------------------------------------
            # define cell type for pyvista
            # ----------------------------
            fo_eltype = eltype_2to1.get(self.eall.etype)
            fo_elType = elType_2D.get(fo_eltype)
            fo_nconn  = elType_2D.get(fo_elType)
            if fo_nconn == None: raise ValueError("2D elem type=", fo_elType, "not supported yet")

            fo_fa_conn = fa_conn[:, :fo_nconn]

            # prepare cell array for pyvista
            # ------------------------------
            # -> tell for each elem its connectivity
            # -> -----------------------------------
            cells = np.column_stack([np.full(num_elems, fo_nconn), fo_fa_conn])

            celltypes = np.full(num_elems, fo_elType, dtype=np.uint8)
            mSurf_fo = pv.UnstructuredGrid(cells, celltypes, points)

            mSblocks_fo.append(mSurf_fo)
            mSblocks_fo.set_block_name(s, suset.name)

        # prepare pyvista plotter
        # -----------------------
        pv.global_theme.color_cycler = 'default'
        p = pv.Plotter(shape=(1, 3), window_size = (1600, 900) ,notebook=False)  
        p.enable_parallel_projection()

        p.subplot(0, 0)
        p.add_title('Element Sets', font='courier', color='w', font_size=9)
        p.renderer.set_color_cycler('default')
        actors_efo, widgets_efo = self.add_Eblocks(p, mEblocks_fo, order=1)
        actors_eso, widgets_eso = self.add_Eblocks(p, mEblocks, order=2)

        p.subplot(0, 1)
        p.add_title('Surface Sets', font='courier', color='w', font_size=9)
        actors_sfo, widgets_sfo = self.add_Sblocks(p, mSblocks_fo, 1)
        actors_sso, widgets_sso = self.add_Sblocks(p, mSblocks, 2)

        p.subplot(0, 2)
        p.add_title('Node Sets', font='courier', color='w', font_size=9)
        self.add_Nblocks(p, mNblocks)

        def set_eactors_enabled(actors_on, actors_off, widgets_on, widgets_off):
            p.subplot(0, 0)

            legend_entries = []
            # Hide the actors you don't want to see
            for actor in actors_off.values():
                actor.SetVisibility(False)

            # Show the actors you want to see
            for name, actor in actors_on.items():
                actor.SetVisibility(True)
                legend_entries.append([name, actor.prop.color])

            for widget in widgets_off.values():
                widget.Off()
                widget.GetRepresentation().SetVisibility(False)  # Hides it from the screen

            for widget in widgets_on.values():
                widget.On()
                widget.GetRepresentation().SetVisibility(True)   # Shows it on the screen
                widget.GetRepresentation().SetState(1)

            p.remove_legend()  
            p.add_legend(labels=legend_entries)  

        def set_sactors_enabled(actors_on, actors_off, widgets_on, widgets_off):

            p.subplot(0, 1)

            legend_entries = []
            # Hide the actors you don't want to see
            for actor in actors_off.values():
                actor.SetVisibility(False)

            # Show the actors you want to see
            for name, actor in actors_on.items():
                actor.SetVisibility(True)
                legend_entries.append([name, actor.prop.color])

            for widget in widgets_off.values():
                widget.Off()
                widget.GetRepresentation().SetVisibility(False)  # Hides it from the screen

            for widget in widgets_on.values():
                widget.On()
                widget.GetRepresentation().SetVisibility(True)   # Shows it on the screen
                widget.GetRepresentation().SetState(1)

            p.remove_legend()  # Wipe the old legend off the screen
            p.add_legend(labels=legend_entries)  # Create a fresh one with only the active items

        set_eactors_enabled(actors_efo, actors_eso, widgets_efo, widgets_eso)
        set_sactors_enabled(actors_sfo, actors_sso, widgets_sfo, widgets_sso)

        def toggle_eorder(value):

            if value == '1st Order': 
                set_eactors_enabled(actors_efo, actors_eso, widgets_efo, widgets_eso)
            elif value == '2nd Order':    
                set_eactors_enabled(actors_eso, actors_efo, widgets_eso, widgets_efo)

        pv.global_theme.slider_styles.modern.slider_width = 0.02
        pv.global_theme.slider_styles.modern.tube_width = 0.02
        pv.global_theme.slider_styles.modern.slider_length = 0.04
        pv.global_theme.slider_styles.modern.cap_width = 0.01

        p.subplot(0, 0)
        p.add_text_slider_widget(
            toggle_eorder,
            pointa = (0.5, 0.1),
            pointb = (0.6, 0.1),
            data=['1st Order', '2nd Order'],
            value=0,  # Start on '1st Order'
            style='modern'
        )

        def toggle_sorder(value):

            if value == '1st Order':    
                set_sactors_enabled(actors_sfo, actors_sso, widgets_sfo, widgets_sso)
            elif value == '2nd Order': 
                set_sactors_enabled(actors_sso, actors_sfo, widgets_sso, widgets_sfo)

        p.subplot(0, 1)
        p.add_text_slider_widget(
            toggle_sorder,
            pointa = (0.5, 0.1),
            pointb = (0.6, 0.1),
            data=['1st Order', '2nd Order'],
            value=0,  # Start on '1st Order'
            style='modern'
        )
        p.background_color = '#52576e'

        renderers = [
            ("elsets", elsets, p.renderers[0]),
            ("susets", susets, p.renderers[1]),
            ("ndsets", ndsets, p.renderers[2]),
        ]

        # keep only non-empty
        active = [(name, r) for name, data, r in renderers if data]

        n = len(active)

        if n == 0:
            raise ValueError("Nothing to display")

        # redistribute viewports
        for i, (_, renderer) in enumerate(active):
            xmin = i / n
            xmax = (i + 1) / n
            renderer.SetViewport(xmin, 0, xmax, 1)

        # hide inactive renderers
        for name, data, renderer in renderers:
            if not data:
                renderer.SetViewport(0, 0, 0, 0)

        p.link_views()
        p.show()
        p.close()

        # # check mesh integrity
        # # --------------------
        # report = mEblocks_fo.validate_mesh(exclude_fields=['unused_points'], report_body='fields')

        # if not report.is_valid:
        #     msg ="Error in FEM Mesh"
        #     self.sim_errors.emit(msg,report)

        # elif report.is_valid:
        #     msg ="Mesh check Passed"
        #     self.sim_succes.emit(msg,report)
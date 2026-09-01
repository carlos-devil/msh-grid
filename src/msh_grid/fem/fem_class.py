import os
import numpy as np
import pyvista as pv

from pyvista import  CellType
from pathlib import Path

from dataclasses import dataclass, field
from typing import List, Dict, Tuple

from .fem_structures  import *
from .fem_definitions import *
from . import fem_operations

# setup checkbox function & properties
# ------------------------------------
class SetVisibilityCallback:
    """Helper callback to keep a reference to the actor being modified."""

    def __init__(self, actor):
        self.actor = actor

    def __call__(self, state):
        # self.actor.GetProperty().SetOpacity(1 if state else 0)
        self.actor.SetVisibility(state)

# FEMMesh is primarily the object containing FEM state:
@dataclass(frozen=False, slots=True)
class FEMMesh:

    # default working Dir
    # -------------------
    spath: Path
    inpName : str

    cgx: str = "usr/bin/cgx"

    # File contents
    # -------------
    ccx_lines: List[str] = field(default_factory=list)
    inp_lines: List[str] = field(default_factory=list)
    dat_lines: List[str] = field(default_factory=list)

    name_inp: str = ""
    file_inp: str = ""

    static: bool = False
    modale: bool = False
    
    lfem: float = 1.0

    # prepare Solid Mesh #
    # ================== #
    # create dataset classes
    # ----------------------
    nall : NodeSet    = field(default_factory=lambda: NodeSet(name="Nall"     ))
    eall : ElementSet = field(default_factory=lambda: ElementSet(name="MyEall"))
    bskin: SurfaceSet = field(default_factory=lambda: SurfaceSet(name="Bskin" ))
    steps: Dict[int, LoadStep] = field(default_factory=dict)    

    node_sets   : Dict[str, NodeSet   ] = field(default_factory=dict)
    element_sets: Dict[str, ElementSet] = field(default_factory=dict)
    surface_sets: Dict[str, SurfaceSet] = field(default_factory=dict)

    # ----------------------
    ndisp: NodeSet = field(default_factory=lambda: NodeSet())
    ndisp_eig: Dict[int, ModeSet] = field(default_factory=dict)

    # disp_set holds one of: None (not yet resolved), False (resolved, no
    # matching set found), or an ElementSet/SurfaceSet (resolved, found).
    disp_set: object | None = None
    ret_set: bool = False
    reqEig: List[str] = field(default_factory=list)

    # create object for store pyvista FEM mesh
    # ----------------------------------------
    # NOTE: this attribute previously had no type annotation, which meant
    # the dataclass machinery did not turn it into a slot given
    # slots=True on this class - any later `self.pv_fem_disp = ...`
    # would have raised AttributeError. Annotating it fixes that.
    pv_fem_disp: object | None = None

    report: object | None = None
    
    # pyvista object
    # --------------
    pv_fem_skin    : object | None = None
    pv_fem_skin_or : object | None = None
    pv_fem_skin_FO : object | None = None
    pv_fem_skin_rot: object | None = None

    # Metrics
    # -------
    num_nodes: int = 0
    num_elements: int = 0
    bounding_box: object | None = None

    # cache for the (nID -> [x, y, z]) array built from self.nall.nodes,
    # so repeated skin/surface extraction calls don't rebuild it from
    # scratch each time. Invalidated automatically whenever nall is
    # rebuilt via build().
    _points_cache: object | None = None

    def file(self, name: str) -> Path:
        return self.spath / name

    def get_points_array(self):
        """Return the (num_nodes, 3) coordinate array for self.nall.nodes.

        Cached: building this from Node objects is O(num_nodes) and was
        previously repeated on every call to exSurface()/extract_skin(),
        even within the same build(). Cache is cleared by build().
        """
        if self._points_cache is None:
            self._points_cache = np.array(
                [[nd.x, nd.y, nd.z] for nd in self.nall.nodes]
            )
        return self._points_cache

    @property
    def file_ccx(self) -> Path:
        return self.file(self.inpName + ".inp")

    @property
    def file_dat(self) -> Path:
        return self.file(self.inpName + ".dat")
    
    @property
    def file_ccx_dlo(self) -> Path:
        return self.file(self.inpName + "-dlo.inp")
    
    @property
    def skin(self):
        return self.pv_fem_skin

    def build(self):
        self._points_cache = None  # invalidate cached coordinate array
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

        self._read_dat()
        self._read_sol()
        
        self._retrieve_set()
        self.get_skin()
        self.load_data()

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

    def _read_dat(self):
        with open(self.file_dat, "r", encoding='utf-8', errors='ignore') as f:
            self.dat_lines = f.readlines()

    def _sear_inp(self):
        
        lines = self.ccx_lines
        
        found = False
        for i, line in enumerate(lines):
            if "*include" in line.lower() and "input" in line.lower():
                idxE  = line.lower().find("input")
                self.name_inp = line[idxE:].split("=")[1].strip().split(",")[0]
                self.file_inp = os.path.join(self.spath, self.name_inp)
                found = True
                break
        
        # if not found assume mesh inside orig inp
        # ----------------------------------------
        if not found:
            self.file_inp = self.file_ccx

        istart = 0
        step_id = 0

        while istart < len(lines):
        
            # Cerca *STEP
            for i, line in enumerate(lines[istart:], start=istart):
            
                if "*step" in line.lower():
                
                    step_start = i
                    step_id += 1

                    # Reset delle informazioni per il nuovo STEP
                    static = False
                    frequency = False
                    node_file = False
                    el_file = False
                    node_print = False

                    # Cerca *END STEP
                    for n, step_line in enumerate(
                        lines[step_start + 1:],
                        start=step_start + 1
                    ):

                        line_lower = step_line.lower()

                        if "*end step" in line_lower:
                        
                            step_end = n

                            # Salva le informazioni dello STEP
                            self.steps[step_id] = LoadStep(
                                start=step_start,
                                end=step_end,
                                static=static,
                                frequency=frequency,
                                node_file=node_file,
                                el_file=el_file,
                                node_print=node_print,
                            )

                            # Passa alla ricerca del prossimo STEP
                            istart = step_end + 1
                            break
                        
                        # Keyword presenti nello STEP corrente
                        if "*static" in line_lower:
                            static = True

                        if "*frequency" in line_lower:
                            frequency = True

                        if "*node file" in line_lower:
                            node_file = True

                        if "*el file" in line_lower:
                            el_file = True

                        if "*node print" in line_lower:
                            node_print = True

                    else:
                        raise Exception(
                            f'E: cannot find "*end step" after line {step_start}'
                        )

                    break
                
            else:
                break
        
        for step, info in self.steps.items():
            print(step, info)
    
    def _lines_for(self, file) -> List[str]:
        """
        Resolve which already-read line buffer corresponds to `file`.

        Replaces the previous repeated
            if file == self.file_inp: lines = self.inp_lines
            if file == self.file_ccx: lines = self.ccx_lines
        pattern (duplicated across 5 methods), which had no else/elif: if
        `file` matched neither, `lines` was left undefined and the first
        use below it raised a confusing NameError far from the real
        mistake. This raises a clear error immediately instead.
        """
        if file == self.file_inp:
            return self.inp_lines
        if file == self.file_ccx:
            return self.ccx_lines
        raise ValueError(f"Unknown source file for parsing: {file!r}")

    def _read_sol(self):

        for step, info in self.steps.items():
            if info.static and self.static:
                if not info.node_print: 
                    outMes = ' E: At the moment implemented only .dat format \n Bye!\n'
                    raise Exception(outMes)
                self._readCCX_static()
            if info.frequency and self.modale:
                if not info.node_print: 
                    outMes = ' E: At the moment implemented only .dat format \n Bye!\n'
                    raise Exception(outMes)
                self._readCCX_modal()

    # ------------------------
    # READ NALL from .inp FILE
    # ------------------------
    def _readNall(self, file: str):

        """
        Reads a Mesh.inp file, finds the start and end line indices of the *nall',
        read nall coords and ID
        """

        lines = self._lines_for(file)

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

        lines = self._lines_for(file)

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
                else:
                    # loop ran to completion without hitting a blank line
                    # or a new "*" keyword - i.e. this *NSET block runs to
                    # EOF. Store it here instead of relying on a bare
                    # except after the outer loop (previous behavior
                    # silently swallowed any error, not just "no set was
                    # ever found").
                    nset.dnall = {node.nID: node for node in nset.nodes}
                    self.node_sets[nameN] = nset

    def _readEall(self, file: str):

        """Reads a Mesh.inp file, finds the start and end line indices of the *nall',
           read nall coords and ID"""

        lines = self._lines_for(file)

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
                nconn = elType_nconn.get(elType)
                if nconn is None: raise ValueError("elem type=", elType, "not supported yet")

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
                    # BUG FIX: previously, if this *ELEMENT block ran to
                    # EOF without a trailing blank line or new "*" keyword,
                    # the loop above never reached its `break`, so
                    # `self.element_sets[nameE] = EallSet` never executed -
                    # elements were added to self.eall but the set itself
                    # silently never got registered in self.element_sets.
                    iend = len(lines)  # no next '*' found, block runs to EOF
                    self.element_sets[nameE] = EallSet

        if istart is None:
            raise ValueError("Start line '*element' with 'elset' not found")
        
        # self.eall.deall = {el.eID: el for el in self.eall.elements}

    def _readElset(self, file: str):

        lines = self._lines_for(file)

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
                    else:
                        # ran to EOF without a blank line / new "*" keyword
                        self.element_sets[elSetN] = elSet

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
                    else:
                        # ran to EOF without a blank line / new "*" keyword
                        elSet.name = elSetN
                        elSet.deall = {el.eID: el for el in elSet.elements}
                        self.element_sets[elSetN] = elSet

        # NOTE: the previous trailing
        #     try:
        #         if elSet not in self.element_sets: ...
        #     except: pass
        # was both a bare except (hides real bugs) and a no-op in
        # practice: `elSet not in self.element_sets` checks dict *keys*,
        # and elSet is an ElementSet object, so it could never equal a
        # string key - the condition was always True whenever this line
        # was reached, unconditionally overwriting/re-adding whatever the
        # last processed elset was. The for/else blocks above now handle
        # the actual EOF case explicitly, so this is no longer needed.
    
    def _readSuset(self, file: str):

        lines = self._lines_for(file)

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
                else:
                    # ran to EOF without a blank line / new "*" keyword
                    self.surface_sets[nameS] = suSet

    # -------------------------
    # EXTRA UTILITIES
    # -------------------------
    def get_all_centroids(self) -> Dict[int, Tuple[float, float, float]]:
        # BUG FIX: this used to reference `self.node_set`, which does not
        # exist on FEMMesh (only `node_sets` and `nall` do) - this method
        # would have raised AttributeError the first time it was called.
        centroids = {}
        for es in self.element_sets.values():
            for el in es.elements:
                centroids[el.eID] = el.centroid(self.nall)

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

        # retrieve all node coordinate from Nall (cached)
        # -----------------------------------------------
        points  = self.get_points_array()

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
            elType = elType_facetype.get(self.eall.etype)
            nconn  = facetype_nconn.get(elType)
            if nconn is None: raise ValueError("2D elem type=", elType, "not supported yet")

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
            fo_elType = elType_facetype.get(fo_eltype)
            fo_nconn  = facetype_nconn.get(fo_elType)
            if fo_nconn is None: raise ValueError("2D elem type=", fo_elType, "not supported yet")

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

    def _readCCX_static(self):

        lines = self.dat_lines  

        istart = None
        found = False
        for i, line in enumerate(lines):
            if "displacements" in line.lower():
                idxN  = line.lower().find("set")
                nameSet = line[idxN:].strip().split(" ")[1].lower()

                for k, v in self.node_sets.items():
                    if k.lower() == nameSet.lower():
                        print(k)
                        input()
                        STATIC_SET = v
                        istart = i
                        found = True
                        break

        if not found:
            outMes = '> Cannot find Nset = ' + nameSet + ' of ' + self.file_dat + ' inside the mesh nset\n Bye!'
            raise Exception(outMes)

        for line in lines[istart + 1:]:
            if not line.strip() or line.startswith("*"):
                continue
            
            nID, dx, dy, dz = line.split()
            nID = int(nID)
            ref_nd = STATIC_SET.dnall.get(nID)

            dx  = float(dx)
            dy  = float(dy)
            dz  = float(dz)
            ref_nd.dexx = dx
            ref_nd.deyy = dy
            ref_nd.dezz = dz

        for step, info in self.steps.items():
            if info.static:
                info.nset = STATIC_SET

    def _readCCX_modal(self):

        lines = self.dat_lines  

        istart    = 0
        step_id   = 0
        eig_found = [False] * len(self.reqEig)
        
        while istart < len(lines):
        
            # Cerca il prossimo EIGENVALUE NUMBER
            for i, line in enumerate(lines[istart:], start=istart):
            
                if "E I G E N V A L U E    N U M B E R" in line:
                
                    parts = line.strip().split()
                    eigNum = int(parts[-1])

                    print(f"Found eigenvalue {eigNum}")

                    eig_start = i
                    step_id += 1

                    # Trova la fine del blocco:
                    # prossimo EIGENVALUE oppure EOF
                    for n, step_line in enumerate(lines[eig_start + 1:],
                        start=eig_start + 1):

                        # Fine blocco = prossimo eigenvalue
                        if "E I G E N V A L U E    N U M B E R" in step_line:
                        
                            step_end = n
                            istart = n
                            break
                        
                        # Fine file = fine ultimo eigenvalue
                        if n == len(lines) - 1:
                        
                            step_end = len(lines)
                            istart = len(lines)
                            break
                        
                    # ---------------------------------------------------------
                    # Leggi gli spostamenti SOLO se questo eigenvalue è richiesto
                    # ---------------------------------------------------------
                    if eigNum in self.reqEig:
                    
                        idx = self.reqEig.index(eigNum)
                        eig_found[idx] = True
                        
                        print(f"Reading displacements for eigenvalue {eigNum}")
                        # Create a NodeSet for this eigenvalue
                        mode = ModeSet(
                            name=f"MODE_{eigNum}",
                            eig = eigNum
                        )
                        
                        for line_disp in lines[eig_start + 1:step_end]:
                            
                            if "displacements" in line_disp.lower():
                                idxN  = line_disp.lower().find("set")
                                nameSet = line_disp[idxN:].strip().split(" ")[1].lower()

                                for k, v in self.node_sets.items():
                                    if k.lower() == nameSet.lower():
                                        STATIC_SET = v
                                        break
                    
                            if not line_disp.strip() or line_disp.startswith("*"):
                                continue
                            
                            try:
                                nID, dx, dy, dz = line_disp.split()
                            except ValueError:
                                # La riga non è una riga di displacement
                                continue
                            
                            nID = int(nID)
                            ref_nd = STATIC_SET.dnall.get(nID)
                            
                            if ref_nd is None:
                                continue

                            # Create a new cNode
                            # ------------------
                            node = cNode(
                                nID=ref_nd.nID,
                                dexr=float(dx),
                                deyr=float(dy),
                                dezr=float(dz)
                            )

                            mode.nodes.append(node)

                        # Store the complete ModeSet for this eigenvalue
                        # ----------------------------------------------
                        self.ndisp_eig[eigNum] = mode

                    # Se abbiamo raggiunto EOF, esci
                    if istart >= len(lines):
                        break
                    
                    # Continua dal prossimo eigenvalue
                    break
                
            else:
                break
            
        if not all(eig_found):
            missing = [
                eig for eig, found in zip(self.reqEig, eig_found)
                if not found
            ]

            raise Exception(
                f"Cannot find requested eigenvalue(s): {missing}"
            )
        
        for step, info in self.steps.items():
            if info.frequency:
                # Assume all mode are on same nset
                # --------------------------------
                info.nset = STATIC_SET
                info.mods = self.ndisp_eig

    def _retrieve_set(self):
        
        if self.ret_set == False:
            
            for step, info in self.steps.items():
                if info.static and self.static:
                    ndisp = info.nset
                if info.frequency and self.modale:
                    ndisp = info.nset

            found = False
            dat_node_ids = set(ndisp.nodes_id)
            for elset in self.element_sets.values():
                elset_node_ids = list(set(nid for el in elset.elements for nid in el.econn))
                if dat_node_ids == set(elset_node_ids):
                    self.disp_set = elset
                    found = True

            for suset in self.surface_sets.values():
                suset_node_ids = list(set(nid for face in suset.faces for nid in face.fconn))
                if dat_node_ids == set(suset_node_ids):
                    self.disp_set = suset
                    found = True

            if not found:
                self.disp_set = False
            
            self.ret_set = True

    # Operations exposed as API
    def get_skin(self):
        return fem_operations.get_skin(self)

    # Operations exposed as API
    def load_data(self):
        return fem_operations.load_data(self)

    # Operations exposed as API
    def show_skin(self):
        return fem_operations.show_skin(self)
    
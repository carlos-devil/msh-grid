import os
import re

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
    
    cplx_modes: bool = False

    freq: List[float] = field(default_factory=list)
    nd: List[int] = field(default_factory=list)
    freq_family: List[int] = field(default_factory=list)    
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
                    nfreq     = 0
                    ndmin = -1
                    ndmax = -1

                    node_file = False
                    el_file = False
                    node_print = False

                    # Cerca *END STEP
                    for n, step_line in enumerate(
                        lines[step_start + 1:],
                        start=step_start + 1
                    ):

                        if frequency and nfreq == 0: 
                            if step_line.startswith("*"):
                                raise ValueError("cannot find n freq after *frequency step")

                            if step_line.strip().isdigit():
                                nfreq = int(step_line.strip())
   
                        if frequency and nfreq > 0 and ndmin==-1: 
                            if step_line.startswith("*SELECT CYCLIC SYMMETRY MODES"):
                                self.cplx_modes = True
                                idxN  = step_line.lower().find("modes")
                                ndSet = step_line[idxN:].strip().split(" ")
                                for item in ndSet:
                                    if item.lower().startswith('nmin'):
                                        ndmin = int(item.split('=')[1].rstrip(','))

                                    elif item.lower().startswith('nmax'):
                                        ndmax = int(item.split('=')[1].rstrip(','))

                                # legend:
                                #  - if nmin=0 and nmax=null => only nd = 0
                                #  - if nmax=x and nmin=null => from 0 -> x

                                if ndmin == -1 and ndmax!= -1: ndmin = 0
                                if ndmin ==  0 and ndmax== -1: ndmax = 0

                        line_lower = step_line.lower()

                        if "*end step" in line_lower:
                        
                            step_end = n

                            # Salva le informazioni dello STEP
                            self.steps[step_id] = LoadStep(
                                start=step_start,
                                end=step_end,
                                static=static,
                                frequency=frequency,
                                nfreq=nfreq,
                                ndmin=ndmin,
                                ndmax=ndmax,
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


    def _readCCX_static(self):

        lines = self.dat_lines  

        dispxyz = np.array([[nd.dexx, nd.deyy, nd.dezz] for nd in self.nall.nodes])
        print(dispxyz)
        input()

        istart = None
        found = False
        for i, line in enumerate(lines):
            if "displacements" in line.lower():
                idxN  = line.lower().find("set")
                nameSet = line[idxN:].strip().split(" ")[1].lower()

                for k, v in self.node_sets.items():
                    if k.lower() == nameSet.lower():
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
        
        """Parses CalculiX cyclic symmetry output where frequencies and 
        displacements are grouped strictly by Nodal Diameter.
        """

        modes: Dict[tuple, ModeSet] = {}

        # 1. Define section headers
        headers = [
            r"^\s*E\s*I\s*G\s*E\s*N\s*V\s*A\s*L\s*U\s*E\s+O\s*U\s*T\s*P\s*U\s*T\s*$",
            r"^\s*P\s*A\s*R\s*T\s*I\s*C\s*I\s*P\s*A\s*T\s*I\s*O\s*N\s+F\s*A\s*C\s*T\s*O\s*R\s*S\s*$",
            r"^\s*E\s*F\s*F\s*E\s*C\s*T\s*I\s*V\s*E\s+M\s*O\s*D\s*A\s*L\s+M\s*A\s*S\s*S\s*$",
            r"^\s*T\s*O\s*T\s*A\s*L\s+E\s*F\s*F\s*E\s*C\s*T\s*I\s*V\s*E\s+M\s*A\s*S\s*S\s*$",
            r"^\s*E\s*I\s*G\s*E\s*N\s*V\s*A\s*L\s*U\s*E\s+N\s*U\s*M\s*B\s*E\s*R(?:\s+\d+)?\s*$",        
            r"^\s*R\s*E\s*A\s*L\s+P\s*A\s*R\s*T\s*$",
            r"^\s*I\s*M\s*A\s*G\s*I\s*N\s*A\s*R\s*Y\s+P\s*A\s*R\s*T\s*$",
        ]
    
        # 2. Combine with capturing group parentheses (...)
        pattern = r"(?m)(" + "|".join(headers) + r")"
    
        # 3. Split the whole file. 
        # Output list format: [preamble, Header1, Block1, Header2, Block2, ...]
        with open(self.file_dat, "r") as f:
            DAT_LINES = f.read()

        dat_blocks = re.split(pattern, DAT_LINES)
        print(f"Preamble at top of file:\n{dat_blocks[0].strip()}\n" + "=" * 40)

        # Process Header + Content pairs
        for i in range(1, len(dat_blocks), 2):
            header = dat_blocks[i].strip()
            B_DATA   = dat_blocks[i + 1].strip()
        
            # print(f"HEADER KEY: {header}")
            if re.search(
                r"E\s*I\s*G\s*E\s*N\s*V\s*A\s*L\s*U\s*E\s+O\s*U\s*T\s*P\s*U\s*T",
                header
            ):
                print(">>> This is the EIGENVALUE OUTPUT section")
                print("-" * 40)
                
                md_fam = []
                freq = []
                nd = []

                for line in B_DATA.splitlines():
                    
                    if not line.strip():
                        continue
                    p = line.split()
                    
                    if not self.cplx_modes:
                        try:

                            md_num = int(p[0])
                            md_fre = float(p[3])
                            
                            md_fam.append(md_num)
                            freq.append(md_fre)

                        except ValueError:
                            continue

                    if self.cplx_modes:
                        try:

                            nd_num = int(p[0])
                            md_num = int(p[1])
                            md_fre = float(p[4])
                            
                            # nd.append(nd_num)
                            md_fam.append(md_num)
                            freq.append(md_fre)

                        except ValueError:
                            continue
                    
            eig_match = re.search(
                r"^\s*E\s*I\s*G\s*E\s*N\s*V\s*A\s*L\s*U\s*E\s+N\s*U\s*M\s*B\s*E\s*R(?:\s+(\d+))?\s*$",
                header
            )

            if eig_match:
                EIG_NUM = int(eig_match.group(1)) 
                print(f">>> Eigenvalue number: {EIG_NUM}")
                print("-" * 40)
                
                # Create a ModeSet for this eigenvalue
                # ------------------------------------
                mode = ModeSet(
                    name=f"MODE_{EIG_NUM}",
                    eig  = EIG_NUM,
                    freq = freq[EIG_NUM-1]
                    # nd   = 
                )

                if not self.cplx_modes:

                    for line in B_DATA.splitlines():
                        
                        if not line.strip():
                            continue

                        if "displacements" in line.lower():
                            idxN  = line.lower().find("set")
                            nameSet = line[idxN:].strip().split(" ")[1].lower()
                            if nameSet == "nall":
                                DATA_SET = self.nall
                            else:
                                for k, v in self.node_sets.items():
                                    if k.lower() == nameSet.lower():
                                        DATA_SET = v
                                        break
                            continue
                                    
                        p = line.split()

                        try:

                            nID  = int(p[0])
                            dexx = float(p[1])
                            deyy = float(p[2])
                            dezz = float(p[3])


                            nID = int(nID)
                            ref_nd = DATA_SET.dnall.get(nID)

                            # Create a new cNode
                            # ------------------
                            node = cNode(
                                nID=ref_nd.nID,
                                dexr=float(dexx),
                                deyr=float(deyy),
                                dezr=float(dezz)
                            )
                            
                            mode.add_node(node)

                        except ValueError:
                            continue
                
                    # print(mode.name)
                    # Store the ModeSet for this eigenvalue
                    # -------------------------------------
                    modes[0, EIG_NUM] = mode

            if self.cplx_modes:
                
                real_match = re.search(
                    r"^\s*R\s*E\s*A\s*L\s+P\s*A\s*R\s*T\s*$",
                    header
                )
                if real_match:
                    print(">>> This is the REAL PART section")
                    print(f"DATA BLOCK (First 10 lines):\n" + "\n".join(B_DATA.splitlines()[:10]))
                    print("-" * 40)
                    # input()

                    for line in B_DATA.splitlines():

                        if not line.strip():
                            continue

                        if "displacements" in line.lower():
                            idxN  = line.lower().find("set")
                            nameSet = line[idxN:].strip().split(" ")[1].lower()
                            if nameSet == "nall":
                                DATA_SET = self.nall
                            else:
                                for k, v in self.node_sets.items():
                                    if k.lower() == nameSet.lower():
                                        DATA_SET = v
                                        break
                            continue

                        p = line.split()

                        try:

                            nID  = int(p[0])
                            dexx = float(p[1])
                            deyy = float(p[2])
                            dezz = float(p[3])


                            nID = int(nID)
                            ref_nd = DATA_SET.dnall.get(nID)

                            # Create a new cNode
                            # ------------------
                            node = cNode(
                                nID=ref_nd.nID,
                                dexr=float(dexx),
                                deyr=float(deyy),
                                dezr=float(dezz)
                            )

                            mode.add_node(node)

                        except ValueError:
                            continue
                    # print(mode.name)

                    # Store the ModeSet for this eigenvalue
                    # -------------------------------------
                    # modes[0, EIG_NUM] = mode
                
                imag_match = re.search(
                    r"^\s*I\s*M\s*A\s*G\s*I\s*N\s*A\s*R\s*Y\s+P\s*A\s*R\s*T\s*$",
                    header
                )
                if imag_match:
                    print(">>> This is the IMAG PART section")

                    print(f"DATA BLOCK (First 10 lines):\n" + "\n".join(B_DATA.splitlines()[:10]))
                    print("-" * 40)
                    # input()
            
                    for line in B_DATA.splitlines():
                        
                        if not line.strip():
                            continue
                        
                        
                        if "displacements" in line.lower():
                            idxN  = line.lower().find("set")
                            nameSet = line[idxN:].strip().split(" ")[1].lower()
                            if nameSet == "nall":
                                DATA_SET = self.nall
                            else:
                                for k, v in self.node_sets.items():
                                    if k.lower() == nameSet.lower():
                                        DATA_SET = v
                                        break
                            continue
                        p = line.split()

                        try:

                            nID  = int(p[0])
                            dexi = float(p[1])
                            deyi = float(p[2])
                            dezi = float(p[3])


                            nID = int(nID)
                            mode.upd_node(nID, dexi, deyi, dezi)

                        except ValueError:
                            continue

                    # Store the ModeSet for this eigenvalue
                    # -------------------------------------
                    modes[nd_num, EIG_NUM] = mode

        for step, info in self.steps.items():
            if info.frequency:
                # Assume all mode are on same nset
                # --------------------------------
                info.nset  = DATA_SET
                info.modes = modes

        # mdlist = self.get_modes(nd=8, eig=12)
        # for mode in mdlist:
            # print(mode.freq)
        # input()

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
    def save_rpt(self):
        return fem_operations.save_rpt(self)

    # Operations exposed as API
    def get_modes(self, *, nd=None, eig=None):
        return fem_operations.get_modes(self, nd=nd, eig=eig)

        # Operations exposed as API
    def load_data(self):
        return fem_operations.load_data(self)

    # Operations exposed as API
    def show_skin(self):
        return fem_operations.show_skin(self)
    
    # Operations exposed as API
    def show_ccx(self):
        return fem_operations.show_ccx(self)
    
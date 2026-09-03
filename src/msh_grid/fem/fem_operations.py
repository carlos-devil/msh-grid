from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .fem_class import FEMMesh

import os
import shutil
import subprocess
import numpy as np
import pyvista as pv

from .fem_structures  import *
from .fem_definitions import *
from .pv_helpers import SetVisibilityCallback

def exSurface(self: FEMMesh, give_elset: bool, pas_elset: ElementSet):

    if not give_elset:
        
        # extract surface from selected elset w cgx
        # -----------------------------------------

        nall = self.nall
        eall = self.eall
        elsets = self.element_sets.values()

        # retrieve all node coordinate from Nall (cached on FEMMesh)
        # -----------------------------------------------------------
        points  = self.get_points_array()

        # retrieve all elem connectivity from Eall
        # ----------------------------------------
        el_conn = np.array([el.econn for el in eall.elements])  # (nelements, nconn)
        el_conn -= 1  # convert 1-based to 0-based for VTK

        # retieve elem connectivity size
        # ------------------------------
        nconn = eall.nconn

        # compute number of elem in Eall
        # ------------------------------
        num_elems = len(eall.elements)

        # prepare cell array for pyvista
        # ------------------------------
        # -> tell for each elem its connectivity
        # -> -----------------------------------
        cells = np.column_stack([np.full(num_elems, nconn), el_conn])

        # define cell type for pyvista
        # ----------------------------
        elType = vtk_cell_map.get(eall.etype)
        if elType == None: raise ValueError("elem type=", eall.etype, "not supported yet")

        # if eall.etype == "S8R"  : elType = CellType.QUAD
        # if eall.etype == "C3D10": elType = CellType.QUADRATIC_TETRA

        celltypes = np.full(num_elems, elType, dtype=np.uint8)

        # surface = mEall.extract_surface(pass_cellid=True)   
        # surface = surface.clean()          

        # finally assemble mesh FEM
        # -------------------------
        mBlocks = pv.MultiBlock()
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
            # if elset.etype =="C3D10": elType = CellType.QUADRATIC_TETRA
            elType = vtk_cell_map.get(elset.etype)

            celltypes = np.full(num_elems, elType, dtype=np.uint8)

            mElset = pv.UnstructuredGrid(cells, celltypes, points)

            mBlocks.append(mElset)
            mBlocks.set_block_name(e, elset.name)

        # prepare pyvista plotter
        # -----------------------
        pv.global_theme.color_cycler = 'default'
        p = pv.Plotter()

        # checkbox layout properties
        # (SetVisibilityCallback is imported from pv_helpers, shared with fem_class.py)
        # ------------------------------------
        size = 35
        startpos = 12
        # ------------------------------------

        # add mesh wireframe 
        # ------------------
        p.add_mesh(mBlocks, show_edges=True, style='wireframe', color='black', opacity=0.1)

        actors = {}
        # add each block individually for better handling
        # -----------------------------------------------
        for i in range(mBlocks.n_blocks):
            block = mBlocks[i]
            block_name = mBlocks.keys()[i]

            actor = p.add_mesh(block, label=block_name, show_edges=True, name=block_name)
            actors[block_name] = actor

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

        # OPTIONAL: setup cell or mesh (block) picker
        # -------------------------------------------
        # p.enable_element_picking(mode="cell",pickable_window=True, picker="cell", tolerance=0.0001)
        # p.enable_element_picking(mode="mesh",pickable_window=True, picker="cell", tolerance=0.0001)

        p.show_axes()
        p.add_legend()
        p.show()
        p.close()

        sel = []
        # blade = ElementSet
        blade_elsets = {}

        # save elset name of active blocks
        # --------------------------------
        for name, actor in actors.items():
            if actor.GetVisibility():
                sel.append(name)

        surfBlocks = pv.MultiBlock()
        for i in range(mBlocks.n_blocks):
            block = mBlocks[i]
            block_name = mBlocks.keys()[i]

            if block_name in sel: 
                surfBlocks.append(block) 
                blade_elsets[block_name] = (self.element_sets[block_name])

        blade = sum(blade_elsets.values(), ElementSet())
        check_etype = [elset.etype for elset in blade_elsets.values()]

        # check if all elset have same etype
        # ----------------------------------
        res = len(set(check_etype)) == 1
        if res: blade.etype = check_etype[0]
        else: 
            outMes = ' E: At the momement different element type not supported \n Bye!\n'
            raise Exception(outMes)

        blade.name = "FEM_Blade"
        mBlocks.save(os.path.join(self.spath, "mBlocks.vtm"))

    elif give_elset:
        blade_elsets = {}
        block_name = pas_elset.name
        blade_elsets[block_name] = (self.element_sets[block_name])

    # prepare cgx script for extract external surface
    # -----------------------------------------------
    fbd = os.path.join(self.spath, 'exSrufcgx.fbd')
    with open(fbd, "w") as cgx_scr:
        cgx_scr.write("read " + str(self.file_inp) + "\n")
        cgx_scr.write("read " + str(self.file_ccx) + "\n")
        for elset in blade_elsets.keys():
            cgx_scr.write("seta blade_skin e {:s}\n".format(elset))
        cgx_scr.write("comp blade_skin do\n")
        cgx_scr.write("send blade_skin abq surf\n")
        cgx_scr.write("quit\n")

    # if exists rename old export file
    # --------------------------------    
    skinF = os.path.join(self.spath, 'blade_skin.sur') 
    if os.path.isfile(skinF): shutil.move(skinF, skinF + ".old")

    cwd = self.spath
    # run local cgx and redirect o to log/err
    # ---------------------------------------
    log =  os.path.join(self.spath,'cgx_extract_surface_log.txt')
    err =  os.path.join(self.spath,'cgx_extract_surface_err.txt')
    log_out = open(log, "w")
    err_out = open(err, "w")
    subprocess.run([self.cgx, "-b", "exSrufcgx.fbd"] , cwd = cwd, stdout=log_out,stderr=err_out)
    log_out.close()
    err_out.close()

    # read & save ex surface in SurfaceSet
    # ------------------------------------
    if not os.path.isfile(skinF):
        outMes = ' E: cannot find output file ' + skinF + ' \n Bye!\n'
        raise Exception(outMes)

    with open(skinF, 'r') as sk:
        lines = sk.readlines()
    
    istart = None
    for i, line in enumerate(lines):
        if "*surface" in line.lower() and "name" in line.lower():
            istart = i
            break

    if istart is None:
        outMes = ' E: cannot find "*surface" definition in ' + skinF + ' \n Bye!\n'
        raise Exception(outMes)
    
    shell = False
    SHELL_TYPES = ['S3', 'S3R', 'S4', 'S4R', 'S6', 'S8', 'S8R']
    if pas_elset.etype in SHELL_TYPES:
        shell = True
        spos_l = []
        sneg_l = []

    for line in lines[istart + 1:]:
        elem, fidx =line.strip().split(",")
        
        eID = int(elem)
        fidx = str(fidx.lstrip())
        if shell: 
            if fidx == 'SPOS': spos_l.append(fidx)
            if fidx == 'SNEG': sneg_l.append(fidx)
            
            if fidx == 'SPOS' or fidx == 'SNEG':
                fidx = 0

                new_face = Face(eID=eID, fID=fidx)

                ref_el = self.eall.deall.get(eID)
                econn = ref_el.econn.copy()

                etype = self.eall.etype
                fidxs = elType_faces.get(etype)

                face_idx = fidxs[fidx]
                econn = np.array(econn)
                new_face.fconn = econn[face_idx]
                self.bskin.add_face(new_face)

        else:
            fidx = int(fidx[1:]) - 1

            new_face = Face(eID=eID, fID=fidx)
            
            ref_el = self.eall.deall.get(eID)
            econn = ref_el.econn.copy()
    
            etype = self.eall.etype
            fidxs = elType_faces.get(etype)
            
            face_idx = fidxs[fidx]
            econn = np.array(econn)
            new_face.fconn = econn[face_idx]
            self.bskin.add_face(new_face)

    # check also Normal consistency
    # -----------------------------
    if shell:
        if len(spos_l) and len(sneg_l):
            print("Error: some elements have flipped normals")
            if len(spos_l) > len(sneg_l):
                print("Display NEG normal elements")
                print(sneg_l)
            else: print(spos_l)

def get_skin(self: FEMMesh):

    # check if displ nodeset has been found inside ccx set
    # ---------------------------------------------------
    
    # if exist check if is a suSet or elSet
    # -------------------------------------
    if self.disp_set:

        try: 
            # try first w suSet
            # -------------------
            self.disp_set.faces
            self.bskin = self.disp_set

        except:
            # then switch to elSet
            # --------------------
            exSurface(self, True, self.disp_set)
    else: 
        exSurface(self, False, None)
    
    # extract blade skin from surface set
    # ===================================
    points  = self.get_points_array()

    # define cell type for pyvista
    # ----------------------------
    elType = elType_facetype.get(self.eall.etype)
    nconn  = facetype_nconn.get(elType)
    if nconn is None: raise ValueError("2D elem type=", elType, "not supported yet")

    # compute number of elem in blade
    # -------------------------------
    num_elems = len(self.bskin.faces)

    # retrieve all elem connectivity from Eall
    # ----------------------------------------
    fa_conn = np.array([fa.fconn for fa in self.bskin.faces])
    fa_conn -= 1  # convert 1-based to 0-based for VTK

    # prepare cell array for pyvista
    # ------------------------------
    # -> tell for each elem its connectivity
    # -> -----------------------------------
    cells = np.column_stack([np.full(num_elems, nconn), fa_conn])
    celltypes = np.full(num_elems, elType, dtype=np.uint8)
    SKIN = pv.UnstructuredGrid(cells, celltypes, points)

    # check mesh integrity
    # --------------------
    self.report = SKIN.validate_mesh(exclude_fields=['unused_points'], report_body='fields')

    if not self.report.is_valid:
        msg ="Error in FEM Mesh \n"
        print(msg,self.report)

        return False

    self.pv_fem_skin         = SKIN.copy()
    self.pv_fem_skin.points *= self.lfem

    self.pv_fem_skin_or = SKIN.copy()

    for step, info in self.steps.items():
        if info.static and self.static:
            ndisp = info.nset
        if info.frequency and self.modale:
            ndisp = info.nset

    blade = np.array([[nd.x, nd.y, nd.z] for nd in ndisp.nodes])
    blade *= self.lfem
    
    print(" -> save dim FEM skin to FEM_blade_skin.csv")
    fmt = '%1.6e', '%1.6e', '%1.6e'
    np.savetxt(os.path.join(self.spath, 'FEM_blade_skin.csv'), blade, fmt=fmt, delimiter=' , ')
    
    # compute also first order FEM skin
    # ---------------------------------
    elType3d = eltype_2to1.get(self.eall.etype)
    
    # -> check 1st order elem dim
    #    ------------------------
    elem_dim = elType_dim.get(elType3d)
    if elem_dim != 2:
    
    #   -> if 3d elem search for 2d one
    #      ----------------------------
        elType   = eltype_3to2d.get(elType3d)
        
    else: elType = elType3d

    # retrieve nconn of the 2d elem
    # -----------------------------
    nconn    = elType_nconn.get(elType)

    if nconn is None: raise ValueError("2D elem type=", elType, "not supported yet")

    elType = elType_facetype.get(elType)

    # compute number of elem in blade
    # -------------------------------
    num_elems = len(self.bskin.faces)

    # retrieve all elem connectivity from Eall
    # ----------------------------------------
    fa_conn = np.array([fa.fconn[:nconn] for fa in self.bskin.faces])
    fa_conn -= 1  # convert 1-based to 0-based for VTK
    
    # prepare cell array for pyvista
    # ------------------------------
    # -> tell for each elem its connectivity
    # -> -----------------------------------
    cells = np.column_stack([np.full(num_elems, nconn), fa_conn])
    celltypes = np.full(num_elems, elType, dtype=np.uint8)
    SKIN = pv.UnstructuredGrid(cells, celltypes, points)
    
    self.pv_fem_skin_FO = SKIN.copy()

    return True

def load_data(self: FEMMesh):

    load_static = False
    load_modale = False

    for step, info in self.steps.items():
        if info.static and self.static:
            load_static = True
            break
        if info.frequency and self.modale:
            modes = info.modes
            load_modale = True
            break
    
    if load_static:

        # load dim displacements
        # ----------------------
        dispxyz = np.array([[nd.dexx, nd.deyy, nd.dezz] for nd in self.nall.nodes])
        displ = np.sqrt(dispxyz[:, 0]**2 + dispxyz[:, 1]**2 + dispxyz[:, 2]**2)

        # inizialize FEM Displacements #
        # ============================ #
        self.pv_fem_skin['Dixyz']  = dispxyz
        self.pv_fem_skin['Dixyz'] *= self.lfem

        self.pv_fem_skin["Displ"]  = displ
        self.pv_fem_skin["Displ"] *= self.lfem

        self.pv_fem_skin_or['Dixyz']  = dispxyz
        self.pv_fem_skin_or["Displ"]  = displ
    
    if load_modale:

        # load dim displacements
        # ----------------------
        node_pos = {node.nID: i for i, node in enumerate(self.nall.nodes)}

        if not self.cplx_modes: 
            nd = 0

            for eig in self.reqEig:

                key = (nd, eig)

                if key not in modes:
                    raise ValueError(f" requested eig mode {eig} not found in ccx solution")


                # mode = mode[key]

                dispxyz = np.zeros((self.nall.numNd, 3))

                for mode_node in modes[key].nodes:
                    pos = node_pos[mode_node.nID]

                    dispxyz[pos] = [
                        mode_node.dexr,
                        mode_node.deyr,
                        mode_node.dezr
                    ]

                # inizialize FEM Displacements #
                # ============================ #
                dispxyz = dispxyz * np.sqrt(self.lfem)
                displ = np.linalg.norm(dispxyz, axis=1)

                self.pv_fem_skin[f'm{eig}_nd{nd}_Dixyz'] = dispxyz
                self.pv_fem_skin[f'm{eig}_nd{nd}_displ'] = displ

        if self.cplx_modes: 

            for eig in self.reqEig:
                for nd in range(info.ndmin, info.ndmax+1):
                    key = (nd, eig)

                    if key not in modes:
                        raise ValueError(f" requested eig mode {nd, eig} not found in ccx solution")

                    dispxyz = np.zeros((self.nall.numNd, 3))
                    
                    for mode_node in modes[key].nodes:
                        pos = node_pos[mode_node.nID]

                        # Complex displacement phasor
                        dx = mode_node.dexr + 1j * mode_node.dexi
                        dy = mode_node.deyr + 1j * mode_node.deyi
                        dz = mode_node.dezr + 1j * mode_node.dezi

                        # Magnitude of each component
                        mod_phx = np.abs(dx)
                        mod_phy = np.abs(dy)
                        mod_phz = np.abs(dz)

                        # Store phasor magnitude as displacement
                        dispxyz[pos] = [
                            mod_phx,
                            mod_phy,
                            mod_phz
                        ]

                    # inizialize FEM Displacements #
                    # ============================ #
                    dispxyz = dispxyz * np.sqrt(self.lfem)
                    displ = np.linalg.norm(dispxyz, axis=1)

                    self.pv_fem_skin[f'm{eig}_nd{nd}_Dixyz'] = dispxyz
                    self.pv_fem_skin[f'm{eig}_nd{nd}_displ'] = displ

def get_modes(self: FEMMesh, *, nd=None, eig=None) -> list[ModeSet]:

    for info in self.steps.values():
        if info.frequency:
            modes = info.modes
            break
    else:
        return []

    return [
        mode
        for (nd_i, eig_i), mode in modes.items()
        if (nd is None or nd_i == nd)
        and (eig is None or eig_i == eig)
    ]
    
def save_rpt(self: FEMMesh):

    load_modale = False

    for step, info in self.steps.items():
        if info.frequency and self.modale:
            nset = info.nset
            modes = info.modes
            load_modale = True
            break
    
    if not self.cplx_modes:
        ndmin, ndmax = 0, 0
    else:
        ndmin, ndmax = info.ndmin, info.ndmax

    if not load_modale:
        raise ValueError(f" cannot find any modal results in your solution file\n Bye!")

    DICT = self.pv_fem_skin_or.cells_dict
    ntri = 0

    for cell_type, arr in DICT.items():
        if arr.ndim != 2:
            continue

        if arr.shape[1] == 4 or arr.shape[1] == 8:          # quads -> 2 triangles
            ntri += 2 * arr.shape[0]

        elif arr.shape[1] == 3 or arr.shape[1] == 6:        # triangles -> 1 triangle
            ntri += arr.shape[0]

    with open("tmesh.txt", 'w') as tm:
        tm.write(f"{ntri}\n")

        for cell_type, cells in DICT.items():
            
            if cells.shape[1] == 4 or cells.shape[1] == 8:          # quads
                for nds in cells:
                    tm.write(f"{nds[0]+1} {nds[1]+1} {nds[3]+1}\n")
                    tm.write(f"{nds[1]+1} {nds[2]+1} {nds[3]+1}\n")
            elif cells.shape[1] == 3 or cells.shape[1] == 6:        # triangles, already good
                for nds in cells:
                    tm.write(f"{nds[0]+1} {nds[1]+1} {nds[2]+1}\n")
        tm.write("*\n")

        tm.write(f"{nset.numNd}\n")

        for node in nset.nodes:
            tm.write(f"{node.nID:d}  {node.x:.6e}  {node.y:.6e}  {node.z:.6e}\n")

    if not self.cplx_modes:
        
        for eig in self.reqEig:

            for nd in range(ndmin, ndmax+1):
                key = (nd, eig)

                if key not in modes:
                    raise ValueError(f" requested eig mode {nd, eig} not found in ccx solution")

                with open(f"mode_{eig:02d}_nd_{nd:02d}.rpt", 'w') as rpt:
                    rpt.write(f"Freq.={modes[key].freq:.4f}\n")
                    rpt.write(f"\n")
                    rpt.write(f"\n")

                    rpt.write(f"-Source ID--Entity ID--X Component---Y Component---Z Component--\n")
                    for node in modes[key].nodes:
                        rpt.write(f"    1        {node.nID:d}     {node.dexr:.6e}  {node.deyr:.6e}  {node.dezr:.6e}\n")

    if self.cplx_modes:
        
        for eig in self.reqEig:

            for nd in range(ndmin, ndmax+1):
                key = (nd, eig)

                if key not in modes:
                    raise ValueError(f" requested eig mode {nd, eig} not found in ccx solution")

                with open(f"mode_{eig:02d}_nd_{nd:02d}.rpt", 'w') as rpt:
                    rpt.write(f"Freq.={modes[key].freq:.4f}\n")
                    rpt.write(f"\n")
                    rpt.write(f"\n")

                    rpt.write(f"-Source ID--Entity ID--X Component---Y Component---Z Component--\n")
                    for node in modes[key].nodes:
                        rpt.write(f"    1        {node.nID:d}     {node.dexr:+15.6e}  {node.deyr:+15.6e}  {node.dezr:+15.6e}\n")
                        rpt.write(f"    2        {node.nID:d}     {node.dexi:+15.6e}  {node.deyi:+15.6e}  {node.dezi:+15.6e}\n")

def show_skin(self: FEMMesh, col="green"):

    FEM = self.pv_fem_skin.copy()

    pl = pv.Plotter()
    sargs = dict(vertical=False,title="Displ[m]", interactive=True)  # Simply make the bar interactive

    load_static = False
    load_modale = False

    for step, info in self.steps.items():
        if info.static and self.static:
            load_static = True
            break
        if info.frequency and self.modale:
            modes = info.modes
            load_modale = True
            break

    if load_static:

        pl.add_mesh(
            FEM,
            scalar_bar_args=sargs,
            ambient=0.7,
            opacity=0.9,
            line_width=1,
            color=col,
            show_edges=True,
            scalars="Displ"
        )

        pl.show_axes()
        pl.show()
        pl.close()

    if load_modale:

        if not self.cplx_modes:
            ndmin, ndmax = 0, 0
        else:
            ndmin, ndmax = info.ndmin, info.ndmax

        n_eig = len(self.reqEig)
        ncols = min(n_eig, 3)
        nrows = int(np.ceil(n_eig / ncols))

        plotter = pv.Plotter(
            shape=(nrows, ncols)
        )

        # Current ND must be mutable inside callbacks
        current_nd = [ndmin]

        # Keep references to actors
        actors = {}

        # --------------------------------------------------
        # Create subplots
        # --------------------------------------------------

        for i, eig in enumerate(self.reqEig):

            key = (ndmin, eig)

            if key not in modes:
                raise ValueError(
                    f"requested eig mode {eig}, ND {ndmin} "
                    f"not found in ccx solution"
                )

            row = i // ncols
            col = i % ncols

            plotter.subplot(row, col)

            actor = plotter.add_mesh(
                FEM,
                scalars=f"m{eig}_nd{ndmin}_displ",
                ambient=0.7,
                n_colors=24,
                opacity=1,
                line_width=1,
                show_edges=False,
                show_scalar_bar=False,
            )

            actors[eig] = actor

            plotter.add_text(
                f"Mode {eig}   ND = {ndmin}   "
                f"{modes[key].freq:.3f} Hz",
                name=f"text_{eig}",
                font_size=9
            )

        # --------------------------------------------------
        # Change ND
        # --------------------------------------------------

        def set_nd(nd):

            if nd < ndmin or nd > ndmax:
                return

            current_nd[0] = nd

            for i, eig in enumerate(self.reqEig):

                key = (nd, eig)

                if key not in modes:
                    continue

                scalar_name = f"m{eig}_nd{nd}_displ"

                # Select subplot
                row = i // ncols
                col = i % ncols
                plotter.subplot(row, col)

                # Change scalar array used by actor
                actors[eig].mapper.array_name = scalar_name

                # Update title
                plotter.add_text(
                    f"Mode {eig}   ND = {nd}   "
                    f"{modes[key].freq:.3f} Hz",
                    name=f"text_{eig}",
                    font_size=9
                )

            plotter.render()

        # --------------------------------------------------
        # Arrow callbacks
        # --------------------------------------------------

        def next_nd(state):

            if current_nd[0] < ndmax:
                set_nd(current_nd[0] + 1)

        def previous_nd(state):

            if current_nd[0] > ndmin:
                set_nd(current_nd[0] - 1)

        # --------------------------------------------------
        # Buttons
        # --------------------------------------------------

        if (ndmax - ndmin) > 0:
            plotter.add_checkbox_button_widget(
                previous_nd,
                value=False,
                position=(5, 10),
                size=30,
                border_size=3,
                color_on="green",
                color_off="green",
            )

            plotter.add_checkbox_button_widget(
                next_nd,
                value=False,
                position=(40, 10),
                size=30,
                border_size=3,
                color_on="green",
                color_off="green",
            )

        # plotter.show_axes()
        plotter.link_views()
        plotter.show()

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

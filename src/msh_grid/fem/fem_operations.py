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
        print("disp_set")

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

    pl = pv.Plotter()

    pl.add_mesh(
        SKIN,
        # scalar_bar_args=sargs,
        ambient=0.7,
        opacity=0.5,
        line_width=2,
        # color=col,
        show_edges=True,
        # scalars="Displ"
    )

    pl.show_axes()
    pl.show()
    pl.close()

    # check mesh integrity
    # --------------------
    self.report = SKIN.validate_mesh(exclude_fields=['unused_points'], report_body='fields')

    if not self.report.is_valid:
        msg ="Error in FEM Mesh \n"
        print(msg,self.report)

        return False

    self.pv_fem_skin    = SKIN.copy()
    self.pv_fem_skin_or = SKIN.copy()

    self.pv_fem_skin.points*= self.lfem
    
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
    
    # # load dim displacements
    # # ----------------------
    # dispxyz = np.array([[nd.dexx, nd.deyy, nd.dezz] for nd in self.nall.nodes])
    # displ = np.sqrt(dispxyz[:, 0]**2 + dispxyz[:, 1]**2 + dispxyz[:, 2]**2)

    # # inizialize FEM Displacements #
    # # ============================ #
    # self.pv_fem_skin['Dixyz']  = dispxyz
    # self.pv_fem_skin['Dixyz'] *= self.lfem

    # self.pv_fem_skin["Displ"]  = displ
    # self.pv_fem_skin["Displ"] *= self.lfem

    # self.pv_fem_skin_or['Dixyz']  = dispxyz
    # self.pv_fem_skin_or["Displ"]  = displ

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
        
def get_rpt(self: FEMMesh):

    cells = self.pv_fem_skin_or.cells_dict
    with open("tmesh.txt", 'w') as tm:
        tm.write(f"{len(cells)*2}\n")
        
        for cell in cells:
            tm.write(f"{int(cell[1]+1)} {int(cell[2]+1)} {int(cell[4]+1)}\n")
            tm.write(f"{int(cell[2]+1)} {int(cell[3]+1)} {int(cell[4]+1)}\n")
        tm.write("*\n")

        tm.write(f"{self.ndisp.numNd}\n")

        for node in self.ndisp.nodes:
            tm.write(f"{node.nID:d}  {node.x:.6e}  {node.y:.6e}  {node.z:.6e}\n")
    
    Freq=100
    with open(f"mode_{1}.rpt", 'w') as rpt:
        rpt.write(f"Freq.={Freq:.4f}\n")
        rpt.write(f"\n")
        rpt.write(f"\n")
        rpt.write(f"-Source ID--Entity ID--X Component---Y Component---Z Component--\n")
        for node in self.ndisp.nodes:
            rpt.write(f"    1        {node.nID:d}     {node.dexx:.6e}  {node.deyy:.6e}  {node.dezz:.6e}\n")


def show_skin(self: FEMMesh, col="green"):

    FEM = self.pv_fem_skin.copy()

    pl = pv.Plotter()
    sargs = dict(vertical=False,title="Displ[m]", interactive=True)  # Simply make the bar interactive

    pl.add_mesh(
        FEM,
        scalar_bar_args=sargs,
        ambient=0.7,
        opacity=0.5,
        line_width=2,
        color=col,
        show_edges=True,
        scalars="Displ"
    )

    pl.show_axes()
    pl.show()
    pl.close()
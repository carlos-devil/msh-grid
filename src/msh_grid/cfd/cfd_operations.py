from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cfd_class import CFDMesh

import os
import numpy as np
import pyvista as pv

def get_skin(self: CFDMesh):
    """Extracts structured blade surfaces (H-type or O-type) into skin coordinates."""

    # extract CFD blade skin
    # ----------------------
    if (self.igrid==1):  # --> H-type 
        i1 = 0
        i  = 0
        j1 = self.nyp -1
        j  = 0

    if (self.igrid==2):  # --> O-type
        i1 = 1 + self.n2 -1
        i  = 1 + self.n1 -1 
        j1 = self.nyp -1
        j  = self.nyp -1

    if (self.igrid==1): self.lmax = self.nss + self.nps + 1  
    if (self.igrid==2): self.lmax = self.nxp  

    self.nzp = int(self.nzp)

    self.xbl = np.zeros((self.lmax, self.nzp))
    self.ybl = np.zeros((self.lmax, self.nzp))
    self.zbl = np.zeros((self.lmax, self.nzp))

    k = int(1 + (self.nzp-1)//2)
    k -= 1

    if self.igrid==1:
        sqrad =  self.y[i, j, k]**2 + self.z[i, j, k]**2
        cosr  = (self.y[i1, j1, k]*self.y[i, j, k] + self.z[i1, j1, k]*self.z[i, j, k])/sqrad
        sinr  = (self.z[i1, j1, k]*self.y[i, j, k] - self.y[i1, j1, k]*self.z[i, j, k])/sqrad

    if (self.igrid==1):
        ilowb = 1
        for k in range(0, self.nzp):

            # blade upper side (nss points)
            # -----------------------------
            for l in range(1, self.nss+1):
                i = self.n1 + self.nss + 2 - l -1
                j = 0

                if ilowb == 1:
                    self.xbl[l-1, k] = self.x[i, j, k]
                    self.ybl[l-1, k] = self.y[i, j, k]
                    self.zbl[l-1, k] = self.z[i, j, k]
                else:
                    self.xbl[l-1, k] = self.x[i, j, k]
                    ytemp     = self.y[i, j, k]
                    ztemp     = self.z[i, j, k]
                    self.ybl[l-1, k] = ytemp*cosr - ztemp*sinr
                    self.zbl[l-1, k] = ytemp*sinr + ztemp*cosr

            # blade lower side (nps points)
            # -----------------------------
            for l in range(self.nss+1, self.lmax):
                i = self.n2 + l - self.nss -1
                j = self.nyp-1

                if ilowb == 1:
                    self.xbl[l-1, k] = self.x[i, j, k]
                    ytemp   = self.y[i, j, k]
                    ztemp   = self.z[i, j, k]
                    self.ybl[l-1, k] = ytemp*cosr + ztemp*sinr
                    self.zbl[l-1, k] = -ytemp*sinr + ztemp*cosr
                else:
                    self.xbl[l-1, k] = self.x[i, j, k]
                    self.ybl[l-1, k] = self.y[i, j, k]
                    self.zbl[l-1, k] = self.z[i, j, k]

            self.xbl[self.lmax-1, k] = self.xbl[0, k]
            self.ybl[self.lmax-1, k] = self.ybl[0, k]
            self.zbl[self.lmax-1, k] = self.zbl[0, k]

    if (self.igrid==2):

        for k in range(0, self.nzp):
            for l in range(1, self.lmax+1):
                i = l - 1
                j = 1 -1

                self.xbl[l-1,k] = self.x[i,j,k] 
                self.ybl[l-1,k] = self.y[i,j,k]
                self.zbl[l-1,k] = self.z[i,j,k]

    kh = self.khub
    kt = self.nzp - self.ktip

    self.xsk = self.xbl[:, kh:kt]
    self.ysk = self.ybl[:, kh:kt]
    self.zsk = self.zbl[:, kh:kt]

    self.zdim = kt-kh

    print(" -> save dim CFD skin to CFD_blade_skin.csv")

    fmt = '%1.6e', '%1.6e', '%1.6e'
    skin = np.c_[self.xsk.flatten(order='F'), 
                    self.ysk.flatten(order='F'), 
                    self.zsk.flatten(order='F')] * self.lscal
    
    np.savetxt(os.path.join(self.fpath, 'CFD_blade_skin.csv'), skin, fmt=fmt, delimiter=' , ')

    self.pv_cfd_skin = pv.StructuredGrid()
    xsk = self.xsk.flatten(order='F')
    ysk = self.ysk.flatten(order='F')
    zsk = self.zsk.flatten(order='F')

    self.pv_cfd_skin.points = np.c_[xsk, ysk, zsk] * self.lscal
    self.pv_cfd_skin.dimensions = (self.lmax, 1, self.zdim)

def cfd_skin_edges(self: CFDMesh):
    """Extracts boundary perimeter curves along hub, tip, and suction/pressure edges."""

    # ---------------------------------
    # blade skin perimeter extraction
    # ---------------------------------

    kh = self.khub
    kt = self.nzp - self.ktip

    xsk = self.xbl[:, kh:kt]
    ysk = self.ybl[:, kh:kt]
    zsk = self.zbl[:, kh:kt]

    # ---------------------------------
    # perimeter curves
    # ---------------------------------
    perim_root = np.column_stack((
        xsk[:, 0],
        ysk[:, 0],
        zsk[:, 0]
    ))

    perim_tip = np.column_stack((
        xsk[:, -1],
        ysk[:, -1],
        zsk[:, -1]
    ))

    if  self.igrid == 1:
        rng = self.nss
    elif self.igrid == 2:
        rng = self.nxp//2

    perim_side1 = np.column_stack((
        xsk[rng, :],
        ysk[rng, :],
        zsk[rng, :]
    ))

    perim_side2 = np.column_stack((
        xsk[-1, :],
        ysk[-1, :],
        zsk[-1, :]
    ))

    # ---------------------------------
    # stack all perimeter points
    # ---------------------------------

    perim_pts = np.vstack([
        perim_root,
        perim_tip,
        perim_side1,
        perim_side2
    ])

    # optional: remove duplicate points
    # ---------------------------------
    self.perim_pts = np.unique(perim_pts, axis=0)

    # ---------------------------------
    # create PyVista point cloud
    # ---------------------------------
    perim_mesh = pv.PolyData(perim_pts)
    perim_mesh.points *= self.lscal

    # store
    # -----
    self.pv_cfd_skin_pr = perim_mesh
        
def show_skin(self: CFDMesh, nblocks, step, col):

    if nblocks < 1 and nblocks != -1:
        raise ValueError("nblocks must be >= 1")

    if step < 1:
        raise ValueError("step must be >= 1")
    
    if nblocks == -1:
        nblocks = self.nblade

    CFD = pv.StructuredGrid()
    xsk = self.xsk.flatten(order='F')
    ysk = self.ysk.flatten(order='F')
    zsk = self.zsk.flatten(order='F')

    CFD.points = np.c_[xsk, ysk, zsk]
    CFD.dimensions = (self.lmax, 1, self.zdim)
    
    CFD.cell_data["Press"] = self.pl.flatten(order="F") * self.pref
    # MultiBlock container
    # --------------------
    blocks = pv.MultiBlock()
    apitch = 360.0 / self.nblade

    for i in range(nblocks):
        block = CFD_vis = CFD[::step, ::step, ::step].copy()
        block.rotate_x(i * apitch, inplace=True)
        blocks.append(block)
    
    p = pv.Plotter()
    for block in blocks:
        p.add_mesh(
            block,
            scalars="Press",
            preference="cell",
            show_edges=False,
            ambient=0.7,
        )

    p.show_axes()
    p.show()
    p.close()

def show_m3d(self: CFDMesh, nblocks=1, step=1, col="green"):

    if nblocks < 1 and nblocks != -1:
        raise ValueError("nblocks must be >= 1")

    if step < 1:
        raise ValueError("step must be >= 1")
    
    if nblocks == -1:
        nblocks = self.nblade

    CFD = pv.StructuredGrid()
    
    x = self.x.flatten(order='F')
    y = self.y.flatten(order='F')
    z = self.z.flatten(order='F')

    CFD.points = np.c_[x, y, z]
    CFD.dimensions = (self.nxp, self.nyp, self.nzp)

    # MultiBlock container
    # --------------------
    blocks = pv.MultiBlock()
    apitch = 360.0 / self.nblade
    
    CFD_vis = CFD[::step, ::step, ::step]

    for i in range(nblocks):
        block = CFD_vis.copy()
        block.rotate_x(i * apitch, inplace=True)
        blocks[f"block_{i}"] = block

        # blocks.append(block)
        # surface = block.extract_surface()
        # blocks.append(surface)

    pl = pv.Plotter()

    pl.add_mesh(
        blocks,
        ambient=0.7,
        opacity=0.5,
        line_width=2,
        color=col,
        show_edges=True,
        # lighting=False,
    )

    pl.show_axes()
    pl.show()
    pl.close()
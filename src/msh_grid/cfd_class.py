import os
import numpy as np
from  scipy.io import FortranFile

from dataclasses import dataclass, field
from numpy.typing import NDArray
from pathlib import Path

import pyvista as pv
from pyvista import UnstructuredGrid, StructuredGrid,  CellType
            
@dataclass(frozen=False, slots=True)
class CFDMesh:
    
    # default working Dir
    # -------------------
    work_dir: Path
    
    rrow  : int = 1
    nrow  : int | None = None
    iinlet: int | None = None
    ioutle: int | None = None
    
    khub  : int | None = None
    ktip  : int | None = None

    scal: float | None = None
    lref: float | None = None

    ga    : float | None = None
    iturb : int   | None = None
    nblade: int   | None = None
    nvane : int   | None = None 
    nsect : float | None = None

    # Grid dimensions and metadata
    # ----------------------------
    igrid: int | None = None

    nxp: int | None = None
    nyp: int | None = None
    nzp: int | None = None

    nss: int | None = None
    nps: int | None = None

    n1: int | None = None
    n2: int | None = None
    n3: int | None = None
    n4: int | None = None

    lmax: int | None = None
    zdim: int | None = None

    iklam: int | None = None
    igart: int | None = None

    # Full 3D grid coordinates
    # ========================
    
    # Undeformed mesh position
    # ------------------------
    xo: NDArray[np.float64] | None = None
    yo: NDArray[np.float64] | None = None
    zo: NDArray[np.float64] | None = None
    
    # Actual mesh position
    # --------------------
    x: NDArray[np.float64] | None = None
    y: NDArray[np.float64] | None = None
    z: NDArray[np.float64] | None = None

    # Absolute mesh displacments
    # --------------------------
    dexx: NDArray[np.float64] | None = None
    deyy: NDArray[np.float64] | None = None
    dezz: NDArray[np.float64] | None = None

    udata: NDArray[np.float64] | None = None 
    p    : NDArray[np.float64] | None = None
    pl   : NDArray[np.float64] | None = None
    # ========================  

    # structured blade coords
    # -----------------------
    xbl: NDArray[np.float64] | None = None
    ybl: NDArray[np.float64] | None = None
    zbl: NDArray[np.float64] | None = None

    # Blade skin coordinates
    # ----------------------
    xsk: NDArray[np.float64] | None = None
    ysk: NDArray[np.float64] | None = None
    zsk: NDArray[np.float64] | None = None
    
    # Abosulte blade skin displacments
    # --------------------------------
    dxsk: NDArray[np.float64] | None = None
    dysk: NDArray[np.float64] | None = None
    dzsk: NDArray[np.float64] | None = None

    vnormx: NDArray[np.float64] | None = None
    vnormy: NDArray[np.float64] | None = None
    vnormz: NDArray[np.float64] | None = None

    perim_pts: NDArray[np.float64] | None = None

    def file(self, name: str) -> Path:
        return self.work_dir / name

    @property
    def file_m3d(self) -> Path:
        return self.file("m3d.01")

    @property
    def file_batc(self) -> Path:
        return self.file("batchms")

    @property
    def batchms_r(self) -> Path:
        return self.file("batchms.restart")
    
    @property
    def batchms_p(self) -> Path:
        return self.file("batchms.par")
    
    @property
    def file_udat(self) -> Path:
        return self.file("u.dat")
    
    # define wrapper functions
    # ------------------------
    def build(self):

        self.readBatchms()
        self.rmesh()
        self.cfd_skin()
        self.readu()
        
    # -------------------------
    # FILE READING
    # -------------------------
    def readBatchms(self):
        """Read batchms simulation parameters."""

        if not self.file_batc.exists():
            raise FileNotFoundError

        with open(self.file_batc, 'r') as bFile:
            dataB = bFile.readlines()
        bFile.close()

        line = dataB[1]
        self.iinlet, self.nrow, self.ioutle, fuf = line.split()
        self.nrow = int(self.nrow)
        line = dataB[29]
        fuf , fuf, fuf, fuf, fuf, fuf, fuf, iturb, fuf, fuf = line.split()
        self.iturb = int(iturb)

        line = dataB[35]
        ga , fuf = line.split()
        self.ga = float(ga)

        for n in range(self.nrow):
            line = dataB[42 + self.nrow - 1 + n]
            scale , nblade, fuf, fuf, fuf, nvane, fuf, fuf = line.split()

            if n == self.rrow - 1:

                self.scal   = float(scale)
                self.nblade = int(nblade)
                self.nvane  = int(nvane)
                break

        self.nsect = self.nblade/self.nvane
        for n in range(self.nrow):
            line = dataB[44 + 2*self.nrow - 2 + n]
            fuf, fuf, fuf, fuf, khub, ktip, fuf, fuf, fuf, fuf, fuf = line.split()
            
            if n == self.rrow - 1:

                self.khub = int(khub)
                self.ktip = int(ktip)
                break
            
        inc = 0
        if self.nrow>1: inc = 3*self.nrow
        line = dataB[52 + inc]
        iklam, fuf, fuf, fuf, fuf, fuf, fuf, fuf, fuf, fuf, fuf, fuf  = line.split()
        self.iklam = int(iklam)

        line = dataB[54 + inc]
        igart , fuf, fuf = line.split()
        self.igart = int(igart)

    def writBatchms_restart(self):
    # ===================== #
        """Generates a restart file batchms.restart with iread/iwrite flags set."""
        if not self.file_batc.exists():
            raise FileNotFoundError(f'Cannot find source batchms file at: "{self.file_batc}"')

        with open(self.file_batc, 'r') as bFile:
            dataB = bFile.readlines()
        bFile.close()

        # update nstep value
        # ------------------
        parts = dataB[7].split()
        parts[0] = str(self.nstep)
        dataB[7] = "  " + "     ".join(parts) + "\n"
        
        # set iread = 1
        # -------------
        dataB[9] = "  1 \n"
        
        # set iwrite = 1
        # --------------
        dataB[11] = "  1 \n"

        with open(self.file_batr, 'w') as bFile:
            bFile.writelines(dataB)

    def write_par(self):
    # ===================== #
        """Generates the parallel runtime specification file batchms.par."""
        # prepare batchms.par
        # -------------------
        with open(self.file_batp, 'w') as bpar:
            bpar.write(" -*-impibnd-*-impitask-*-\n")
            bpar.write("       1          0      \n")
            bpar.write(" -*-num_threads1 -*-num_threads2 -*- (DIST_OMP, DIST_OMP_NEST)\n")
            newLine = "         1            {:d}\n".format(self.omp2)
            bpar.write(newLine)

    def rmesh(self):
    # ===================== #
        """Reads binary Fortran CFD grid coordinates."""
        
        if not self.file_m3d.exists():
            raise FileNotFoundError(f'Cannot find binary mesh file at: "{self.file_m3d}"')

        f = FortranFile(self.file_m3d, 'r')
        self.igrid, self.nxp, self.nyp, self.nzp, self.nss, self.nps, self.n1, self.n2, self.n3, self.n4 = f.read_ints(np.int32)
        size = self.nxp*self.nyp*self.nzp
        data = f.read_record(dtype=np.float32)

        coords = data.reshape((size, 3))
        x_flat = coords[:, 0] #* self.lscal
        y_flat = coords[:, 1] #* self.lscal
        z_flat = coords[:, 2] #* self.lscal

        self.x = x_flat.reshape((self.nxp, self.nyp, self.nzp), order = 'F')
        self.y = y_flat.reshape((self.nxp, self.nyp, self.nzp), order = 'F')
        self.z = z_flat.reshape((self.nxp, self.nyp, self.nzp), order = 'F')

    def wmeshxyz(self):
        """Exports original and rotated grid slices to binary Plot3D/XYZ file."""
        
        xyz = os.path.join(self.fpath, "orig", 'm3d.xyz')
        
        x_flat = self.x.flatten(order='F').astype(np.float32)
        y_flat = self.y.flatten(order='F').astype(np.float32)
        z_flat = self.z.flatten(order='F').astype(np.float32)

        theta = -2*np.pi/self.nsect
        x_flat_rot =  x_flat
        y_flat_rot = (y_flat * np.cos(theta) - z_flat * np.sin(theta)).astype(np.float32)
        z_flat_rot = (y_flat * np.sin(theta) + z_flat * np.cos(theta)).astype(np.float32)

        with open(xyz, 'wb') as f:
        
            np.array([2], dtype=np.int32).tofile(f)

            np.array([self.nxp, self.nyp, self.nzp], dtype=np.int32).tofile(f)
            np.array([self.nxp, self.nyp, self.nzp], dtype=np.int32).tofile(f)

            x_flat.tofile(f)
            y_flat.tofile(f)
            z_flat.tofile(f)

            x_flat_rot.tofile(f)
            y_flat_rot.tofile(f)
            z_flat_rot.tofile(f)

    def cfd_skin(self):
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

    def cfd_skin_edges(self):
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

        # perim_mesh = pv.PolyData(perim_pts)
        # perim_mesh.points *= cfd.lscal

        # store
        # cpl.pv_cfd_skin_pr = perim_mesh

    def readu(self):
        """Reads steady solution state variables from u.dat."""

        neq=5
        if self.iturb==5 or self.iturb==6: neq=6
        if self.iturb>7: neq=7
        if self.iklam==1: neq=neq+1
        if self.igart==1: neq=neq+2

        if not self.file_udat.exists():
            raise FileNotFoundError(f'Cannot find solution file at: "{self.file_udat}"')

        record_dtype = np.dtype([
            ('start_marker', np.int32),           # Hidden Fortran size marker
            ('u_data',       np.float32, (neq,)), # The 'neq' variables you actually want
            ('extra_data',   np.float32, (2,)),   # The neq+1 and neq+2 variables you want to ignore
            ('end_marker',   np.int32)            # Hidden Fortran size marker
        ])

        with open(self.file_udat, 'rb') as f:

            for n in range(self.nrow):

                dim_i = self.nxp + 1
                dim_j = self.nyp + 1
                dim_k = self.nzp + 1

                total_records = dim_i * dim_j * dim_k
                raw_data = np.fromfile(f, dtype=record_dtype, count=total_records)

                if n == self.rrow - 1:
                    self.udata = raw_data['extra_data'].reshape((dim_i, dim_j, dim_k, 2))
                    self.p     = self.udata[..., 0]
                    break
                
    def extract_cfd_blpre(self):
        """Averages mesh cell interface pressures across blade surfaces."""

        if (self.igrid==1): self.lmax = self.nss + self.nps + 1  
        if (self.igrid==2): self.lmax = self.nxp

        self.pl = np.zeros((self.lmax-1, self.nzp-1))

        if self.igrid == 1:

    # c     H-type grid
    # c     -----------

    # c     main indices
    # c     ////////////

            nss  = self.nss
            nps  = self.nps
            nin  = self.n1
            ninu = self.n2

            ib = ninu+1
            ic = nin+1
            id = ib + nps
            ie = ic + nss

            for k in range(self.nzp-1):
                for i in range(ic, ie+1):
    # c         lower side
    # c         ==========
                    l = ic + nss - i
                    self.pl[l, k] =.5*(self.p[i-1,0,k]+self.p[i-1,1,k])

    # c         upper side
    # c         ==========
                for i in range(ib, id+1):
                    l = (i - ib) + nss -1
                    self.pl[l,k] =.5*(self.p[i-1,self.nyp,k]+self.p[i-1,self.nyp-1,k])

        if self.igrid == 2:

    # c     O-type grid
    # c     -----------
            for k in range(self.nzp):
                for i in range(1, self.nxp):
                    l = i + 1
                    self.pl[l-1,k] =.5*(self.p[i,0,k]+self.p[i,1,k])

        # store blade press in cfd class
        # ------------------------------
        kh = self.khub
        kt = self.nzp - self.ktip
        self.pl = self.pl[:, kh:kt-1]

    def show_skin(self, nblocks=1, step=1, col="green"):

        if nblocks < 1 and nblocks != -1:
            raise ValueError("nblocks must be >= 1")

        if step < 1:
            raise ValueError("step must be >= 1")
        
        if nblocks == -1:
            nblocks = self.nblade

        CFD = StructuredGrid()
        xsk = self.xsk.flatten(order='F')
        ysk = self.ysk.flatten(order='F')
        zsk = self.zsk.flatten(order='F')
    
        CFD.points = np.c_[xsk, ysk, zsk]
        CFD.dimensions = (self.lmax, 1, self.zdim)

        # MultiBlock container
        # --------------------
        blocks = pv.MultiBlock()
        apitch = 360.0 / self.nblade

        CFD_vis = CFD[::step, ::step, ::step]

        for i in range(nblocks):
            block = CFD_vis.copy()
            block.rotate_x(i * apitch, inplace=True)
            blocks.append(block)
    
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

    def show_m3d(self, nblocks=1, step=1, col="green"):

        if nblocks < 1 and nblocks != -1:
            raise ValueError("nblocks must be >= 1")

        if step < 1:
            raise ValueError("step must be >= 1")
        
        if nblocks == -1:
            nblocks = self.nblade

        CFD = StructuredGrid()
        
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
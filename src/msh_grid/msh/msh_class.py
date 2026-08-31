from fem.fem_class import FEMMesh
from cfd.cfd_class import CFDMesh

from . import msh_operations

from pathlib import Path


class SimModel:

    def __init__(self, spath=None, fpath=None):

        self.spath = Path(spath) if spath else Path()
        self.fpath = Path(fpath) if fpath else Path()

        self.cgx: str = "usr/bin/cgx"
        self.skip_dataout = False
        self.skip_batchms = False
        self.skip_udat = False

        self.pref = 1
        self.lref = 1
        self.rrow = 1

        self.fem: FEMMesh | None = None
        self.cfd: CFDMesh | None = None

        # Align Algorithm Parameters
        # --------------------------
        self.maxLm: int = 100
        self.maxIt: int = 999
        self.maxMd: float = 1E-9

        self.matrix: None = None 

    def load_fem(self, filename):

        self.fem = FEMMesh(Path(self.spath), filename)
        self.fem.cgx = self.cgx
        self.fem.build()

        return self.fem

    def load_cfd(self):

        self.cfd = CFDMesh(Path(self.fpath))
        if self.skip_dataout: self.cfd.skip_dataout = True
        if self.skip_batchms: self.cfd.skip_batchms = True
        if self.skip_udat   : self.cfd.skip_udat    = True
        self.cfd.pref = self.pref
        self.cfd.lref = self.lref
        self.cfd.rrow = self.rrow
        self.cfd.build()

        return self.cfd

    # Operations exposed as API
    # -------------------------
    def align(self, inverse=False):
        """By default align FEM skin over CFD one. Use inverse=True for opposite alignment"""
        return msh_operations.align(self, inverse)

    def align_2(self, inverse=False):
        """By default align FEM skin over CFD one. Use inverse=True for opposite alignment"""
        return msh_operations.align_2(self, inverse)

    def align_3(self, inverse=False):
        """By default align FEM skin over CFD one. Use inverse=True for opposite alignment"""
        return msh_operations.align_3(self, inverse)

    def align_old(self, inverse=False):
        """By default align FEM skin over CFD one. Use inverse=True for opposite alignment"""
        return msh_operations.align_old(self, inverse)
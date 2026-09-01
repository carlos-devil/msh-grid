from ..fem.fem_class import FEMMesh
from ..cfd.cfd_class import CFDMesh

from . import msh_operations
from . import map_operations

from dataclasses import dataclass, field
from typing import List, Dict, Tuple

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
        
        self.lfem: float = 1.0
        self.reqEig: List[str] = field(default_factory=list)

        self.fem: FEMMesh | None = None
        self.cfd: CFDMesh | None = None

        self.static: bool = False
        self.modale: bool = False

        # Align Algorithm Parameters
        # --------------------------
        self.maxLm: int = 100
        self.maxIt: int = 999
        self.maxMd: float = 1E-9

        self.matrix: None = None 

        # fortMap transfer Params
        # -----------------------
        self.nn_map_sf: int  = 10
        self.p_sf     : float= 0.0
        self.checks_sf: int  = 1024
        
    def load_fem(self, filename):

        self.fem = FEMMesh(Path(self.spath), filename)
        self.fem.lfem = self.lfem
        
        self.fem.static = self.static
        self.fem.modale = self.modale

        self.fem.reqEig = self.reqEig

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

    def _solid_to_fluid(self):
        """After Align transfer solid skin nodal data to CFD skin"""
        return msh_operations.solid_to_fluid(self)

    def _compute_transfer(self, cs=2):
        """After Align transfer solid skin nodal data to CFD skin"""
        return msh_operations.compute_Transfer(self, cs)
    
    def transfer_displ(self):
        self._solid_to_fluid()
        self._compute_transfer(cs=2)
    
    
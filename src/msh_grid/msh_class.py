from fem_class import FEMMesh
from cfd_class import CFDMesh

from pathlib import Path

class Mesh:

    def __init__(self):
        self.fem = None
        self.cfd = None
        
        self.spath: Path = Path()
        self.fpath: Path = Path()
    
    def load_fem(self, filename):

        self.fem = FEMMesh(Path(self.spath), filename)
        self.fem.build()

        return self.fem

    def load_cfd(self):

        self.cfd = CFDMesh(Path(self.fpath))
        self.cfd.build()

        return self.cfd
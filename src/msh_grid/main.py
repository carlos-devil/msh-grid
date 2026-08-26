from msh_class import Mesh

mesh = Mesh()
mesh.spath = "/home/fscarlo/run/solid/orig"
mesh.fpath = "/home/fscarlo/run/fluid/orig"

mesh.load_fem("blisk-single")
mesh.fem.show_ccx()

mesh.load_cfd()
mesh.cfd.show_m3d(-1, 2, col="red")
mesh.cfd.show_skin(-1)
# mesh.align()
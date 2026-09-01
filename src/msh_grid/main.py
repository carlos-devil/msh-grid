from msh_grid import SimModel

# model = Mesh()

# model.fem.read("structure.inp")
# model.fem.read_solution("structure.frd")

# model.cfd.read("fluid.msh")
# model.cfd.read_solution("fluid.case")

model = SimModel()
# model.spath = "/home/fscarlo/Devil/2mapPy-260708/testCatana/solid/orig"
# model.fpath = "/home/fscarlo/Devil/2mapPy-260708/testCatana/fluid/orig"

model.spath = "/home/fscarlo/CATANAfan_CCXUniFiModel_N080_bladeOnly"
model.fpath = "/home/fscarlo/run/fluid/orig"

model.cgx =  "/home/fscarlo/bin/cgx_2.20"

model.skip_dataout = False
model.skip_batchms = False
model.skip_udat    = False

model.modale = True
model.lfem = 0.001
model.reqEig = [1,2,3]


# model.lref = 0.069486
# model.pref = 101325
# model.rrow = 2

model.load_fem("BladeNew")
# model.load_cfd()

# model.fem.show_ccx()
model.fem.show_skin()
# model.align(inverse=False)

model.transfer_displ()
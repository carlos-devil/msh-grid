from __future__ import annotations

import os
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .msh_class import SimModel

def nn_mapping(self: SimModel, mdata, cs):

    # retireve connenctivity file from fortMap
    # ----------------------------------------
    if cs == 1: filenn = os.path.join(self.spath, 'fs_nn.dat')
    if cs == 2: filenn = os.path.join(self.fpath, 'sf_nn.dat')

    if cs == 1: filedd = os.path.join(self.spath, 'fs_dd.dat')
    if cs == 2: filedd = os.path.join(self.fpath, 'sf_dd.dat')

    with open(filenn, 'rb') as f:

        header_dtype = np.dtype([
            ('pad_start', np.int32), 
            ('ntest' , np.int32),
            ('ndata' , np.int32),
            ('nn_map', np.int32),
            ('p'     , np.float32),
            ('pad_end', np.int32)
        ])

        header = np.fromfile(f, dtype=header_dtype, count=1)[0]

        ntest = header['ntest']
        ndata = header['ndata']
        nn_map = header['nn_map']
        p      = header['p'     ]

        record_dtype = np.dtype([
            ('pad_start', np.int32),
            ('data', np.int32, (nn_map,)),  
            ('pad_end', np.int32)
        ])

        records = np.fromfile(f, dtype=record_dtype, count=ntest)

    nidx = records['data'].T
    nidx -= 1

    # read node distances from *_dd.dat
    # ---------------------------------
    with open(filedd, 'rb') as f:
        
        record_dtype = np.dtype([
            ('pad_start', np.int32),
            ('data', np.float32, (nn_map,)),
            ('pad_end', np.int32)
        ])
        
        records = np.fromfile(f, dtype=record_dtype, count=ntest)
    
    ndist = records['data'].T

    mdata = mdata
    mtest = np.zeros((ntest,3))

    if cs == 1:
        weights = 1.0 / (ndist ** p)
        mapped_data = mdata[nidx]
        mtest = np.sum(weights * mapped_data, axis=0) / np.sum(weights, axis=0)

    if cs == 2:
        weights = 1.0 / (ndist ** p)
        mapped_data = mdata[nidx]
        weights_expanded = weights[:, :, np.newaxis]
        sum_w = np.sum(weights, axis=0)[:, np.newaxis] # shape: (ntest, 1)
        mtest = np.sum(weights_expanded * mapped_data, axis=0) / sum_w
    
    return mtest
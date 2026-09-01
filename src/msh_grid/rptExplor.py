# -*- coding: utf-8 -*-
"""
                =============
                = rptExplor =
                =============
 
 Tool for flutter screening computations
 ---------------------------------------
  
 Carlo Vecchietti
 ------------------  
 carlo.vecchietti@unifi.it
 Department of Energy Engineering
 University of Florence
 Via S.Marta, 3 Florence ITALY 50139
"""
# script version
# --------------
ver='260225'

# module to be loaded
import os 
import sys
import time
import numpy as np
from pyvista import UnstructuredGrid, Plotter, CellType, Arrow

# Function to determine where the data starts
def find_data_start(filename):
    with open(filename, 'r') as file:
        for i, line in enumerate(file):
            # Try to split the line and check if it has the expected number of columns
            parts = line.split()
            if len(parts) > 3:  # Assuming data lines have more than 3 columns
                return i

def find_data_cell(filename):
    with open(filename, 'r') as file:
        Found = False
        for i, line in enumerate(file):
            # Try to split the line and check if it has the expected number of columns
            parts = line.split()
            if len(parts) == 3 and Found == False:  # Assuming data lines have 3 columns
                data_start = i
                Found = True
            elif len(parts) != 3 and Found == True:
                data_end = i - 1
                break
            
    return  data_start, data_end

# Function to determine where the mdisp starts

def find_mdisp_start(filename):
    with open(filename, 'r') as file:
        for i, line in enumerate(file):
            # Try to split the line and check if it has the expected number of columns
            parts = line.split()
            if len(parts) > 4 and any(part.isdigit() for part in parts):  # Assuming data lines have more than 3 columns
                return i
            
# ================================================================ #

def fill_el(cloud, el_conn, lfems):

    eltot = el_conn.shape[0]
    nconn = el_conn.shape[1]
    elements = np.zeros((eltot, 11, nconn + 2))

    for e in range (0, eltot):

        # Store ID of elements
        elements[e, 10, 1] = e

        for nn in range (0, nconn):

            # Retrieve index of connectivity nodes
            nd_conn = np.where(cloud[:,0] == el_conn[e,nn])[0].item()
            # Store ID of connectivity nodes
            elements[e, 4, nn+2] = int(cloud[nd_conn,0])
            # Store coords of connectivity nodes
            elements[e, 1, nn+2] = float(cloud[nd_conn,1]) * lfems
            elements[e, 2, nn+2] = float(cloud[nd_conn,2]) * lfems
            elements[e, 3, nn+2] = float(cloud[nd_conn,3]) * lfems
            
            # Formula to calculate element centroid 
            elements[e,1,1] += float(cloud[nd_conn,1]) * lfems 
            elements[e,2,1] += float(cloud[nd_conn,2]) * lfems 
            elements[e,3,1] += float(cloud[nd_conn,3]) * lfems 

        elements[e,1,1] = elements[e,1,1]/3
        elements[e,2,1] = elements[e,2,1]/3
        elements[e,3,1] = elements[e,3,1]/3

    return elements
    
    # --> function to check if a varible is a float <--
# ----------------------------------------------------
def isFlo(num):
    try:
        float(num)
        return True
    except ValueError:
        return False
    
def pyvista(inputDict, nodes, el_conn, modeFreq, xaxes, yaxes, zaxes, request):

    # prepare node cloud and element connectivity #
    # =========================================== #
    # extract node cloud position #
    # =========================== #

    x_or = nodes[1:, xaxes, 1]
    y_or = nodes[1:, yaxes, 1]
    z_or = nodes[1:, zaxes, 1]
    cloud = np.column_stack((nodes[1:, 10, 1], x_or, y_or, z_or))

    nnode = np.full((len(el_conn)), 3)
    id_to_index = {int(cloud[i, 0]): i for i in range(cloud.shape[0])}

    frst = el_conn[:,0].astype(int); fr_indices = [id_to_index[n] for n in frst]
    scnd = el_conn[:,1].astype(int); sc_indices = [id_to_index[n] for n in scnd]
    thrd = el_conn[:,2].astype(int); th_indices = [id_to_index[n] for n in thrd]

    cells = np.column_stack((nnode, fr_indices, sc_indices, th_indices))     
    celltypes = np.full(len(el_conn), fill_value=CellType.TRIANGLE)
    # =========================================== #
    
    # create grid pyvista object #
    # Create and plot the unstructured grid
    # ========================== #
    
    grid = UnstructuredGrid(cells, celltypes, cloud[:,1:4])
    gridGIF = UnstructuredGrid(cells, celltypes, cloud[:,1:4])
    # ================================ #
    # request = 'Quick'
    if request == 'Quick':
        
        def my_plane_func(normal, origin) -> None:
            slc = grid.slice(normal=normal, origin=origin, contour=True, generate_triangles=True)
            # arrows = slc.glyph(orient="vectors", factor=0.01)
            p.add_mesh(slc,  show_edges=True, color='red')
        
        # create pyvista for quick visualization #
        p = Plotter()
        # p.enable_rubber_band_style()
        p.enable_geodesic_picking(
            callback = None,
            show_message = True,
            font_size = 18,
            color = 'red',
            point_size = 10,
            line_width = 10,
            tolerance = 0.025,
            show_path = True,
            keep_order = True,
            # show_frustum=True,
        )
        p.show_axes()
        p.add_mesh(grid, show_edges=True, color='green', show_scalar_bar=False, lighting=True, ambient=1)
        # p.add_plane_widget(my_plane_func)
        p.add_mesh_clip_plane(grid, normal=[1,0,0], widget_color='yellow', crinkle=True, implicit=True, outline_opacity=True, tubing=True)
        p.show()
        p.close()
        # ====================================== #
        
        return
    
    # slice grid w z-normal plan along blade span #
    # =========================================== #
    try:
        external_edges = grid.extract_feature_edges(180)

        x = external_edges.points[:,0] 
        y = external_edges.points[:,1]
        z = external_edges.points[:,2]

        zmean = np.mean(z)
        maskup = (z > zmean); maskdo = (z < zmean) 
        x_tip = x[maskup]; x_hub = x[maskdo]
        y_tip = y[maskup]; y_hub = y[maskdo]
        z_tip = z[maskup]; z_hub = z[maskdo]

        LE_Tidx = np.argmin(x_tip); LE_Hidx = np.argmin(x_hub)
        TE_Tidx = np.argmax(x_tip); TE_Hidx = np.argmax(x_hub)

        LE_T = [x_tip[LE_Tidx], y_tip[LE_Tidx], z_tip[LE_Tidx]]
        LE_H = [x_hub[LE_Hidx], y_hub[LE_Hidx], z_hub[LE_Hidx]]

        TE_T = [x_tip[TE_Tidx], y_tip[TE_Tidx], z_tip[TE_Tidx]]
        TE_H = [x_hub[TE_Hidx], y_hub[TE_Hidx], z_hub[TE_Hidx]]
        exEdge = True
        
        ch_hub = (x_hub[TE_Hidx] - x_hub[LE_Hidx])
        if ch_hub == 0: 
            ch_hub = np.max(x_or) - np.min(x_or) 
            raise Exception

    except:

        print(" W: Cannot extract external edges ")
        exEdge = False

    # extract node cloud displacements
    dx_or = nodes[1:, xaxes+3, 1]
    dy_or = nodes[1:, yaxes+3, 1]
    dz_or = nodes[1:, zaxes+3, 1]
    
    # prepare modal displacements #
    # =========================== #
    X = dx_or
    Y = dy_or
    Z = dz_or

    # dmax = np.sqrt(X**2 + Y**2 + Z**2)
    # setup complex wave if present #
    if inputDict["mdtype"].lower() == "complex":
        dx_or_im = nodes[1:, xaxes+3, 2]
        dy_or_im = nodes[1:, yaxes+3, 2]
        dz_or_im = nodes[1:, zaxes+3, 2]
        
        X_im = dx_or_im
        Y_im = dy_or_im
        Z_im = dz_or_im

    else:
        X_im = np.zeros(len(X))
        Y_im = np.zeros(len(Y))
        Z_im = np.zeros(len(Z))
    
    dx_phasor = X + 1j*X_im 
    dy_phasor = Y + 1j*Y_im 
    dz_phasor = Z + 1j*Z_im 

    # compute max displacements phasor over blade vibration period #
    # ============================================================ #
    mod_phx = np.sqrt(np.real(dx_phasor)**2 + np.imag(dx_phasor)**2)
    mod_phy = np.sqrt(np.real(dy_phasor)**2 + np.imag(dy_phasor)**2)
    mod_phz = np.sqrt(np.real(dz_phasor)**2 + np.imag(dz_phasor)**2)
    mod_phd = np.sqrt(mod_phx**2 + mod_phy**2 + mod_phz**2)
    dmax = np.real(mod_phd)
    # ============================================================ #
    dmax_vtk = mod_phd
    dmax_max = np.max(mod_phd)
    # ============================= #

    # scale Modal Displacements w 10% of ax ch #
    # ======================================== #
    scale = 0.1*ch_hub/dmax_max

    dx_phasor = dx_phasor * scale
    dy_phasor = dy_phasor * scale
    dz_phasor = dz_phasor * scale
    # ======================================== #
    dmax_max*=scale

    # inizialize FEM Displacements #
    # ============================ #
    grid['FEM_Displ'] = np.zeros(len(dmax))
    # ============================ #

    def save_gif(flag):
        gif_text.SetVisibility(False)
        done_text.SetVisibility(False)

        if flag:
            # force immediate render #
            gif_text.SetVisibility(True)
            p.render()
            # ====================== #

            # create new pyvista obj for gif animation #
            # ======================================== #
            pgif = Plotter(off_screen=True, notebook=False, line_smoothing=True, polygon_smoothing=True)
            pgif.enable_anti_aliasing()
            gridGIF['FEM_gif'] = np.zeros(len(dmax))
            # meshgif = pgif.add_mesh(gridGIF, scalars='FEM_gif', cmap='rainbow', show_edges=False, edge_opacity=0.75, show_scalar_bar=False, lighting=False, ambient=0.4, diffuse=0.6, n_colors=1024)
            meshgif = pgif.add_mesh(
                gridGIF,
                scalars='FEM_gif',
                cmap='rainbow',
                clim=[0.0, 1.0],
                show_edges=False,
                edge_opacity=0.75,
                show_scalar_bar=False,
                lighting=False,
                ambient=0.4,
                diffuse=0.6,
                n_colors=1024,
            )
            # ======================================== #

            # use same camera position of main plot #
            # ===================================== #
            camera_param = p.camera_position
            pgif.camera_position = camera_param
            # ===================================== #

            meshEdge = mesh.GetProperty().GetEdgeVisibility()
            if meshEdge:
                meshgif.GetProperty().SetEdgeVisibility(True)

            NuP = int(vibration_periods['value'])
            Spd = float(animation_speed['value'])
            step = int(round(20*Spd))

            T = 1/modeFreq
            t = np.linspace(0, T, step)
            w = 2*np.pi*modeFreq

            # rescale to unit sice initial scale = 0.01 #
            mscale = float(vibration_scale['value'])
            
            # Open a gif #
            if os.path.isfile("mode.gif"): os.remove("mode.gif")
            pgif.set_background('white')            
            pgif.open_gif("mode.gif", fps=30)
            # ========== #

            # get data from outside the function #
            # ================================== #
            dmax_dmax  = dmax_max
            ddx_phasor = dx_phasor 
            ddy_phasor = dy_phasor 
            ddz_phasor = dz_phasor 
            # ================================== #

            if (cosine_wave['bool'] == 'yes') or (sine_wave['bool'] == 'yes'):
            #     print("cosine_wave['bool']", cosine_wave['bool'])
                if cosine_wave['bool'] == 'yes' and (sine_wave['bool'] == 'no'):
                
                    ddx_phasor = X 
                    ddy_phasor = Y 
                    ddz_phasor = Z 
                    
                    # compute max displacements phasor over blade vibration period #
                    # ============================================================ #
                    mod_dphx = np.sqrt(np.real(ddx_phasor)**2 + np.imag(ddx_phasor)**2)
                    mod_dphy = np.sqrt(np.real(ddy_phasor)**2 + np.imag(ddy_phasor)**2)
                    mod_dphz = np.sqrt(np.real(ddz_phasor)**2 + np.imag(ddz_phasor)**2)
                    mod_dphd = np.sqrt(mod_dphx**2 + mod_dphy**2 + mod_dphz**2)
                    # ============================================================ #
                    dmax_dmax = np.max(mod_dphd)
                    # ============================= #

                    # scale Modal Displacements w 10% of ax ch #
                    # ======================================== #
                    scale = 0.1*ch_hub/dmax_dmax

                    ddx_phasor = ddx_phasor * scale
                    ddy_phasor = ddy_phasor * scale
                    ddz_phasor = ddz_phasor * scale
                    dmax_dmax*=scale
                    # ======================================== #
                
                elif sine_wave['bool'] == 'yes' and (cosine_wave['bool'] == 'no'):
                    ddx_phasor = X_im  
                    ddy_phasor = Y_im  
                    ddz_phasor = Z_im  
                    
                    # compute max displacements phasor over blade vibration period #
                    # ============================================================ #
                    mod_dphx = np.sqrt(np.real(ddx_phasor)**2 + np.imag(ddx_phasor)**2)
                    mod_dphy = np.sqrt(np.real(ddy_phasor)**2 + np.imag(ddy_phasor)**2)
                    mod_dphz = np.sqrt(np.real(ddz_phasor)**2 + np.imag(ddz_phasor)**2)
                    mod_dphd = np.sqrt(mod_dphx**2 + mod_dphy**2 + mod_dphz**2)                       
                    # ============================================================ #
                    dmax_dmax = np.max(mod_dphd)
                    # ============================= #

                    # scale Modal Displacements w 10% of ax ch #
                    # ======================================== #
                    scale = 0.1*ch_hub/dmax_dmax

                    ddx_phasor = ddx_phasor * scale
                    ddy_phasor = ddy_phasor * scale
                    ddz_phasor = ddz_phasor * scale
                    dmax_dmax*=scale
                    # ======================================== #
                else:
                    ddx_phasor = dx_phasor 
                    ddy_phasor = dy_phasor 
                    ddz_phasor = dz_phasor 

            for pp in range(0, NuP):
                for n in range(0, step):
                    if vibration_type['datd'] == 'magnitude':
                        
                        dx_t = np.real(ddx_phasor * np.exp(1j*(w*t[n] + np.pi/2))) 
                        dy_t = np.real(ddy_phasor * np.exp(1j*(w*t[n] + np.pi/2))) 
                        dz_t = np.real(ddz_phasor * np.exp(1j*(w*t[n] + np.pi/2)))
    
                        dx_t *= mscale
                        dy_t *= mscale
                        dz_t *= mscale
    
                        x_t = x_or + dx_t
                        y_t = y_or + dy_t
                        z_t = z_or + dz_t
    
                        ds_t = np.sqrt(dx_t**2 + dy_t**2 + dz_t**2)
                        new_pos = np.column_stack((x_t, y_t, z_t))
                    
                    if vibration_type['datd'] == 'x':
                        dx_t = np.real(ddx_phasor * np.exp(1j*(w*t[n] + np.pi/2))) 
                        # dx_t = X * mscale * sin_theta[n]
                        dx_t *= mscale
                        x_t = x_or + dx_t
    
                        ds_t = np.abs(dx_t)
                        new_pos = np.column_stack((x_t, y_or, z_or))
    
                    if vibration_type['datd'] == 'y':
                        dy_t = np.real(ddy_phasor * np.exp(1j*(w*t[n] + np.pi/2))) 
                        dy_t *= mscale
                        # dy_t = Y * mscale *  sin_theta[n]
                        y_t = y_or + dy_t
                        
                        ds_t = np.abs(dy_t)
                        new_pos = np.column_stack((x_or, y_t, z_or))
    
                    if vibration_type['datd'] == 'z':
                        dz_t = np.real(ddz_phasor * np.exp(1j*(w*t[n] + np.pi/2)))
                        dz_t *= mscale
                        # dz_t = Z * mscale * sin_theta[n]
                        z_t = z_or + dz_t
                        
                        ds_t = np.abs(dz_t)
                        new_pos = np.column_stack((x_or, y_or, z_t))
    
                    gridGIF.points = new_pos
                    values = ds_t / (dmax_dmax * mscale)
                    gridGIF.point_data['FEM_gif'][:] = values
                    
                    pgif.write_frame()

                    # gridGIF['FEM_gif'] = ds_t/(dmax_dmax*mscale)
                    # pgif.render()
                    pgif.write_frame()
    
            gif_text.SetVisibility(False)
            done_text.SetVisibility(True)

            pgif.close()
            return

    def start_anime(flag):

        if flag:
            anime_text.SetVisibility(True)
            p.show(interactive_update=True)
            
            NuP = int(vibration_periods['value'])
            Spd = float(animation_speed['value'])
            step = int(round(20*Spd))

            T = 1/modeFreq
            t = np.linspace(0, T, step)
            w = 2*np.pi*modeFreq

            # rescale to unit sice initial scale = 0.01 #
            mscale = float(vibration_scale['value'])

            phi0 = np.pi/2
            dx_0 = np.real(dx_phasor * np.exp(1j*(phi0))) 
            dy_0 = np.real(dy_phasor * np.exp(1j*(phi0))) 
            dz_0 = np.real(dz_phasor * np.exp(1j*(phi0)))
            ds_0 = np.sqrt(dx_0**2 + dy_0**2 + dz_0**2)

            phi1 = 0
            dx_1 = np.real(dx_phasor * np.exp(1j*(phi1))) 
            dy_1 = np.real(dy_phasor * np.exp(1j*(phi1))) 
            dz_1 = np.real(dz_phasor * np.exp(1j*(phi1)))
            ds_1 = np.sqrt(dx_1**2 + dy_1**2 + dz_1**2)

            if np.abs(ds_1.max()) >= np.abs(ds_0.max()): phi_in = phi0  
            else: phi_in = phi1  
            
            dmax_dmax  = dmax_max
            ddx_phasor = dx_phasor 
            ddy_phasor = dy_phasor 
            ddz_phasor = dz_phasor 

            if (cosine_wave['bool'] == 'yes') or (sine_wave['bool'] == 'yes'):
            #     print("cosine_wave['bool']", cosine_wave['bool'])
                if cosine_wave['bool'] == 'yes' and (sine_wave['bool'] == 'no'):

                    ddx_phasor = X 
                    ddy_phasor = Y 
                    ddz_phasor = Z 
                
                    # compute max displacements phasor over blade vibration period #
                    # ============================================================ #
                    mod_dphx = np.sqrt(np.real(ddx_phasor)**2 + np.imag(ddx_phasor)**2)
                    mod_dphy = np.sqrt(np.real(ddy_phasor)**2 + np.imag(ddy_phasor)**2)
                    mod_dphz = np.sqrt(np.real(ddz_phasor)**2 + np.imag(ddz_phasor)**2)
                    mod_dphd = np.sqrt(mod_dphx**2 + mod_dphy**2 + mod_dphz**2)
                    # ============================================================ #
                    dmax_dmax = np.max(mod_dphd)
                    # ============================= #

                    # scale Modal Displacements w 10% of ax ch #
                    # ======================================== #
                    scale = 0.1*ch_hub/dmax_dmax

                    ddx_phasor = ddx_phasor * scale
                    ddy_phasor = ddy_phasor * scale
                    ddz_phasor = ddz_phasor * scale
                    dmax_dmax*=scale
                    # ======================================== #
                elif sine_wave['bool'] == 'yes' and (cosine_wave['bool'] == 'no'):
  
                    ddx_phasor = X_im  
                    ddy_phasor = Y_im  
                    ddz_phasor = Z_im  
                    
                    # compute max displacements phasor over blade vibration period #
                    # ============================================================ #
                    mod_dphx = np.sqrt(np.real(ddx_phasor)**2 + np.imag(ddx_phasor)**2)
                    mod_dphy = np.sqrt(np.real(ddy_phasor)**2 + np.imag(ddy_phasor)**2)
                    mod_dphz = np.sqrt(np.real(ddz_phasor)**2 + np.imag(ddz_phasor)**2)
                    mod_dphd = np.sqrt(mod_dphx**2 + mod_dphy**2 + mod_dphz**2)
                    # ============================================================ #
                    dmax_dmax = np.max(mod_dphd)
                    # ============================= #

                    # scale Modal Displacements w 10% of ax ch #
                    # ======================================== #
                    scale = 0.1*ch_hub/dmax_dmax

                    ddx_phasor = ddx_phasor * scale
                    ddy_phasor = ddy_phasor * scale
                    ddz_phasor = ddz_phasor * scale
                    dmax_dmax*=scale
                    # ======================================== #
                else:
                    ddx_phasor = dx_phasor 
                    ddy_phasor = dy_phasor 
                    ddz_phasor = dz_phasor 

            for pp in range(0, NuP):
                for n in range(0, step):
                    if vibration_type['datd'] == 'magnitude':
                        # if inputDict["mdtype"][1].lower() == 'complex':
                        dx_t = np.real(ddx_phasor * np.exp(1j*(w*t[n] + phi_in))) 
                        dy_t = np.real(ddy_phasor * np.exp(1j*(w*t[n] + phi_in))) 
                        dz_t = np.real(ddz_phasor * np.exp(1j*(w*t[n] + phi_in)))

                        dx_t *= mscale; x_t = x_or + dx_t
                        dy_t *= mscale; y_t = y_or + dy_t
                        dz_t *= mscale; z_t = z_or + dz_t

                        ds_t = np.sqrt(dx_t**2 + dy_t**2 + dz_t**2)
                        new_pos = np.column_stack((x_t, y_t, z_t))
                        
                    if vibration_type['datd'] == 'x':
                        dx_t = np.real(ddx_phasor * np.exp(1j*(w*t[n] + phi_in))) 
                        dx_t *= mscale

                        # dx_t = X * mscale * sin_theta[n]
                        x_t = x_or + dx_t

                        ds_t = np.abs(dx_t)
                        new_pos = np.column_stack((x_t, y_or, z_or))
                    
                    if vibration_type['datd'] == 'y':
                        dy_t = np.real(ddy_phasor * np.exp(1j*(w*t[n] + phi_in))) 
                        dy_t *= mscale

                        # dy_t = Y * mscale * sin_theta[n]
                        y_t = y_or + dy_t

                        # ds_t = dy_t
                        ds_t = np.abs(dy_t)
                        new_pos = np.column_stack((x_or, y_t, z_or))

                    if vibration_type['datd'] == 'z':
                        dz_t = np.real(ddz_phasor * np.exp(1j*(w*t[n] + phi_in)))
                        dz_t *= mscale

                        # dz_t = Z * mscale * sin_theta[n]
                        z_t = z_or + dz_t

                        # ds_t = dz_t
                        ds_t = np.abs(dz_t)
                        new_pos = np.column_stack((x_or, y_or, z_t))

                    grid.points = new_pos
                    # grid['FEM_Displ'] = ds_t/(dmax_dmax*mscale)
                    values = ds_t / (dmax_dmax * mscale)

                    grid.point_data['FEM_Displ'][:] = values

                    p.render()
                    time.sleep(0.025)

            # restore undeformed configuration
            grid.points = np.column_stack((x_or, y_or, z_or))
            p.render()
            anime_text.SetVisibility(False)
        
        return
    def remov_fillet(flag):

        if flag:
            # Compute normals for each cell
            surface = grid.extract_surface()
            surface_normals = surface.compute_normals(
            cell_normals=True,
            point_normals=False,
            auto_orient_normals=True
            )

            centers = surface_normals.cell_centers()
            normal_arrows = centers.glyph(
                orient="Normals",
                scale=False,
                factor=0.01
            )

            normals = surface_normals["Normals"]
            C = np.cov(normals.T)
            eigvals, eigvecs = np.linalg.eig(C)
            principal_dir = eigvecs[:, np.argmax(eigvals)]
            principal_dir = principal_dir / np.linalg.norm(principal_dir)

            center = surface.center
            arrow = Arrow(
                start=center,
                direction=principal_dir,
                scale=8   # adjust size
            )

            angle_tol = 10   # degrees
            sin_tol = np.sin(np.deg2rad(angle_tol))
            selected_cells = np.abs(normals[:,0]) < sin_tol
            yz_mesh = surface_normals.extract_cells(selected_cells)
            
            plo = Plotter()
            # treshold = {'angle': 10}

            # setup slider 4 animation speed #
            def comput_tresh(value):
            
                angle = float(value)
                # Recalculate based on new angle tolerance
                sin_tol = np.sin(np.deg2rad(angle))
                selected_cells = np.abs(normals[:,0]) < sin_tol 
                new_mesh = surface_normals.extract_cells(selected_cells)
                # Overwrite the existing mesh using the 'name' argument
    
                plo.add_mesh(
                    new_mesh, 
                    color="orange", 
                    show_edges=True, 
                    name="DynamicMesh" # This is the magic key for updating!
                )
    
            slider_Sp = plo.add_slider_widget(
                comput_tresh,
                rng=[0.1, 45],
                value=10,
                fmt='%0.1f',
                title="Angle Tolerance (°)",
                style='modern',
                pointa=(0.21, 0.95),
                pointb=(0.41, 0.95),
                tube_width=0.01,
                slider_width=0.025
            )
    
            # Add static elements
            plo.add_mesh(surface, color="lightgray", opacity=.3)
            plo.add_mesh(arrow, color="blue", label="Principal Direction")
    
            # Add the initial dynamic mesh with the assigned name
            plo.add_mesh(
                yz_mesh, 
                color="orange", 
                show_edges=True, 
                name="DynamicMesh", 
                label="Aligned Cells"
            )
    
            plo.add_legend()
    
            if xaxes==1 and zaxes==3: plo.view_zx()
            if zaxes==1 and xaxes==3: plo.view_xz()
    
            if xaxes==1 and yaxes==3: plo.view_yx()
            if yaxes==1 and xaxes==3: plo.view_xy()
    
            if yaxes==1 and zaxes==3: plo.view_zy()
            if zaxes==1 and yaxes==3: plo.view_yz()
            
            plo.show_axes()
            plo.show()

    # Setup Button instructions on terminal #
    print("")
    print("   - Display plot Buttons Functions - ")
    print("")
    print("   " + ("#####") + "                            "  + ("#####"))
    print("   " + ("#####"  + "  Toggle Hub_Tip Sections   ") + ("#####" + "  Toggle Grid Box"))
    print("   " + ("#####") + "                            "  + ("#####"))
    print("")
    print("   " + ("#####") + "                            "  + ("#####"))
    print("   " + ("#####"  + "  Start Mode Animation      ") + ("#####" + "  Toggle Elements Edge "))
    print("   " + ("#####") + "                            "  + ("#####"))
    print("")
    if inputDict["mdtype"].lower() == "complex":

        print("   " + ("#####") + "                            "  + ("#####"))
        print("   " + ("#####"  + "  Toggle Real Wave          ") + ("#####" + "  Toggle Cplx Wave"))
        print("   " + ("#####") + "                            "  + ("#####"))
        print("")

    print("   " + ("#####") + "                            "  + ("#####"))
    print("   " + ("#####"  + "  Save Gif Animation        ") + ("#####" + "  Save Vtk Mode"))
    print("   " + ("#####") + "                            "  + ("#####"))
    print("")
    # ===================================== #
    
    # start plot instance w pyvista #
    # ============================= #
    p = Plotter()
    p.show_axes()

    # add mesh and node displacements #
    # mesh = p.add_mesh(grid, scalars='FEM_Displ', cmap='rainbow', show_edges=True, edge_opacity=0.75, show_scalar_bar=False, lighting=True, ambient=0.3)
    # p.add_scalar_bar('FEM_Displ', vertical = True, position_y = 0.15, shadow = True)
    
    mesh = p.add_mesh(
        grid,
        scalars='FEM_Displ',
        cmap='rainbow',
        clim=[0.0, 1.0],          # IMPORTANT
        show_edges=True,
        edge_opacity=0.75,
        show_scalar_bar=True,
        scalar_bar_args={
            'title': 'FEM Displacement',
            'vertical': True,
            'position_y': 0.15,
            'shadow': True,
            'interactive': True,
        },
        lighting=True,
        ambient=0.3,
    )
    
    # p.add_mesh_clip_box(grid)
    # =============================== #
    # by default toggle OFF edge visulization #
    mesh.GetProperty().SetEdgeVisibility(False)
    # ======================================= #

    # setup text message Display #
    anime_text = p.add_text(text='Animation ON'    , viewport=True, position=(0.01, 0.94), font_size=10)
    anime_text.SetVisibility(False)
    secs_text = p.add_text(text='Tip-Hub ON'       , viewport=True, position=(0.01, 0.90), font_size=10)
    secs_text.SetVisibility(False)
    grid_text = p.add_text(text='Grid ON'          , viewport=True, position=(0.01, 0.86), font_size=10)
    grid_text.SetVisibility(False)
    edge_text = p.add_text(text='Edge ON'          , viewport=True, position=(0.01, 0.82), font_size=10)
    edge_text.SetVisibility(False)
    real_text = p.add_text(text='Real Wave ON'     , viewport=True, position=(0.01, 0.78), font_size=10)
    real_text.SetVisibility(False)
    cplx_text = p.add_text(text='Cplx Wave ON'     , viewport=True, position=(0.01, 0.78), font_size=10)
    cplx_text.SetVisibility(False)
    gif_text = p.add_text(text='Save Gif ...'      , viewport=True, position=(0.01, 0.74), font_size=10)
    gif_text.SetVisibility(False)
    done_text = p.add_text(text='Save Gif done!'   , viewport=True, position=(0.01, 0.74), font_size=10)
    done_text.SetVisibility(False)
    vtk_text = p.add_text(text='Save Vtk ...!'     , viewport=True, position=(0.01, 0.70), font_size=10)
    vtk_text.SetVisibility(False)
    vtkdone_text = p.add_text(text='Save Vtk done!', viewport=True, position=(0.01, 0.70), font_size=10)
    vtkdone_text.SetVisibility(False)
    # ========================== #

    # create obj for grid-bounds visibilty #
    gridbound = p.show_bounds(grid='back',
    location='outer',
    use_2d = True,
    fmt='%0.1e',
    n_xlabels=3,
    n_ylabels=3,
    n_zlabels=3,
    font_size = 10,
    xtitle = 'X Axis [m]',
    ytitle = 'y Axis [m]',
    ztitle = 'Z Axis [m]',
    render = True
    )
    gridbound.VisibilityOff()
    # gridbound.visibility = False
    # ==================================== # 

    # create obj for Tip-Hub sections #
    if exEdge:
        exedge = p.add_mesh(external_edges, render_lines_as_tubes=True, line_width=6, color='white')
        exedge.visibility = False
    # =============================== #   

    # Displ = []
    # # slice blade with z-rormal plane along span #
    # # ========================================== #
    # for slice in slices:
    #     interolated_displ = griddata(points = grid.points, values = dmax, xi=slice.points, method='nearest')
    #     slice["Interp_Displ"] = interolated_displ
    #     Displ.append(np.array(interolated_displ))
        # p.add_mesh(slice, scalars="Interp_Displ", render_lines_as_tubes=True, show_scalar_bar=True, line_width=4, cmap='rainbow')

    vibration_periods = {'value': 1}
    animation_speed   = {'value': 1}
    vibration_scale   = {'value': 0.01}
    vibration_type    = {'datd': 'magnitude'}

    cosine_wave       = {'bool': 'no'}
    sine_wave         = {'bool': 'no'}
    
    # =================== #
    # Setup Buttons Group #
    # =================== #

    xst = 10
    yst = 200

    # add button 4 animation start #
    p.add_checkbox_button_widget(
        # remov_fillet,
        start_anime,
        value=False,
        position = (xst, yst+50),
        size = 40,
        border_size = 2,
        color_on ="raspberry",
        color_off="mediumvioletred"
    )
    # ============================ #

    def toggle_secs(flag):
        exedge.visibility = False
        secs_text.SetVisibility(False)

        if flag: 
            exedge.visibility = True
            secs_text.SetVisibility(True)

    # add button 4 toggle tip-hub secs #
    p.add_checkbox_button_widget(
        toggle_secs,
        value=False,
        size = 40,
        border_size = 2,
        position = (xst, yst+100),
        color_on ="raspberry",
        color_off="mediumvioletred"
    )
    # ================================ #

    def toggle_grbo(flag):
        gridbound.VisibilityOff()
        grid_text.SetVisibility(False)

        if flag: 
            gridbound.VisibilityOn()
            grid_text.SetVisibility(True)

    # add button 4 toggle grid-bound #
    p.add_checkbox_button_widget(
        toggle_grbo,
        value=False,
        size = 40,
        border_size = 2,
        position = (xst+50, yst+100),
        color_on="darkgreen",
        color_off="permanentgreen"
    )
    # ================================ #

    def toggle_edge(flag):
        mesh.GetProperty().SetEdgeVisibility(False)
        edge_text.SetVisibility(False)

        if flag:
            mesh.GetProperty().SetEdgeVisibility(True)
            edge_text.SetVisibility(True)

    # add button 4 toggle edge visual #
    p.add_checkbox_button_widget(
        toggle_edge,
        value=False,
        size = 40,
        border_size = 2,
        position = (xst+50, yst+50),
        color_on="darkgreen",
        color_off="permanentgreen"
    )

    # =============================== #
    
    shy = 0
    if inputDict["mdtype"].lower() == "complex":
        shy = -50

        def cwave(flag):
            cosine_wave['bool'] = 'no'
            real_text.SetVisibility(False)
            if cosine_wave['bool'] == 'no' and sine_wave['bool'] == 'yes':
                cplx_text.SetVisibility(True)

            if flag:
                cosine_wave['bool'] = 'yes'
                if sine_wave['bool'] == 'no':
                    real_text.SetVisibility(True)
                if sine_wave['bool'] == 'yes':
                    cplx_text.SetVisibility(False)

        # add button 4 toggle cosine wave #
        p.add_checkbox_button_widget(
            cwave,
            value=False,
            size = 40,
            border_size = 2,
            position = (xst, yst),
            color_on ="raspberry",
            color_off="mediumvioletred"
        )
        # =============================== #

        def swave(flag):
            sine_wave['bool'] = 'no'
            cplx_text.SetVisibility(False)
            if sine_wave['bool'] == 'no' and cosine_wave['bool'] == 'yes':
                real_text.SetVisibility(True)

            if flag:
                sine_wave['bool'] = 'yes'
                if cosine_wave['bool'] == 'no':
                    cplx_text.SetVisibility(True)
                if cosine_wave['bool'] == 'yes':
                    real_text.SetVisibility(False)

        # add button 4 toggle sine wave #
        p.add_checkbox_button_widget(
            swave,
            value=False,
            size = 40,
            border_size = 2,
            position = (xst+50, yst),
            color_on="darkgreen",
            color_off="permanentgreen"
        )
        # =============================== #

    # add button 4 save gif animation #
    p.add_checkbox_button_widget(
        save_gif,
        value=False,
        position = (xst, yst + shy),
        size = 40,
        border_size = 2,
        color_on ="raspberry",
        color_off="mediumvioletred"
    )
    
    p.add_checkbox_button_widget(
        remov_fillet,
        value=False,
        position = (xst, yst + 2*shy),
        size = 40,
        border_size = 2,
        color_on ="raspberry",
        color_off="mediumvioletred"
    )

    def save_vtk(flag):
        vtk_text.SetVisibility(False)
        vtkdone_text.SetVisibility(False)

        if flag:
            # reset scalar Displ #
            grid['FEM_Displ'] = dmax_vtk/dmax_vtk.max()
            vtk_text.SetVisibility(True)
            grid.save('mode.vtk', binary=False)
            vtk_text.SetVisibility(False)
            vtkdone_text.SetVisibility(True)
            # ================== #

    # add button 4 toggle edge visual #
    p.add_checkbox_button_widget(
        save_vtk,
        value=False,
        size = 40,
        border_size = 2,
        position = (xst+50, yst + shy),
        color_on="darkgreen",
        color_off="permanentgreen"
    )

    # =================== #

    # setup slider 4 animation speed #
    def set_Speed(value):
        animation_speed['value'] = 1/float(value)

    slider_Sp = p.add_slider_widget(
        set_Speed,
        rng=[0.1,2],
        value=1,
        fmt='%0.1f',
        title= "Speed",
        style='modern',
        pointa=(0.21, 0.95),
        pointb=(0.41, 0.95),
        tube_width = 0.01,
        slider_width=0.025
    )
    # ============================== #
    
    # setup slider 4 modal scaling #
    def set_Scale(value):
        vibration_scale['value'] = float(value)

    slider_sc = p.add_slider_widget(
        set_Scale,
        rng=[0.001, 10],
        value=1,
        fmt='%0.2f',
        title= "Displ Scale",
        style='modern',
        pointa=(0.43, 0.95),
        pointb=(0.63, 0.95),
        tube_width = 0.01,
        slider_width=0.025
    )
    # ================================ #

    # setup slider 4 number of periods #
    def set_Period(value):
        vibration_periods['value'] = int(round(value))

    slider_Pr = p.add_slider_widget(
        set_Period,
        rng=[1,5],
        value=1,
        fmt='%0.0f',
        title= "N° Periods",
        style='modern',
        pointa=(0.65, 0.95),
        pointb=(0.85, 0.95),
        tube_width = 0.01,
        slider_width=0.025
    )
    # ================================ #

    # setup change data 2 visualize #
    def set_data(data):
        def select_displ():
            vibration_type['datd'] = str(data)
        return select_displ
    # ============================= #
    
    # setup buttons widget #
    p.add_radio_button_widget(
        set_data('magnitude'),
        'dtype',
        position=(xst, yst+280),
        value=True,
        size=25
    )

    p.add_radio_button_widget(
        set_data('x'),
        'dtype',
        position=(xst, yst+240),
        value=False,
        size=25
    )
    p.add_radio_button_widget(
        set_data('y'),
        'dtype',
        position=(xst, yst+200),
        value=False,
        size=25
    )

    p.add_radio_button_widget(
        set_data('z'),
        'dtype',
        position=(xst, yst+160),
        value=False,        
        size=25
    )
    p.add_text(
        text='Magnitude',
        position=(xst+32, yst+282),
        font_size=10
    )
    p.add_text(
        text='x Displ',
        position=(xst+32, yst+242),
        font_size=10
    )
    p.add_text(
        text='y Displ',
        position=(xst+32, yst+202),
        font_size=10
    
    )
    p.add_text(
        text='z Displ',
        position=(xst+32, yst+162),
        font_size=10
    )
    # ==================== #

    if xaxes==1 and zaxes==3: p.view_zx()
    if zaxes==1 and xaxes==3: p.view_xz()

    if xaxes==1 and yaxes==3: p.view_yx()
    if yaxes==1 and xaxes==3: p.view_xy()

    if yaxes==1 and zaxes==3: p.view_zy()
    if zaxes==1 and yaxes==3: p.view_yz()

    p.show()

    return exEdge, LE_T, LE_H, TE_T, TE_H, [x_tip, y_tip, z_tip], [x_hub, y_hub, z_hub]

# ================================================================ #

# ================== #
# Start Main Program #
# ================== #

if __name__ == "__main__":
    
    print("\n Welcome to rptExplorer v.", ver)
    print(" --------------------------------")
    # Display required files #
    # ====================== #
    print("")
    print("   - please insert following files into the current folder: ")
    print("     -> " + ("tmesh.txt"))
    print("     -> " + (".rpt mode file")+ "\n")
    # ====================== #

    # wait = (input('     -> when ready, press any key to continue... \n')) 

    # Search for required files #
    # ========================= #
    if not os.path.isfile("tmesh.txt"):
        outMes = ' E: cannot find file "tmesh.txt" in current Dir' + '\n Bye!\n'
        raise SystemExit((outMes))
    # ========================= #
    # ========================= #
    rpts= []
    elenco_file = os.listdir()
    for n,i in enumerate(elenco_file):
        if i.endswith(".rpt"):
            rpts.append(i)
    if len(rpts) > 1:
        outMes = ' E: found two or more .rpt files in ' + os.getcwd()  + ', please provide only one file\n Bye!\n'
        raise SystemExit((outMes))
    elif len(rpts) == 0:
        outMes = ' E: cannot find a .rpt mode file in ' + os.getcwd()  + '\n Bye!\n'
        raise SystemExit((outMes))
    # ========================= #
    
    inputDict = {} 
    
    lfems = 1
    lfems = float(lfems)

    inputDict["lfems"] = lfems
    # ================================ #

    # Load geometry & connectivity from tmesh #
    # ======================================= #
    el_start, el_end = find_data_cell("tmesh.txt")
    el_conn = np.loadtxt("tmesh.txt", usecols=(0, 1, 2), skiprows=el_start, max_rows=el_end)
    
    # Use the function to find where node data starts
    nd_start = find_data_start("tmesh.txt")
    # Now load the data from that line onward and save to .txt file
    cloud = np.loadtxt('tmesh.txt', usecols=(0, 1, 2, 3), skiprows=nd_start)

    fmtrpt = '%1.6e', '%1.6e',  '%1.6e'
    data_realrptr = cloud[:, 1:4]
    np.savetxt('FEM_skin.csv', data_realrptr, fmt=fmtrpt, delimiter=',')

    # fill element array
    # elements = fill_el(cloud, el_conn, lfems)
    # ======================================= #

    xaxes = 1
    yaxes = 2
    zaxes = 3

    nnode = len(cloud[:,0])
    nodes = np.zeros((nnode+1, 12 +1, 2 +1)) # I want to start from One!!!
    nodes[1:,10,1] = (cloud[:, 0]).astype(int)   # get nodeID
    nodes[1:,1,1 ] = (cloud[:, 1]) * lfems
    nodes[1:,2,1 ] = (cloud[:, 2]) * lfems
    nodes[1:,3,1 ] = (cloud[:, 3]) * lfems

    xrange =  np.max(nodes[1:,1,1 ]) - np.min(nodes[1:,1,1 ])
    yrange =  np.max(nodes[1:,2,1 ]) - np.min(nodes[1:,2,1 ])
    zrange =  np.max(nodes[1:,3,1 ]) - np.min(nodes[1:,3,1 ])

    lrange = [xrange, yrange, zrange]
    lrange.sort()

    f_largest = lrange[-1]
    s_largest = lrange[-2]

    if   f_largest == xrange: xaxes = 1
    elif f_largest == yrange: xaxes = 2
    elif f_largest == zrange: xaxes = 3

    if   s_largest == xrange: zaxes = 1
    elif s_largest == yrange: zaxes = 2
    elif s_largest == zrange: zaxes = 3
    
    yaxes = 6 - xaxes - zaxes
    
    nodes[1:,8,1 ] = np.sqrt   (nodes[1:,yaxes,1]**2 + nodes[1:,zaxes,1]**2)
    nodes[1:,12,1] = np.arctan2(nodes[1:,zaxes,1], nodes[1:,yaxes,1])

    # read nodes displacements from the rpt mode
    # -------------------------------------------
    print("   - read nodes displacements from " + (rpts[0]) + " ... \n")
    with open(rpts[0], 'r') as rptFile:

        first_line = rptFile.readline()
        modeFreq = float(first_line.split('Freq.=')[1].strip()) # dim. freq. [Hz]

        nan    = rptFile.readline()
        nan    = rptFile.readline()
        nan    = rptFile.readline()
        check1 = rptFile.readline()
        check2 = rptFile.readline()

        comp1 = check1.split()
        comp2 = check2.split()

    rptFile.close()

    nw1    = int(comp1[-5])
    nw2    = int(comp2[-5])

    if nw1 + nw2 == 2: nwave = 1; inputDict['mdtype'] = 'real'
    if nw1 + nw2 == 3: nwave = 2; inputDict['mdtype'] = 'complex'

    cntNode = 0
    mstart = find_mdisp_start(rpts[0])

    if nwave == 2:

        datarpt = np.loadtxt(rpts[0], skiprows=mstart)
        real = datarpt[::2]
        imag = datarpt[1::2]

        Re_d = real[:, 2:5]
        Re_d = Re_d.flatten()
        Im_d = imag[:, 2:5]
        Im_d = Im_d.flatten()
        S_xx = np.dot(Re_d.T, Re_d)
        S_yy = np.dot(Im_d.T, Im_d)
        S_xy = np.dot(Re_d.T, Im_d)

        num = (S_xx - S_yy)**2 + 4*S_xy**2
        den = (S_xx + S_yy)**2

        MCF = 1 - num/den
        print(" - Compute Mode Complexity Factor (MCF)...  ")
        print("   -> " + ("MCF = {:.5f}".format(MCF)))

    mdisp = np.loadtxt(rpts[0], usecols=(0, 1, 2, 3, 4), skiprows=mstart)
    
    nw_rpt = mdisp[:,0]
    
    id_rpt = mdisp[:,1]; yd_rpt = mdisp[:,3]
    xd_rpt = mdisp[:,2]; zd_rpt = mdisp[:,4]  

    idSearch  = np.isin(id_rpt, nodes[1:,10,1])
    idintmesh = id_rpt[idSearch]

    v_nw = nw_rpt[idSearch]
    v_id = id_rpt[idSearch]
    mask_nw1 = (v_nw == 1)
    unique_ids = v_id[mask_nw1].astype(int)

    if nwave == 2: 
        
        if np.isin(id_rpt[0:2], unique_ids).all():
            outMes = "\nError: cannot find cyclic symmetry nodes in rpt file!\nBye!\n"
            print((outMes))
            sys.exit()

        cycl_nodes = np.zeros((2+1, 4+1, nwave+1)); cn = 0
        cycl_nodes[1,4,1:] = (id_rpt[0:2]) 
        cycl_nodes[1,1,1:] = (xd_rpt[0:2]) * lfems
        cycl_nodes[1,2,1:] = (yd_rpt[0:2]) * lfems
        cycl_nodes[1,3,1:] = (zd_rpt[0:2]) * lfems

        cycl_nodes[2,4,1:] = (id_rpt[2:4]) 
        cycl_nodes[2,1,1:] = (xd_rpt[2:4]) * lfems
        cycl_nodes[2,2,1:] = (yd_rpt[2:4]) * lfems
        cycl_nodes[2,3,1:] = (zd_rpt[2:4]) * lfems

    idxts = []
    for ID in unique_ids:
        idxt = np.where(nodes[:, 10, 1] == int(ID))[0]
        idxr = np.where(id_rpt == int(ID))[0].tolist()
        
        # idxt = idxt
        # idxr = idxr
        nw = nw_rpt[idxr].astype(int)
        
        nodes[idxt,xaxes + 3,nw] = (xd_rpt[idxr]) * lfems
        nodes[idxt,yaxes + 3,nw] = (yd_rpt[idxr]) * lfems
        nodes[idxt,zaxes + 3,nw] = (zd_rpt[idxr]) * lfems

        nodes[idxt,7,nw] = np.sqrt(nodes[idxt,xaxes + 3,nw]**2 + 
                                   nodes[idxt,yaxes + 3,nw]**2 + 
                                   nodes[idxt,zaxes + 3,nw]**2)
        idxts.append(idxt)

    if inputDict["mdtype"].lower() == 'complex':
        fmtrpt = '%d', '%d', '%1.6e', '%1.6e',  '%1.6e'
        header_realrpt = 'Freq.='+ str(modeFreq) +'\n\n\n-Source ID--Entity ID--X Component---Y Component---Z Component--'    
    
        ones = np.ones(len(idxts))
        data_realrptr = np.column_stack((ones, unique_ids, nodes[idxts,xaxes + 3,1], nodes[idxts, yaxes + 3,1], nodes[idxts,zaxes + 3,1]))
        data_realrptc = np.column_stack((ones, unique_ids, nodes[idxts,xaxes + 3,2], nodes[idxts, yaxes + 3,2], nodes[idxts,zaxes + 3,2]))
        
        np.savetxt('moderpt.rpt.real', data_realrptr, fmt=fmtrpt, delimiter='       ', header= header_realrpt,  comments='')
        np.savetxt('moderpt.rpt.imm' , data_realrptc, fmt=fmtrpt, delimiter='       ', header= header_realrpt,  comments='')

        print("")
        print("   - Extract " + ("real wave.") + " Save to " + ('moderpt.rpt.real'))
        print("   - Extract " + ("imag wave.") + " Save to " + ('moderpt.rpt.imm '))
        print("")

    if nwave == 2:    

        #   evaluate Sine-Cosine superimposition
        #   ++++++++++++++++++++++++++++++++++++

        # i need to know omega sense respect rotation axis [+1, -1]
        # respect omega check if is UP or DW Travelling Wave
        # the user must specify up and down control nodes respect omega
        # start ckeck assuming a DW TW (IBPA>0)

        # ibpaM = 2*np.pi*nd/nblade #assume ibpa > 0, up in advance vs do (Down TW... respect omega)
        # ibpaM = 2*np.pi*nd/nblade #assume ibpa > 0, up in advance vs do (Down TW... respect omega)

        iu = complex(0, 1)
        xd_up = cycl_nodes[1,1,1] + iu*cycl_nodes[1,1,2]
        xd_do = cycl_nodes[2,1,1] + iu*cycl_nodes[2,1,2]
        
        angles = np.linspace(0, 2*np.pi, 720)

        err = float('inf')        
        for ibpaM in  angles:
            ejsp = np.exp(+iu*ibpaM) #up in anticipo su do
            ejsm = np.exp(-iu*ibpaM) #up in ritardos su do

            errxp = abs(xd_up - xd_do*ejsp)
            errxm = abs(xd_up - xd_do*ejsm)

            if min(errxm, errxp) < err:
                err = min(errxm, errxp)
                ibpaT = ibpaM
    print(''                                                                                               )
    print('   - vibration mode frequency [Hz] = ', modeFreq                                                )
    print('   - number of solid nodes         = ', nnode                                                   )
    print(''                                                                                               )
                
    exEdge, LE_T, LE_H, TE_T, TE_H, Tipsect, Hubsect = pyvista(inputDict, nodes, el_conn, modeFreq, xaxes, yaxes, zaxes, '')
    
    if exEdge:
        x_LE_T = LE_T[0]; y_LE_T = LE_T[1]; z_LE_T = LE_T[2]
        x_LE_H = LE_H[0]; y_LE_H = LE_H[1]; z_LE_H = LE_H[2]
        x_TE_T = TE_T[0]; y_TE_T = TE_T[1]; z_TE_T = TE_T[2]
        x_TE_H = TE_H[0]; y_TE_H = TE_H[1]; z_TE_H = TE_H[2]

        r_LE_T = np.sqrt(y_LE_T**2 + z_LE_T**2)
        r_LE_H = np.sqrt(y_LE_H**2 + z_LE_H**2)
        r_TE_T = np.sqrt(y_TE_T**2 + z_TE_T**2)
        r_TE_H = np.sqrt(y_TE_H**2 + z_TE_H**2)
    
        print('   - span height LE         [m]    = %7.2e' % (z_LE_T - z_LE_H)                                           )
        print('   - span height TE         [m]    = %7.2e' % (z_TE_T - z_TE_H)                                           )
        print('   - radius LE tip section  [m]    = %7.2e' % (r_LE_T)                                          )
        print('   - radius LE hub section  [m]    = %7.2e' % (r_LE_H)                                          )
        print('   - radius TE tip section  [m]    = %7.2e' % (r_TE_T)                                          )
        print('   - radius TE hub section  [m]    = %7.2e' % (r_TE_H)                                          )
        print('   - Tip chord dimension    [m]    = %7.2e' % (x_TE_T - x_LE_T)                                            )
        print('   - Hub chord dimension    [m]    = %7.2e' % (x_TE_H - x_LE_H)                                            )
    print(''                                                                                               )
    if nwave == 2:
        print('   - estimated IBPA         [°]    = %7.2f' % (ibpaT*180/np.pi)                               )
    
    print("\n End \n")
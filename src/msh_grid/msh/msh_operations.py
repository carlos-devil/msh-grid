from __future__ import annotations

from typing import TYPE_CHECKING
import os
import subprocess
import numpy as np
import pyvista as pv

from .map_operations import *

if TYPE_CHECKING:
    from .msh_class import SimModel

def align(self: SimModel, inverse: bool = False) -> None:
    """
    Align FEM and CFD blade skins using PCA pre-alignment followed by ICP.

    Parameters
    ----------
    inverse : bool, default=False
        False:
            Align FEM -> CFD.

        True:
            Align CFD -> FEM.

    Notes
    -----
    The resulting ``self.matrix`` always transforms the moving mesh
    into the target mesh coordinate system.

    Therefore:

        inverse=False -> self.matrix = FEM -> CFD
        inverse=True  -> self.matrix = CFD -> FEM
    """

    # ============================================================
    # 1. Validate input meshes
    # ============================================================

    if self.fem is None:
        raise RuntimeError("FEM mesh has not been loaded.")

    if self.cfd is None:
        raise RuntimeError("CFD mesh has not been loaded.")

    fem_skin = self.fem.skin
    cfd_skin = self.cfd.pv_cfd_skin_pr

    if fem_skin is None:
        raise RuntimeError("FEM skin has not been loaded.")

    if cfd_skin is None:
        raise RuntimeError("CFD skin has not been loaded.")

    # ============================================================
    # 2. Define moving and target meshes
    # ============================================================

    if inverse:
        moving = cfd_skin
        target = fem_skin

        moving_name = "CFD"
        target_name = "FEM"

    else:
        moving = fem_skin
        target = cfd_skin

        moving_name = "FEM"
        target_name = "CFD"

    print(
        f"\n -> Starting automatic alignment: "
        f"{moving_name} skin -> {target_name} skin"
    )

    # ============================================================
    # 3. Prepare surfaces
    # ============================================================

    moving = (
        moving
        .extract_surface(algorithm="dataset_surface")
        .clean()
    )

    target = (
        target
        .extract_surface(algorithm="dataset_surface")
        .clean()
    )

    if moving.n_points < 3:
        raise RuntimeError(
            f"{moving_name} skin contains too few points for PCA."
        )

    if target.n_points < 3:
        raise RuntimeError(
            f"{target_name} skin contains too few points for PCA."
        )
    print(f" -> CFD skin points = {self.cfd.skin.n_points}")
    print(f" -> FEM skin points = {self.fem.skin.n_points}")
    print(" -> Starting PCA pre-alignment + ICP")

    # ============================================================
    # 4. PCA
    # ============================================================

    def compute_pca(mesh: pv.DataSet):
        """Return centroid, eigenvectors and eigenvalues."""

        points = np.asarray(mesh.points)

        centroid = points.mean(axis=0)

        centered = points - centroid

        covariance = np.cov(
            centered,
            rowvar=False,
        )

        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        # Largest variance -> first axis
        order = np.argsort(eigenvalues)[::-1]

        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        return centroid, eigenvectors, eigenvalues

    moving_centroid, moving_axes, moving_values = compute_pca(moving)
    target_centroid, target_axes, target_values = compute_pca(target)

    # ============================================================
    # 5. Make PCA coordinate systems right-handed
    # ============================================================

    # PCA eigenvectors have arbitrary signs. Ensure both bases
    # are proper rotation bases.
    if np.linalg.det(moving_axes) < 0:
        moving_axes[:, 2] *= -1

    if np.linalg.det(target_axes) < 0:
        target_axes[:, 2] *= -1

    # ============================================================
    # 6. Resolve PCA 180-degree ambiguities
    # ============================================================

    # The following four combinations preserve a proper rotation:
    #
    # [+,+,+]
    # [-,-,+]
    # [-,+,-]
    # [+,-,-]

    flips = np.array(
        [
            [1, 1, 1],
            [-1, -1, 1],
            [-1, 1, -1],
            [1, -1, -1],
        ],
        dtype=float,
    )

    best_distance = np.inf
    best_pre_matrix = np.eye(4)

    target_points = np.asarray(target.points)

    for flip in flips:

        candidate_axes = moving_axes * flip

        # Moving -> target rotation
        rotation = target_axes @ candidate_axes.T

        # Moving centroid -> target centroid
        translation = (
            target_centroid
            - rotation @ moving_centroid
        )

        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation

        # Temporarily transform only the points needed for
        # the inexpensive coarse distance check.
        transformed_points = (
            moving.points @ rotation.T
            + translation
        )

        # Closest target points.
        # PyVista's find_closest_cell is robust for arbitrary
        # target surface topology.
        temp = pv.PolyData(transformed_points)

        _, closest_points = target.find_closest_cell(
            temp.points,
            return_closest_point=True,
        )

        distance = np.mean(
            np.linalg.norm(
                temp.points - closest_points,
                axis=1,
            )
        )

        if distance < best_distance:
            best_distance = distance
            best_pre_matrix = transform

    print(
        f" -> Best PCA pre-alignment mean distance = "
        f"{best_distance:.6g}"
    )

    # ============================================================
    # 7. Apply PCA pre-alignment
    # ============================================================

    moving_pre = moving.transform(
        best_pre_matrix,
        inplace=False,
    )

    # ============================================================
    # 8. Extract geometric features for ICP
    # ============================================================

    def extract_alignment_features(
        surface: pv.PolyData,
        n_slices: int = 100,
        tip_radius_ratio: float = 0.95,
        normal_z_threshold: float = 0.70,
        duplicate_tolerance: float = 1e-5,
    ) -> pv.PolyData:
        """
        Extract characteristic points from the moving blade.

        Features:
        - X extrema from Z slices
        - Open boundary points
        - Blade-tip boundary points
        """

        surface = (
            surface
            .extract_surface(algorithm="dataset_surface")
            .clean()
        )

        feature_sets = []

        # --------------------------------------------------------
        # A. Boundary points
        # --------------------------------------------------------

        boundary = surface.extract_feature_edges(
            boundary_edges=True,
            feature_edges=False,
            manifold_edges=False,
            non_manifold_edges=False,
        )

        if boundary.n_points:
            feature_sets.append(
                np.asarray(boundary.points)
            )

        # --------------------------------------------------------
        # B. X extrema along Z slices
        # --------------------------------------------------------

        z_min = surface.bounds[4]
        z_max = surface.bounds[5]

        if z_max > z_min:

            z_positions = np.linspace(
                z_min,
                z_max,
                n_slices,
            )

            slice_features = []

            for z in z_positions:

                contour = surface.slice(
                    normal="z",
                    origin=(0.0, 0.0, z),
                )

                if contour.n_points == 0:
                    continue

                points = np.asarray(contour.points)

                slice_features.append(
                    points[np.argmin(points[:, 0])]
                )

                slice_features.append(
                    points[np.argmax(points[:, 0])]
                )

            if slice_features:
                feature_sets.append(
                    np.asarray(slice_features)
                )

        # --------------------------------------------------------
        # C. Blade tip
        # --------------------------------------------------------

        tip_surface = surface.compute_normals(
            cell_normals=True,
            point_normals=False,
            auto_orient_normals=True,
        )

        normals = tip_surface.cell_data["Normals"]
        centers = tip_surface.cell_centers().points

        # Radial distance in Y-Z plane
        radius = np.hypot(
            centers[:, 1],
            centers[:, 2],
        )

        if radius.size:

            max_radius = radius.max()
            radius_threshold = (
                tip_radius_ratio * max_radius
            )

            tip_mask = (
                (normals[:, 2] > normal_z_threshold)
                & (radius > radius_threshold)
            )

            if np.any(tip_mask):

                tip_cells = tip_surface.extract_cells(
                    tip_mask
                )

                tip_edges = tip_cells.extract_feature_edges(
                    boundary_edges=True,
                    feature_edges=False,
                    manifold_edges=False,
                    non_manifold_edges=False,
                )

                if tip_edges.n_points:
                    feature_sets.append(
                        np.asarray(tip_edges.points)
                    )

        # --------------------------------------------------------
        # D. Combine and remove duplicates
        # --------------------------------------------------------

        if not feature_sets:
            return pv.PolyData()

        points = np.vstack(feature_sets)

        # Much faster than:
        #
        # for point:
        #     any(np.allclose(...))
        #
        # Quantization gives an efficient tolerance-based
        # duplicate removal.
        if duplicate_tolerance > 0:

            quantized = np.round(
                points / duplicate_tolerance
            ).astype(np.int64)

            _, unique_indices = np.unique(
                quantized,
                axis=0,
                return_index=True,
            )

            points = points[
                np.sort(unique_indices)
            ]

        return pv.PolyData(points)

    if not inverse:
        moving_pre = extract_alignment_features(
            moving_pre
        )

        if moving_pre.n_points == 0:
            raise RuntimeError(
                f"No alignment features could be extracted "
                f"from {moving_name} skin."
            )
        LP_ICP = moving_pre.n_points
    
    else:
        target = extract_alignment_features(
            target
        )

        if target.n_points == 0:
            raise RuntimeError(
                f"No alignment features could be extracted "
                f"from {target} skin."
            )
        LP_ICP = target.n_points

    print(
        f" -> ICP landmark points = "
        f"{LP_ICP}"
    )

    # ============================================================
    # 9. Final ICP
    # ============================================================

    overlap = moving_pre.align(
        target,
        max_landmarks=LP_ICP,
        max_iterations=self.maxIt,
        max_mean_distance=self.maxMd,
        return_matrix=True,
    )

    icp_matrix = overlap[1]

    # Total transform:
    #
    # moving
    #   ↓
    # PCA pre-alignment
    #   ↓
    # ICP
    #   ↓
    # target
    #
    total_matrix = (
        icp_matrix @ best_pre_matrix
    )

    self.matrix = total_matrix

    # ============================================================
    # 10. Transform the original moving mesh
    # ============================================================

    # switch back to full surface
    # ---------------------------
    if inverse: moving = self.cfd.skin; target = self.fem.skin
    else      : target = self.cfd.skin; moving = self.fem.skin

    moving_aligned = moving.transform(
        total_matrix,
        inplace=False,
    )

    # Compute mean distance: moving -> target
    # ============================================================

    _, closest_points = target.find_closest_cell(
        moving_aligned.points,
        return_closest_point=True,
    )

    distances = np.linalg.norm(
        moving_aligned.points - closest_points,
        axis=1,
    )

    mean_distance = np.mean(distances)
    max_distance = np.max(distances)
    rms_distance = np.sqrt(np.mean(distances**2))

    print(
        f"\n -> Mean distance {moving_name} -> {target_name}: "
        f"{mean_distance:.6e}"
    )

    print(
        f" -> RMS distance: "
        f"{rms_distance:.6e}"
    )

    print(
        f" -> Maximum distance: "
        f"{max_distance:.6e}"
    )

    # ============================================================
    # 11. Save matrix
    # ============================================================

    matrix_name = (
        "CFDtoFEM.mat"
        if inverse
        else "FEMtoCFD.mat"
    )

    matrix_path = (os.path.join(
        self.spath,
        matrix_name) 
    if inverse

    else os.path.join(
        self.fpath,
        matrix_name))

    np.savetxt(
        matrix_path,
        total_matrix,
        fmt="%.12f",
        delimiter="    ",
    )

    # ============================================================
    # 12. Visualization
    # ============================================================

    plotter = pv.Plotter()

    if inverse:

        plotter.add_mesh(
            self.cfd.skin,
            ambient=0.7,
            opacity=0.4,
            color="green",
            label="Original CFD",
        )

        plotter.add_mesh(
            self.fem.skin,
            ambient=0.7,
            opacity=0.7,
            color="gray",
            label="Original FEM",
        )

        plotter.add_mesh(
            moving_aligned,
            ambient=0.7,
            opacity=0.25,
            color="red",
            label="Aligned CFD",
        )

    else:

        plotter.add_mesh(
            self.cfd.skin,
            ambient=0.7,
            opacity=0.4,
            color="green",
            label="Original CFD",
        )

        plotter.add_mesh(
            self.fem.skin,
            ambient=0.7,
            opacity=0.2,
            color="gray",
            label="Original FEM",
        )

        plotter.add_mesh(
            moving_aligned,
            ambient=0.7,
            opacity=0.25,
            color="red",
            label="Aligned FEM",
        )

    plotter.add_legend()
    plotter.show_axes()
    plotter.show()
    plotter.close()

    print(
        f"\n -> Alignment complete: "
        f"{moving_name} -> {target_name}"
    )

    print(
        f"\n -> Transformation matrix "
        f"'{matrix_name}'"
    )

    print(total_matrix)

    print(
        f"\n -> Saved transformation matrix to:\n"
        f"    {matrix_path}"
    )

def load_matrix(self: SimModel, cs):
    if cs == 2:
        mtx = os.path.join(self.fpath, 'FEMtoCFD.mat')
        if not os.path.isfile(mtx):
            outMes = ' E: Cannot find FEMtoCFD matrix' 
            raise Exception(outMes)
        R = np.loadtxt(mtx)
    
    elif cs == 1:
        mtx = os.path.join(self.spath, 'CFDtoFEM.mat')
        if not os.path.isfile(mtx):
            outMes = ' E: Cannot find CFDtoFEM matrix' 
            raise Exception(outMes)
        R = np.loadtxt(mtx)

    return R

def solid_to_fluid(self: SimModel):
    
    print("  > Start solid to fluid mapping", "cpl_log")
    cs = 2

    # retrieve alignment Matrix
    # -------------------------
    if self.matrix is None:
        self.matrix = load_matrix(self, cs)
        R = self.matrix

    # rot Solid nodes and align to CFD ones
    # -------------------------------------
    if self.fem.pv_fem_skin is None:
        raise RuntimeError("FEM mesh skin has not been loaded.")

    sblade = self.fem.pv_fem_skin.points
    sblade = np.column_stack((sblade, np.ones(sblade.shape[0])))
    rot_FEM = sblade @ R.T
    skin_rot = rot_FEM[:,0:3]
    
    # save rot dim coupling blade position
    # ------------------------------------
    self.fem.pv_fem_skin_rot = skin_rot
    
    # save rotated solid cloud to file 
    # --------------------------------
    print(" -> save aligned FEM skin to FEM_blade_skin_rot.csv")
    fmt = '%1.6e', '%1.6e', '%1.6e'
    np.savetxt(os.path.join(self.fpath, 'FEM_blade_skin_rot.csv'), skin_rot, fmt=fmt, delimiter=' , ')

    # run local fortMap and redirect o to log/err
    # -------------------------------------------
    log = os.path.join(self.fpath,'fortMap_s2f_log.txt')
    err = os.path.join(self.fpath,'fortMap_s2f_err.txt')
    log_out = open(log, "w")
    err_out = open(err, "w")
    subprocess.run(["fortMap",  str(cs), "1", str(self.nn_map_sf), str(self.p_sf), str(self.checks_sf)], cwd=self.fpath ,stdout=log_out,stderr=err_out)
    log_out.close()
    err_out.close()

def compute_Transfer(self: SimModel, cs: int = None):

    # retireve connenctivity file from fortMap
    # ----------------------------------------
    if cs == 1: filenn = os.path.join(self.spath, 'fs_nn.dat')
    if cs == 2: filenn = os.path.join(self.fpath, 'sf_nn.dat')

    if cs == 1: filedd = os.path.join(self.spath, 'fs_dd.dat')
    if cs == 2: filedd = os.path.join(self.fpath, 'sf_dd.dat')

    if not os.path.isfile(filenn):
        outMes = ' E: cannot trasfer file ' + filenn + ' \n Bye!\n'
        raise Exception(outMes)

    if not os.path.isfile(filedd):
        outMes = ' E: cannot trasfer file ' + filedd + ' \n Bye!\n'
        raise Exception(outMes)
    
    # # retrieve FEM obj from cpl class
    # # -------------------------------
    FEM = self.fem.pv_fem_skin.copy()
    FEM = FEM.extract_surface(algorithm='dataset_surface')

    # if cpl.avp_map:

    #     FEM = FEM.compute_normals(
    #     cell_normals=True, 
    #     point_normals=False, 
    #     auto_orient_normals=True,
    #     consistent_normals=True,
    #     )

    FEM.transform(self.matrix, transform_all_input_vectors=False, inplace = True)

    # retrieve CFD pressure field  from cpl class
    # -------------------------------------------
    if cs == 1: 
        mdata = cpl.cfd_pres
        # retrieve CFD obj from cpl class 
        # -------------------------------
        CFD = cpl.pv_cfd_skin.copy()
        # 
        cpl.stream.emit('--> computing solid pressure via IDW...', "cpl_log")
        # 
    
    # retrieve rotated displacements from cpl class
    # ---------------------------------------------
    if cs == 2:

        # rotated also the dislacement field 
        # ----------------------------------
        disp = self.fem.pv_fem_skin["Dixyz"]

        # rot displacements before transfer
        # ---------------------------------
        R = self.matrix
        R3 = R[:3, :3]
        rot_disp = disp @ R3.T

        # save rot dim coupling displacements
        # -----------------------------------
        mdata = rot_disp

        # retrieve CFD obj from cpl class
        # -------------------------------
        CFD = self.cfd.pv_cfd_skin.copy()
        
        print('--> computing fluid displacements via IDW...')

    if cs == 1:
        
        if not cpl.avp_map:

            mtest = nn_mapping(filenn, filedd, mdata, cs)
#   
        elif cpl.sep_map:
            
            if cpl.sep_map:

                cpl.stream.emit('--> computing solid pressure via Separated Side Area Projection...', "cpl_log")

                mapped_fem = mp.map_pressure_by_separated_sides(
                    self,
                    # self.cpl.rec_map, 
                    source_mesh=CFD, 
                    dest_mesh=FEM, 
                    data_arr = cpl.cfd_pres, 
                    array_name="Press", 
                )

                mtest = mapped_fem.cell_data['Press']

        else: 
            print("select at least one Advanced Mapping Option")
            return

    if cs == 2: mtest = nn_mapping(self, mdata, cs)
    
    if cs == 1:

        CFD.cell_data["Press"] = cpl.cfd_pres

        cpl.fem_pres = mtest
        FEM.cell_data['Press'] = cpl.fem_pres

        cpl.pv_fem_skin = FEM.copy()

        # -----------------------
        # if subdivide map data back on orignal surface
        # ---------------------------------------------
        if cpl.sub_msh > 0:

            # Assuming 'fem' is the original mesh and 'sub_fem' is the subdivided mesh 
            # with the 'pressure' scalar array
            ori_fem = cpl.pv_fem_skin_or_sur.copy()
            ori_fem.transform(cpl.matrix, inplace=True)

            # retrieve FEM obj from cpl class
            # -------------------------------
            # FEM = cpl.pv_fem_skin_sub.copy()
            # FEM.transform(cpl.matrix, inplace = True)

            sub_fem = FEM.copy()
            # 1. Compute the area of each subdivided cell
            # This automatically calculates and adds an 'Area' array to cell_data
            sub_fem = sub_fem.compute_cell_sizes()

            sub_areas = sub_fem.cell_data['Area']
            sub_pressures = sub_fem.cell_data['Press']

            # 2. Map subdivided cells to their original parent cells
            # Extract the XYZ coordinates of the subdivided cell centers
            sub_centers = sub_fem.cell_centers().points

            # find_containing_cell efficiently finds which 'fem' cell encloses each point.
            # It returns the parent cell ID, or -1 if the point falls completely outside.
            parent_ids = ori_fem.find_containing_cell(sub_centers)

            # 3. Filter out any unmapped points (Safety Check)
            valid_mask = parent_ids >= 0
            valid_parent_ids = parent_ids[valid_mask]
            valid_areas = sub_areas[valid_mask]
            valid_pressures = sub_pressures[valid_mask]

            # 4. Perform the Area-Weighted Average
            # Calculate (Pressure * Area) for each valid child cell
            weighted_pressure = valid_pressures * valid_areas

            # Group by parent ID and sum the (Pressure * Area)
            sum_weighted_pressures = np.bincount(
                valid_parent_ids, 
                weights=weighted_pressure, 
                minlength=ori_fem.n_cells
            )

            # Group by parent ID and sum the (Area)
            sum_areas = np.bincount(
                valid_parent_ids, 
                weights=valid_areas, 
                minlength=ori_fem.n_cells
            )

            # Avoid division by zero warnings for parent cells that caught 0 children
            safe_areas = np.where(sum_areas == 0, 1.0, sum_areas)

            # Calculate final area-weighted average
            area_weighted_average = sum_weighted_pressures / safe_areas

            # 1. Create boolean masks to separate cells that got data from cells that didn't
            missing_mask = sum_areas == 0
            valid_mask = sum_areas > 0

            # Only run the search if there are actually missing cells
            if np.any(missing_mask):

                # 2. Get the XYZ coordinates of all FEM cell centers
                fem_centers = ori_fem.cell_centers().points

                # 3. Separate the centers into 'valid' and 'missing' groups
                valid_centers = fem_centers[valid_mask]
                missing_centers = fem_centers[missing_mask]
                
                tree = KDTree(valid_centers.astype(np.float64))

                # 5. Query the tree
                # pykdtree.query returns (distances, indices) just like scipy
                distances, nearest_valid_indices = tree.query(missing_centers.astype(np.float64), k=1)

                # 4. Build a spatial KDTree using only the valid cell centers
                # tree = KDTree(valid_centers)

                # 5. For every missing center, query the tree for the 1 nearest valid center
                # This returns the array indices of those nearest neighbors
                # distances, nearest_valid_indices = tree.query(missing_centers, k=1)

                # 6. Isolate the valid pressures
                valid_pressures = area_weighted_average[valid_mask]

                # 7. Map those valid pressures into the missing slots using the queried indices
                area_weighted_average[missing_mask] = valid_pressures[nearest_valid_indices]

            # 5. Assign the new values back to the original mesh
            ori_fem.cell_data['Press'] = area_weighted_average

            # finally save original FEM skin
            # ------------------------------
            cpl.pv_fem_skin = ori_fem.copy()
            cpl.fem_pres = ori_fem.cell_data['Press']

        # check for tip surface in FEM
        # ----------------------------
        cpl.pv_fem_skin = \
        cpl.pv_fem_skin.compute_normals(cell_normals=True, 
                                        point_normals=False, 
                                        auto_orient_normals=True,
                                        consistent_normals=True,
                                        )
        
        # filter normal w z comp > 70%
        # ----------------------------
        z_normals = cpl.pv_fem_skin.cell_data['Normals'][:, 2]
        mask_normals = z_normals > 0.7
    
        # get cell center coordinates
        # ---------------------------
        centers = cpl.pv_fem_skin.cell_centers().points

        # extract y and z coordinates
        # ---------------------------
        y_coords = centers[:, 1]
        z_coords = centers[:, 2]

        # calculate the radial distance in the zy plane
        # ---------------------------------------------
        radii = np.sqrt(y_coords**2 + z_coords**2)

        # find the maximum radius of the blade
        # ------------------------------------
        max_radius = np.max(radii)

        # define min radius trehsold
        # --------------------------
        tip_threshold = 0.95 * max_radius

        # filter for point with r > treshold
        # ----------------------------------
        mask_radius = radii > tip_threshold

        # combine the z normal and r masks
        # --------------------------------
        combined_mask = mask_normals & mask_radius

        # assign zero pressure to this cell
        # ---------------------------------
        cpl.pv_fem_skin.cell_data['Press'][combined_mask] = 0
        cpl.fem_pres = cpl.pv_fem_skin.cell_data['Press']
        
        # send data to ui plot
        # --------------------
        self.plot_update_fem_multi.emit(cpl.pv_fem_skin, CFD, 'map')

        # # save cpl FEM skin w read Pressure and mapped Displ to vtk
        # # ---------------------------------------------------------
        cpl.stream.emit('-> save FEM blade_fem_??.vtk ...', 'cpl_log')
        if cpl.it != None:

            bld = ('blade_fem_{:02d}.vtk'.format(cpl.it))
            vtk = os.path.join(cpl.sapath, bld)
        else: 
            vtk = os.path.join(cpl.spath, "orig", 'blade_fem.vtk')

        cpl.pv_fem_skin.save(vtk)

    if cs == 2:
        
        # align FEM skin to CFD one
        # -------------------------
        # FEM.transform(cpl.matrix, inplace=True)
        
        # save absolute blade skin displacements
        # --------------------------------------
        # cpl.cfd_disp = mtest

        # add also mapped disp to pyvista obj
        # -----------------------------------
        self.cfd.pv_cfd_skin['Dixyz'] = mtest
        self.cfd.pv_cfd_skin['Displ'] = np.linalg.norm(mtest, axis=1)

        pl = pv.Plotter(shape=(1,2))
        pl.subplot(0, 0)
        pl.add_title('1st Order FEM Skin', font='courier', color='k', font_size=9)
        pl.add_mesh(mSurf_fo,scalars="Press",show_edges=True, n_colors=32,cmap='rainbow', edge_opacity=0.4)
    
        # send data to ui plot
        # --------------------
        # CFD['Displ'] = np.linalg.norm(mtest, axis=1)
        # # self.plot_update_cfd_multi.emit(FEM, CFD)

        # # save cpl CFD skin w read Pressure and mapped Displ to vtk
        # # ---------------------------------------------------------
        # cpl.stream.emit('-> save CFD blade_cfd_??.vtk ...', 'cpl_log')
        # if cpl.it != None:

        #     bld = ('blade_cfd_{:02d}.vtk'.format(cpl.it))
        #     vtk = os.path.join(cpl.fapath, bld)
        # else: 
        #     vtk = os.path.join(cpl.fpath, "orig", 'blade_cfd.vtk')

        # cpl.pv_cfd_skin_or.save(vtk)

    if cs == 1 and True:
        
        # for debug porpouse 
        # # ----------------
        
        CFD = CFD.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=True)

        centers = cpl.pv_fem_skin.cell_centers()
        points = centers.points
        
        filtered_points = points[combined_mask]
        if len(filtered_points) > 0:

            filtered_normals = cpl.pv_fem_skin.cell_data['Normals'][combined_mask]
            arrow_src = pv.PolyData(filtered_points)
            arrow_src["Normals"] = filtered_normals
            arrows = arrow_src.glyph(
                orient="Normals",
                scale=False,   # keep arrows same size
                factor=0.001    # adjust size as needed
            )

        CFD.cell_data['force'] = (
        CFD.cell_data['Press'][:, None] * CFD.cell_data['Normals']
        )

        f = cpl.pv_fem_skin.cell_data['Normals']

        if np.isnan(f).any():
            print("found nan value in Normals field")
            print("Where?", np.where(np.isnan(f)))

        f = cpl.pv_fem_skin.cell_data['Press']

        if np.isnan(f).any():
            print("found nan value in Press field")
            print("Where?", np.where(np.isnan(f)))

        cpl.pv_fem_skin.cell_data['force'] = (
        cpl.pv_fem_skin.cell_data['Press'][:, None] * cpl.pv_fem_skin.cell_data['Normals']
        )

        cfd_force = CFD.integrate_data()
        fem_force = cpl.pv_fem_skin.integrate_data()
    
        f = cpl.pv_fem_skin.cell_data['force']

        if np.isnan(f).any():
            print("found nan value in force field")
            print("Where?", np.where(np.isnan(f)))

        cpl.stream.emit(f"{'':10s} {'fx':>12s} {'fy':>12s} {'fz':>12s}", "cpl_log")

        cf = cfd_force['force'][0]
        ff = fem_force['force'][0]

        cpl.stream.emit(f"{'cfd_force':10s} {cf[0]:12.6f} {cf[1]:12.6f} {cf[2]:12.6f}", "cpl_log")
        cpl.stream.emit(f"{'fem_force':10s} {ff[0]:12.6f} {ff[1]:12.6f} {ff[2]:12.6f}", "cpl_log")

        cfd_p = float(CFD.integrate_data()['Press'][0])
        fem_p = float(cpl.pv_fem_skin.integrate_data()['Press'][0])

        cpl.stream.emit("\n", "cpl_log")
        cpl.stream.emit(f"{'':12s} {'Integral(Press)':>20s}", "cpl_log")
        cpl.stream.emit(f"{'CFD':12s} {cfd_p:20.6f}", "cpl_log")
        cpl.stream.emit(f"{'FEM':12s} {fem_p:20.6f}", "cpl_log")
        cpl.stream.emit("\n\n", "cpl_log")
        # # ----------------
        # for debug porpouse 

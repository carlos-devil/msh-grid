from __future__ import annotations

from typing import TYPE_CHECKING
import os

import numpy as np
import pyvista as pv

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

    moving_features = extract_alignment_features(
        moving_pre
    )

    if moving_features.n_points == 0:
        raise RuntimeError(
            f"No alignment features could be extracted "
            f"from {moving_name} skin."
        )

    print(
        f" -> ICP landmark points = "
        f"{moving_features.n_points}"
    )

    # ============================================================
    # 9. Final ICP
    # ============================================================

    overlap = moving_features.align(
        target,
        max_landmarks=moving_features.n_points,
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

    matrix_path = os.path.join(
        self.fpath,
        matrix_name,
    )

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
            opacity=0.2,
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

def align_2(self: SimModel, inverse):
    # ============================================================
    # 9. Stage 1 - Landmark ICP
    # ============================================================
    #
    # First ICP uses the characteristic blade points extracted
    # above. This provides a robust geometric alignment.
    #
    # moving_features:
    #     characteristic points from the moving blade
    #
    # target:
    #     complete target surface
    # ============================================================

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

    print("\n -> Stage 1: Landmark ICP")
    moving_features = extract_alignment_features(
        moving_pre
    )

    if moving_features.n_points == 0:
        raise RuntimeError(
            f"No alignment features could be extracted "
            f"from {moving_name} skin."
        )
    
    landmark_overlap = moving_features.align(
        target,
        max_landmarks=self.maxLm,
        max_iterations=self.maxIt,
        max_mean_distance=self.maxMd,
        return_matrix=True,
    )

    landmark_matrix = landmark_overlap[1]

    # Total transform up to this point:
    #
    # original moving mesh
    #        ↓
    #    PCA matrix
    #        ↓
    # landmark ICP
    #
    matrix_stage1 = landmark_matrix @ best_pre_matrix

    moving_stage1 = moving.transform(
        matrix_stage1,
        inplace=False,
    )

    print(
        " -> Landmark ICP completed"
    )


    # ============================================================
    # 10. Stage 2 - Full Surface ICP
    # ============================================================
    #
    # Refine the alignment using the complete moving surface.
    #
    # This is important because the landmark ICP only minimizes
    # the distance of the extracted feature points.
    #
    # The full surface ICP now minimizes the actual surface
    # mismatch.
    # ============================================================

    print("\n -> Stage 2: Full Surface ICP")

    # Make sure both are clean PolyData surfaces.
    moving_surface = (
        moving_stage1
        .extract_surface(algorithm="dataset_surface")
        .clean()
    )

    target_surface = (
        target
        .extract_surface(algorithm="dataset_surface")
        .clean()
    )

    # ------------------------------------------------------------
    # Full surface ICP parameters
    # ------------------------------------------------------------
    #
    # Use separate parameters from the landmark ICP if desired.
    #
    # Recommended:
    #
    #   max_surface_iterations:
    #       relatively small because the PCA + landmark ICP
    #       already provides a good initial guess.
    #
    #   max_surface_distance:
    #       use the same tolerance as the original ICP or
    #       a slightly tighter value.
    #
    # ------------------------------------------------------------

    max_surface_iterations = max(
        20,
        self.maxIt // 2,
    )

    max_surface_distance = self.maxMd

    surface_overlap = moving_surface.align(
        target_surface,
        max_landmarks=min(
            self.maxLm,
            moving_surface.n_points,
        ),
        max_iterations=max_surface_iterations,
        max_mean_distance=max_surface_distance,
        return_matrix=True,
    )

    surface_matrix = surface_overlap[1]

    # Final transformation:
    #
    # original moving
    #       ↓
    #      PCA
    #       ↓
    # landmark ICP
    #       ↓
    # surface ICP
    #       ↓
    # target
    #
    matrix_final = (
        surface_matrix
        @ matrix_stage1
    )

    self.matrix = matrix_final

    moving_aligned = moving.transform(
        matrix_final,
        inplace=False,
    )

    print(
        " -> Full surface ICP completed"
    )


    # ============================================================
    # 11. Mesh-to-Mesh Distance Evaluation
    # ============================================================

    def mean_surface_distance(
        source: pv.PolyData,
        destination: pv.PolyData,
    ) -> float:
        """
        Mean point-to-surface distance.

        Every point of `source` is projected onto the closest
        location of `destination`.
        """

        _, closest_points = destination.find_closest_cell(
            source.points,
            return_closest_point=True,
        )

        distances = np.linalg.norm(
            source.points - closest_points,
            axis=1,
        )

        return float(np.mean(distances))


    # Moving -> Target
    moving_to_target = mean_surface_distance(
        moving_aligned,
        target_surface,
    )

    # Target -> Moving
    target_to_moving = mean_surface_distance(
        target_surface,
        moving_aligned,
    )

    # Symmetric mean distance
    symmetric_mean_distance = (
        moving_to_target +
        target_to_moving
    ) / 2.0


    # RMS distance
    def rms_surface_distance(
        source: pv.PolyData,
        destination: pv.PolyData,
    ) -> float:

        _, closest_points = destination.find_closest_cell(
            source.points,
            return_closest_point=True,
        )

        distances = np.linalg.norm(
            source.points - closest_points,
            axis=1,
        )

        return float(
            np.sqrt(np.mean(distances ** 2))
        )


    moving_to_target_rms = rms_surface_distance(
        moving_aligned,
        target_surface,
    )

    target_to_moving_rms = rms_surface_distance(
        target_surface,
        moving_aligned,
    )

    symmetric_rms_distance = (
        moving_to_target_rms +
        target_to_moving_rms
    ) / 2.0


    # Maximum distance
    def max_surface_distance(
        source: pv.PolyData,
        destination: pv.PolyData,
    ) -> float:

        _, closest_points = destination.find_closest_cell(
            source.points,
            return_closest_point=True,
        )

        distances = np.linalg.norm(
            source.points - closest_points,
            axis=1,
        )

        return float(np.max(distances))


    moving_to_target_max = max_surface_distance(
        moving_aligned,
        target_surface,
    )

    target_to_moving_max = max_surface_distance(
        target_surface,
        moving_aligned,
    )

    symmetric_max_distance = max(
        moving_to_target_max,
        target_to_moving_max,
    )


    # ============================================================
    # 12. Print Alignment Quality
    # ============================================================

    print("\n -> Final alignment quality")
    print(
        f"    {moving_name} -> {target_name} mean : "
        f"{moving_to_target:.6e}"
    )

    print(
        f"    {target_name} -> {moving_name} mean : "
        f"{target_to_moving:.6e}"
    )

    print(
        f"    Symmetric mean distance              : "
        f"{symmetric_mean_distance:.6e}"
    )

    print(
        f"    Symmetric RMS distance               : "
        f"{symmetric_rms_distance:.6e}"
    )

    print(
        f"    Symmetric maximum distance           : "
        f"{symmetric_max_distance:.6e}"
    )


    # ============================================================
    # 13. Save Alignment Results
    # ============================================================

    matrix_name = (
        "CFDtoFEM.mat"
        if inverse
        else "FEMtoCFD.mat"
    )

    matrix_path = os.path.join(
        self.fpath,
        matrix_name,
    )

    np.savetxt(
        matrix_path,
        matrix_final,
        fmt="%.12f",
        delimiter="    ",
    )

    print(
        f"\n -> Transformation matrix saved to:"
        f"\n    {matrix_path}"
    )


    # ============================================================
    # 14. Visualization
    # ============================================================

    plotter = pv.Plotter()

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
        label=f"Aligned {moving_name}",
    )

    plotter.add_legend()
    plotter.show_axes()
    plotter.show()
    plotter.close()


    # ============================================================
    # 15. Return useful results
    # ============================================================

    return {
        "matrix": matrix_final,
        "mean_distance": symmetric_mean_distance,
        "rms_distance": symmetric_rms_distance,
        "max_distance": symmetric_max_distance,
        "moving_to_target": moving_to_target,
        "target_to_moving": target_to_moving,
    }


def align_old(self: SimModel, inverse):
    """By default align FEM skin over CFD one. Use inverse=True for opposite alignment"""

    if self.fem is None:
        raise RuntimeError("FEM mesh has not been loaded.")

    if self.cfd is None:
        raise RuntimeError("CFD mesh has not been loaded.")

    fem_skin = self.fem.skin
    cfd_skin = self.cfd.pv_cfd_skin_pr

    print("start auto overlapping: FEM skin over CFD one... ")

    CFD = cfd_skin
    FEM = fem_skin

    FEM_pca = FEM.copy()
    FEM_pca = FEM_pca.extract_surface(algorithm='dataset_surface')
    FEM_pca = FEM_pca.clean()

    CFD = CFD.extract_surface(algorithm='dataset_surface')

    # print("\n -> CFD skin cells number =" + str(self.cfd.skin))
    # print(" -> FEM skin cells number ="   + str(self.fem.skin))
    print("\n -> Start PCA Pre-Alignment + ICP"               )

    # =========================================== #
    # 2. Extract Points and Centroids             #
    # =========================================== #
    pts_CFD = CFD.points
    pts_FEM = FEM_pca.points

    cent_CFD = np.mean(pts_CFD, axis=0)
    cent_FEM = np.mean(pts_FEM, axis=0)

    # =========================================== #
    # 3. Compute PCA (Principal Components)       #
    # =========================================== #
    cov_CFD = np.cov(pts_CFD - cent_CFD, rowvar=False)
    cov_FEM = np.cov(pts_FEM - cent_FEM, rowvar=False)

    val_CFD, vec_CFD = np.linalg.eigh(cov_CFD)
    val_FEM, vec_FEM = np.linalg.eigh(cov_FEM)

    # Sort eigenvectors AND eigenvalues descending (Primary, Secondary, Tertiary axes)
    idx_CFD = np.argsort(val_CFD)[::-1]
    vec_CFD = vec_CFD[:, idx_CFD]
    val_CFD = val_CFD[idx_CFD]  # <-- Added to scale our arrows later

    idx_FEM = np.argsort(val_FEM)[::-1]
    vec_FEM = vec_FEM[:, idx_FEM]
    val_FEM = val_FEM[idx_FEM]  # <-- Added to scale our arrows later

    if np.linalg.det(vec_CFD @ vec_FEM.T) < 0:
        vec_FEM[:, 2] *= -1

    # =========================================== #
    # 4. Resolve 180-Degree Ambiguity             #
    # =========================================== #
    # PCA axes can point in opposite directions. We test the 4 valid 
    # rotational flips to find the closest rough alignment before ICP.
    flips = [
        np.array([ 1,  1,  1]), # No flip
        np.array([-1, -1,  1]), # 180 around Z
        np.array([-1,  1, -1]), # 180 around Y
        np.array([ 1, -1, -1])  # 180 around X
    ]

    best_dist = float('inf')
    best_pre_matrix = np.eye(4)
    best_FEM_pre = None

    for flip in flips:
        # Flip the FEM eigenvectors
        vec_FEM_flipped = vec_FEM * flip

        # Rotation matrix from FEM to CFD
        R_flip = vec_CFD @ vec_FEM_flipped.T

        # Build 4x4 Transformation: Translate FEM to origin -> Rotate -> Translate to CFD
        T_matrix = np.eye(4)
        T_matrix[:3, :3] = R_flip
        T_matrix[:3, 3] = cent_CFD - (R_flip @ cent_FEM)

        # Apply temporary transform
        FEM_temp = FEM_pca.transform(T_matrix, inplace=False)

        # Fast distance check (bypassing ICP)
        _, closest_pts = FEM_temp.find_closest_cell(CFD.points, return_closest_point=True)
        dist = np.mean(np.linalg.norm(CFD.points - closest_pts, axis=1))

        if dist < best_dist:
            best_dist = dist
            best_pre_matrix = T_matrix
            best_FEM_pre = FEM_temp

    # 1. Prepare the clean surface mesh
    surface = best_FEM_pre.copy().clean().extract_surface(algorithm='dataset_surface')

    # 2. Extract raw 3D boundary points directly from the mesh edges
    boundary_wireframe = surface.extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False
    )
    raw_boundary_points = boundary_wireframe.points if boundary_wireframe.n_points > 0 else np.empty((0, 3))

    # 3. Define the Z-axis span ranges
    z_min, z_max = surface.bounds[4], surface.bounds[5]
    z_positions = np.linspace(z_min, z_max, 100)

    # Master list to hold all unique features
    all_feature_points = []

    # 4. Slice the main surface and collect the X extremes
    for z in z_positions:
        contour_slice = surface.slice(normal='z', origin=(0, 0, z))

        if contour_slice.n_points > 0:
            pts = contour_slice.points

            idx_min_x = np.argmin(pts[:, 0])
            idx_max_x = np.argmax(pts[:, 0])

            all_feature_points.append(pts[idx_min_x])
            all_feature_points.append(pts[idx_max_x])

    # 5. Just add the raw boundary points, skipping any that are already tracked
    for b_pt in raw_boundary_points:
        # Check if this boundary point matches any point currently in our master list
        is_duplicate = any(np.allclose(b_pt, e_pt, atol=1e-5) for e_pt in all_feature_points)

        if not is_duplicate:
            all_feature_points.append(b_pt)

    # check for tip surface in FEM
    # ----------------------------
    FEM_pte_al = FEM.transform(best_pre_matrix, inplace=False)
    FEM_pte_al = FEM_pte_al.extract_surface(algorithm='dataset_surface')
    FEM_pte_al = FEM_pte_al.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=True)

    # filter normal w z comp > 70%
    # ----------------------------
    z_normals = FEM_pte_al.cell_data['Normals'][:, 2]
    mask_normals = z_normals > 0.7

    # get cell center coordinates
    # ---------------------------
    centers = FEM_pte_al.cell_centers().points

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

    # extract the cells matching the mask
    # -----------------------------------
    # extract_cells accepts a boolean array matching the number of cells
    tip_cells = FEM_pte_al.extract_cells(combined_mask)

    # extract the boundary edges
    # --------------------------
    # 1. .extract_surface() converts the unstructured grid subset to PolyData
    # 2. .extract_feature_edges() with boundary_edges=True isolates the perimeter
    tip_edges = tip_cells.extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False
    )

    raw_tip_points = tip_edges.points if tip_edges.n_points > 0 else np.empty((0, 3))

    # 5. Just add the raw boundary points, skipping any that are already tracked
    for t_pt in raw_tip_points:
        # Check if this boundary point matches any point currently in our master list
        is_duplicate = any(np.allclose(t_pt, e_pt, atol=1e-5) for e_pt in all_feature_points)

        if not is_duplicate:
            all_feature_points.append(t_pt)

    # 6. Create exactly ONE consolidated PolyData object
    combined_edges = pv.PolyData(np.array(all_feature_points)) if all_feature_points else pv.PolyData()

    # pl = pv.Plotter()
    # pl.add_mesh(surface, color='white', opacity=0.25)
    # if combined_edges.n_points > 0:
    #     pl.add_mesh(
    #         combined_edges, 
    #         color='cyan', 
    #         point_size=10, 
    #         render_points_as_spheres=True, 
    #         label="X Extremes & Direct Boundary Points"
    #     )
    # pl.add_legend()
    # pl.show()

    # =========================================== #
    # 5. Final ICP Alignment (Runs ONCE)          #
    # =========================================== #
    maxLm = self.maxLm
    maxIt = self.maxIt
    maxMd = self.maxMd

    # Run PyVista's ICP on the perfectly pre-aligned mesh
    overlap = combined_edges.align(CFD, max_landmarks=maxLm, max_iterations=maxIt, max_mean_distance=maxMd, return_matrix=True)

    # The final transformation is the ICP matrix multiplied by the PCA pre-alignment matrix
    Rmatrix_final = overlap[1] @ best_pre_matrix

    # save alignment matrix
    # ---------------------
    self.matrix = Rmatrix_final

    # 6. Visualization with PCA Axes              #
    # =========================================== #
    # # --- Helper function to draw PCA axes ---
    def add_pca_axes(plotter, centroid, vectors, values, prefix=""):
        # Colors: Red = Primary (Longest), Green = Secondary, Blue = Tertiary (Shortest)
        colors = ['red', 'green', 'blue'] 

        for i in range(3):
            direction = vectors[:, i]
            # Scale the arrow by the square root of the variance (standard deviation)
            # Multiply by a factor (e.g., 2.0 or 3.0) so it sticks out of the mesh boundaries
            length = np.sqrt(values[i]) * 3.0 

            arrow = pv.Arrow(start=centroid, direction=direction, scale=length)
            plotter.add_mesh(arrow, color=colors[i])

    # # Draw the axes for both the CFD and the original FEM grids
    # add_pca_axes(pl, cent_CFD, vec_CFD, val_CFD, "CFD")
    # add_pca_axes(pl, cent_FEM, vec_FEM, val_FEM, "FEM")

    FEM_al = self.fem.skin.transform(self.matrix, inplace=False)
    # Compute mean distance: moving -> target
    # ============================================================

    _, closest_points = self.cfd.skin.find_closest_cell(
        FEM_al.points,
        return_closest_point=True,
    )

    distances = np.linalg.norm(
        FEM_al.points - closest_points,
        axis=1,
    )

    mean_distance = np.mean(distances)
    max_distance = np.max(distances)
    rms_distance = np.sqrt(np.mean(distances**2))

    print(
        f"\n -> Mean distance FEM -> CFD: "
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

    pl = pv.Plotter()

    # Plot original meshes
    # --------------------
    pl.add_mesh(self.cfd.skin , ambient=0.7, opacity=0.4, color='green',label='Original Unaligned CFD')
    pl.add_mesh(self.fem.skin , ambient=0.7, opacity=0.2, color='gray', label='Original Unaligned FEM')
    pl.add_mesh(FEM_al        , ambient=0.7, opacity=0.2, color='red',  label='Transformed Aligned FEM')

    pl.add_legend()
    pl.show_axes()
    pl.show()
    pl.close()

    print("\n -> Display transformation matrix 'FEMtoCFD.mat'")
    print(str(Rmatrix_final))

    print("\n -> save transformation matrix to 'FEMtoCFD.mat' in fluid path")
    fmt = '%.12f', '%.12f','%.12f', '%.12f'
    np.savetxt(os.path.join(self.fpath, 'FEMtoCFD.mat'), Rmatrix_final, fmt =fmt, delimiter = '    ')


# ============================================================
# Shared helpers (module-level, not duplicated per-method)
# ============================================================

def _compute_pca(mesh: pv.DataSet):
    """Return centroid, eigenvectors (right-handed) and eigenvalues."""

    points = np.asarray(mesh.points)
    centroid = points.mean(axis=0)
    centered = points - centroid

    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # Largest variance -> first axis
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Force a proper (right-handed) rotation basis
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1

    return centroid, eigenvectors, eigenvalues


def _resolve_pca_flip(
    moving: pv.PolyData,
    target: pv.PolyData,
    moving_centroid: np.ndarray,
    moving_axes: np.ndarray,
    target_centroid: np.ndarray,
    target_axes: np.ndarray,
    subsample: int = 200,
) -> tuple[np.ndarray, float]:
    """
    Resolve PCA 180-degree sign ambiguity by testing the 4 valid
    proper-rotation flip combinations and keeping the one that
    minimizes coarse mean point-to-surface distance.

    subsample caps how many moving points are used for the coarse
    distance check (full closest-cell queries are expensive and this
    stage only needs to pick a sign convention, not converge).
    """

    flips = np.array(
        [
            [1, 1, 1],
            [-1, -1, 1],
            [-1, 1, -1],
            [1, -1, -1],
        ],
        dtype=float,
    )

    moving_points = np.asarray(moving.points)

    if moving_points.shape[0] > subsample:
        idx = np.random.default_rng(0).choice(
            moving_points.shape[0], size=subsample, replace=False
        )
        probe_points = moving_points[idx]
    else:
        probe_points = moving_points

    best_distance = np.inf
    best_matrix = np.eye(4)

    for flip in flips:

        candidate_axes = moving_axes * flip
        rotation = target_axes @ candidate_axes.T
        translation = target_centroid - rotation @ moving_centroid

        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation

        transformed = probe_points @ rotation.T + translation

        _, closest_points = target.find_closest_cell(
            transformed,
            return_closest_point=True,
        )

        distance = np.mean(
            np.linalg.norm(transformed - closest_points, axis=1)
        )

        if distance < best_distance:
            best_distance = distance
            best_matrix = transform

    return best_matrix, best_distance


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

    surface = surface.extract_surface(algorithm="dataset_surface").clean()

    feature_sets = []

    # A. Boundary points
    boundary = surface.extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False,
    )

    if boundary.n_points:
        feature_sets.append(np.asarray(boundary.points))

    # B. X extrema along Z slices
    z_min = surface.bounds[4]
    z_max = surface.bounds[5]

    if z_max > z_min:

        z_positions = np.linspace(z_min, z_max, n_slices)
        slice_features = []

        for z in z_positions:

            contour = surface.slice(normal="z", origin=(0.0, 0.0, z))

            if contour.n_points == 0:
                continue

            points = np.asarray(contour.points)
            slice_features.append(points[np.argmin(points[:, 0])])
            slice_features.append(points[np.argmax(points[:, 0])])

        if slice_features:
            feature_sets.append(np.asarray(slice_features))

    # C. Blade tip
    tip_surface = surface.compute_normals(
        cell_normals=True,
        point_normals=False,
        auto_orient_normals=True,
    )

    normals = tip_surface.cell_data["Normals"]
    centers = tip_surface.cell_centers().points

    # Radial distance in Y-Z plane
    radius = np.hypot(centers[:, 1], centers[:, 2])

    if radius.size:

        max_radius = radius.max()
        radius_threshold = tip_radius_ratio * max_radius

        tip_mask = (
            (normals[:, 2] > normal_z_threshold)
            & (radius > radius_threshold)
        )

        if np.any(tip_mask):

            tip_cells = tip_surface.extract_cells(tip_mask)

            tip_edges = tip_cells.extract_feature_edges(
                boundary_edges=True,
                feature_edges=False,
                manifold_edges=False,
                non_manifold_edges=False,
            )

            if tip_edges.n_points:
                feature_sets.append(np.asarray(tip_edges.points))

    # D. Combine and remove duplicates (vectorized, tolerance-based)
    if not feature_sets:
        return pv.PolyData()

    points = np.vstack(feature_sets)

    if duplicate_tolerance > 0:

        quantized = np.round(points / duplicate_tolerance).astype(np.int64)

        _, unique_indices = np.unique(quantized, axis=0, return_index=True)

        points = points[np.sort(unique_indices)]

    return pv.PolyData(points)


def _rigid_transform_svd(
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """
    Kabsch/Umeyama rigid transform (no scaling) mapping `source`
    points onto corresponding `target` points in closed form.

    Returns a 4x4 homogeneous transformation matrix.
    """

    src_centroid = source.mean(axis=0)
    tgt_centroid = target.mean(axis=0)

    src_c = source - src_centroid
    tgt_c = target - tgt_centroid

    H = src_c.T @ tgt_c

    U, _, Vt = np.linalg.svd(H)

    # Reflection correction -- guarantees a proper rotation (det = +1)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])

    R = Vt.T @ D @ U.T
    t = tgt_centroid - R @ src_centroid

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T


def point_to_surface_icp(
    moving_points: np.ndarray,
    target_surface: pv.PolyData,
    max_iterations: int = 250,
    tol: float = 1e-9,
    reject_fraction: float = 0.1,
    tight_mean_distance: float | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, float, int]:
    """
    Point-to-surface ICP refinement.

    Every point of `moving_points` is projected onto the closest
    location of `target_surface` (sub-triangle accuracy via
    find_closest_cell -- not a nearest-vertex lookup), a rigid
    transform is fit in closed form (SVD), applied, and accumulated,
    iterating until the mean distance stops improving or a tight
    tolerance is reached.

    reject_fraction trims the worst-matching correspondences each
    iteration before fitting (trimmed ICP), which helps when the
    two meshes only partially overlap (e.g. blade tip / TE gaps
    between FEM and CFD discretizations).

    Parameters
    ----------
    moving_points : (N, 3) ndarray
        Points of the (already stage-1-aligned) moving surface.
    target_surface : pv.PolyData
        Target surface to project onto.
    max_iterations : int
        Hard cap on refinement iterations.
    tol : float
        Stop if the mean distance improves by less than this
        between consecutive iterations.
    reject_fraction : float
        Fraction (0-1) of worst correspondences discarded before
        each fit. 0 disables trimming.
    tight_mean_distance : float, optional
        Stop early once mean distance drops below this value. Pass
        a value tighter than the coarse landmark-stage tolerance --
        reusing that tolerance here causes the refinement stage to
        report convergence on iteration 1 if stage 1 already
        satisfied it.
    verbose : bool
        Print per-iteration progress.

    Returns
    -------
    total_matrix : (4, 4) ndarray
        Accumulated rigid transform, moving -> target.
    mean_distance : float
        Final (untrimmed) mean point-to-surface distance.
    n_iterations : int
        Number of iterations actually run.
    """

    current_points = moving_points.copy()
    total_matrix = np.eye(4)
    prev_mean = np.inf
    mean_dist = np.inf
    n_iterations = 0

    for i in range(max_iterations):

        n_iterations = i + 1

        _, closest = target_surface.find_closest_cell(
            current_points,
            return_closest_point=True,
        )

        dists = np.linalg.norm(current_points - closest, axis=1)
        mean_dist = float(np.mean(dists))

        if reject_fraction > 0:
            cutoff = np.quantile(dists, 1.0 - reject_fraction)
            keep = dists <= cutoff
        else:
            keep = np.ones(len(dists), dtype=bool)

        step_matrix = _rigid_transform_svd(current_points[keep], closest[keep])

        R = step_matrix[:3, :3]
        t = step_matrix[:3, 3]

        current_points = current_points @ R.T + t
        total_matrix = step_matrix @ total_matrix

        if verbose:
            print(f"    [surface ICP] iter {n_iterations:3d}  mean = {mean_dist:.6e}")

        if tight_mean_distance is not None and mean_dist < tight_mean_distance:
            if verbose:
                print(
                    f"    -> converged: mean distance below tolerance "
                    f"({tight_mean_distance:.2e})"
                )
            break

        if abs(prev_mean - mean_dist) < tol:
            if verbose:
                print("    -> converged: no further improvement")
            break

        prev_mean = mean_dist

    return total_matrix, mean_dist, n_iterations


def _mean_rms_max_distance(
    source: pv.PolyData,
    destination: pv.PolyData,
) -> tuple[float, float, float]:
    """Point-to-surface mean, RMS and max distance, source -> destination."""

    _, closest_points = destination.find_closest_cell(
        source.points,
        return_closest_point=True,
    )

    distances = np.linalg.norm(source.points - closest_points, axis=1)

    return (
        float(np.mean(distances)),
        float(np.sqrt(np.mean(distances ** 2))),
        float(np.max(distances)),
    )


# ============================================================
# Main entry point
# ============================================================

def align_3(
    self: SimModel,
    inverse: bool = False,
    visualize: bool = True,
    refine_tol_factor: float = 1,
    reject_fraction: float = 0,
) -> dict:
    """
    Align FEM and CFD blade skins using PCA pre-alignment, a coarse
    landmark ICP, and a custom full-surface point-to-surface ICP
    refinement.

    Pipeline
    --------
        PCA pre-alignment
              |
        landmark ICP            (pv.PolyData.align, coarse gate)
              |
        point-to-surface ICP    (custom, minimizes mean point-to-
                                  surface distance over ALL points,
                                  not a landmark subsample)
              |
        final matrix

    Parameters
    ----------
    inverse : bool, default=False
        False: align FEM -> CFD.
        True:  align CFD -> FEM.
    visualize : bool, default=True
        Show the PyVista comparison plot. Set False for headless /
        batch / HPC runs -- plotter.show() blocks without a display.
    refine_tol_factor : float, default=0.1
        The point-to-surface refinement stage stops early once its
        mean distance drops below `self.maxMd * refine_tol_factor`.
        Deliberately tighter than the coarse landmark tolerance
        (self.maxMd) so the refinement stage can't trivially
        "converge" on iteration 1 just because stage 1 already
        satisfied the coarser threshold.
    reject_fraction : float, default=0.1
        Fraction of worst point-to-surface correspondences trimmed
        each refinement iteration (trimmed ICP), for robustness
        against partial overlap (e.g. blade tip / TE mesh gaps).

    Notes
    -----
    self.matrix always transforms the moving mesh into the target
    mesh coordinate system:

        inverse=False -> self.matrix = FEM -> CFD
        inverse=True  -> self.matrix = CFD -> FEM

    Returns
    -------
    dict with keys: matrix, mean_distance, rms_distance, max_distance,
    moving_to_target, target_to_moving, refine_iterations.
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
    #    (kept consistent throughout -- no later switch to a
    #    different attribute such as self.cfd.skin)
    # ============================================================

    if inverse:
        moving, target = cfd_skin, fem_skin
        moving_name, target_name = "CFD", "FEM"
    else:
        moving, target = fem_skin, cfd_skin
        moving_name, target_name = "FEM", "CFD"

    print(f"\n -> Starting automatic alignment: {moving_name} skin -> {target_name} skin")

    # ============================================================
    # 3. Prepare surfaces
    # ============================================================

    moving = moving.extract_surface(algorithm="dataset_surface").clean()
    target = target.extract_surface(algorithm="dataset_surface").clean()

    if moving.n_points < 3:
        raise RuntimeError(f"{moving_name} skin contains too few points for PCA.")

    if target.n_points < 3:
        raise RuntimeError(f"{target_name} skin contains too few points for PCA.")

    print(" -> Starting PCA pre-alignment + two-stage ICP")

    # ============================================================
    # 4. PCA pre-alignment (with 180-degree ambiguity resolution)
    # ============================================================

    moving_centroid, moving_axes, _ = _compute_pca(moving)
    target_centroid, target_axes, _ = _compute_pca(target)

    best_pre_matrix, best_distance = _resolve_pca_flip(
        moving, target,
        moving_centroid, moving_axes,
        target_centroid, target_axes,
    )

    print(f" -> Best PCA pre-alignment mean distance = {best_distance:.6g}")

    moving_pre = moving.transform(best_pre_matrix, inplace=False)

    # ============================================================
    # 5. Stage 1 -- Landmark ICP (coarse gate)
    # ============================================================

    print("\n -> Stage 1: Landmark ICP")

    moving_features = extract_alignment_features(moving_pre)

    if moving_features.n_points == 0:
        raise RuntimeError(f"No alignment features could be extracted from {moving_name} skin.")

    p = pv.Plotter()
    p.add_mesh(moving_features, show_edges=True, lighting=False)
    p.add_mesh(target,     show_edges=True, lighting=False)

    p.show_axes()
    p.show()
    p.close()


    print(f" -> ICP landmark points = {moving_features.n_points}")

    landmark_overlap = moving_features.align(
        target,
        max_landmarks=self.maxLm,
        max_iterations=self.maxIt,
        max_mean_distance=self.maxMd,
        return_matrix=True,
    )

    landmark_matrix = landmark_overlap[1]

    # original moving -> PCA -> landmark ICP
    matrix_stage1 = landmark_matrix @ best_pre_matrix

    moving_stage1 = moving.transform(matrix_stage1, inplace=False)

    print(" -> Landmark ICP completed")

    # ============================================================
    # 6. Stage 2 -- Full-surface point-to-surface ICP (custom)
    #
    # Uses ALL points of the moving surface (not a landmark
    # subsample) and projects onto the true target surface (via
    # find_closest_cell, sub-triangle accuracy) rather than
    # VTK's internal nearest-vertex landmark correspondence.
    # ============================================================

    print("\n -> Stage 2: Full Surface ICP (point-to-surface)")

    moving_surface = moving_stage1.extract_surface(algorithm="dataset_surface").clean()
    target_surface = target.extract_surface(algorithm="dataset_surface").clean()

    # Tighter than the coarse landmark tolerance on purpose --
    # otherwise this stage can "converge" on iteration 1 simply
    # because stage 1 already satisfied self.maxMd.
    tight_tol = self.maxMd * refine_tol_factor

    surface_matrix, refined_mean_distance, refine_iterations = point_to_surface_icp(
        moving_surface.points,
        target_surface,
        max_iterations=max(200, self.maxIt),
        tol=1e-9,
        reject_fraction=reject_fraction,
        tight_mean_distance=tight_tol,
        verbose=True,
    )

    # original moving -> PCA -> landmark ICP -> surface ICP
    matrix_final = surface_matrix @ matrix_stage1

    self.matrix = matrix_final

    moving_aligned = moving.transform(matrix_final, inplace=False)

    print(" -> Full surface ICP completed")

    # ============================================================
    # 7. Mesh-to-mesh distance evaluation (symmetric)
    # ============================================================

    moving_to_target_mean, moving_to_target_rms, moving_to_target_max = (
        _mean_rms_max_distance(moving_aligned, target_surface)
    )

    target_to_moving_mean, target_to_moving_rms, target_to_moving_max = (
        _mean_rms_max_distance(target_surface, moving_aligned)
    )

    symmetric_mean_distance = (moving_to_target_mean + target_to_moving_mean) / 2.0
    symmetric_rms_distance = (moving_to_target_rms + target_to_moving_rms) / 2.0
    symmetric_max_distance = max(moving_to_target_max, target_to_moving_max)

    print("\n -> Final alignment quality")
    print(f"    {moving_name} -> {target_name} mean : {moving_to_target_mean:.6e}")
    print(f"    {target_name} -> {moving_name} mean : {target_to_moving_mean:.6e}")
    print(f"    Symmetric mean distance              : {symmetric_mean_distance:.6e}")
    print(f"    Symmetric RMS distance               : {symmetric_rms_distance:.6e}")
    print(f"    Symmetric maximum distance           : {symmetric_max_distance:.6e}")

    if symmetric_mean_distance > self.maxMd:
        print(
            f"\n -> WARNING: symmetric mean distance "
            f"({symmetric_mean_distance:.6e}) exceeds self.maxMd "
            f"({self.maxMd:.6e}). Alignment may not have converged "
            f"cleanly -- inspect the visualization before trusting "
            f"this transform."
        )

    # ============================================================
    # 8. Save transformation matrix
    # ============================================================

    matrix_name = "CFDtoFEM.mat" if inverse else "FEMtoCFD.mat"
    matrix_path = os.path.join(self.fpath, matrix_name)

    np.savetxt(matrix_path, matrix_final, fmt="%.12f", delimiter="    ")

    print(f"\n -> Transformation matrix '{matrix_name}'")
    print(matrix_final)
    print(f"\n -> Saved transformation matrix to:\n    {matrix_path}")

    # ============================================================
    # 9. Visualization (optional -- skip on headless/HPC runs)
    # ============================================================

    if visualize:

        plotter = pv.Plotter()

        plotter.add_mesh(
            self.cfd.skin, ambient=0.7, opacity=0.4, color="green",
            label="Original CFD",
        )

        plotter.add_mesh(
            self.fem.skin, ambient=0.7, opacity=0.2, color="gray",
            label="Original FEM",
        )

        plotter.add_mesh(
            moving_aligned, ambient=0.7, opacity=0.25, color="red",
            label=f"Aligned {moving_name}",
        )

        plotter.add_legend()
        plotter.show_axes()
        plotter.show()
        plotter.close()

    print(f"\n -> Alignment complete: {moving_name} -> {target_name}")

    # ============================================================
    # 10. Return structured results
    # ============================================================

    return {
        "matrix": matrix_final,
        "mean_distance": symmetric_mean_distance,
        "rms_distance": symmetric_rms_distance,
        "max_distance": symmetric_max_distance,
        "moving_to_target": moving_to_target_mean,
        "target_to_moving": target_to_moving_mean,
        "refine_iterations": refine_iterations,
    }
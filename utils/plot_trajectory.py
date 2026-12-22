import os
from pathlib import Path

import numpy as np
import pyvista as pv







pv.OFF_SCREEN = True
from scipy.spatial.transform import Rotation as R


def triad_actor(position, R, scale=0.2):
    pass
    arrows = []
    colors = ["red", "green", "blue"]
    for i in range(3):
        vec = R[:, i] * scale
        arrow = pv.Arrow(
            start=position,
            direction=vec,
            tip_length=0.2,
            tip_radius=0.03,
            shaft_radius=0.01,
        )
        arrows.append((arrow, colors[i]))
    return arrows


def animation_fun(
    est: np.ndarray,
    targ: np.ndarray,
    str_name: str,
    fps: int,
    save_path: Path = Path("."),
):
    pass
    assert est.shape == targ.shape
    channels = est.shape[0]
    T = est.shape[1]

    
    if channels < 3:
        pos_pad = np.zeros((3 - channels, T))
        est_pos_3d = np.vstack([est[:channels], pos_pad])
        targ_pos_3d = np.vstack([targ[:channels], pos_pad])
    else:
        est_pos_3d = est[:3]
        targ_pos_3d = targ[:3]

    
    est_pos = est_pos_3d.T
    targ_pos = targ_pos_3d.T

    
    pv.OFF_SCREEN = True
    plotter = pv.Plotter(off_screen=True)
    plotter.set_background("white")

    
    all_points = np.vstack([est_pos, targ_pos])
    mins = all_points.min(0) - 1
    maxs = all_points.max(0) + 1
    bounds = [mins[0], maxs[0], mins[1], maxs[1], mins[2], maxs[2]]

    
    plotter.set_focus(
        [(mins[0] + maxs[0]) / 2, (mins[1] + maxs[1]) / 2, (mins[2] + maxs[2]) / 2]
    )
    
    enter = [(mins[0] + maxs[0]) / 2, (mins[1] + maxs[1]) / 2, (mins[2] + maxs[2]) / 2]
    range_xy = max(maxs[0] - mins[0], maxs[1] - mins[1])
    range_z = maxs[2] - mins[2]
    
    margin = max(range_xy, range_z)
    camera_height = maxs[2] + range_xy + margin
    plotter.set_position([enter[0], enter[1], camera_height])
    plotter.set_viewup([0, 1, 0])  
    plotter.show_bounds(bounds=bounds, grid=True, all_edges=True)

    
    est_line = pv.PolyData(est_pos[:1])
    plotter.add_mesh(est_line, color="red", line_width=3, label="Estimate")

    targ_line = pv.PolyData(targ_pos[:1])
    plotter.add_mesh(targ_line, color="blue", line_width=3, label="Target")

    
    plotter.add_legend()
    triad_actors = []

    def update_frame(i):
        nonlocal triad_actors

        n = i + 1
        est_line.points = est_pos[:n]
        est_line.lines = np.hstack([n, np.arange(n)])
        targ_line.points = targ_pos[:n]
        targ_line.lines = np.hstack([n, np.arange(n)])

        
        for act in triad_actors:
            plotter.remove_actor(act)
        triad_actors = []

        
        if channels == 6:
            for data, color in zip(
                [est, targ], ["red", "blue"]
            ):  
                z_axis = data[3:, i]
                z_axis_norm = np.linalg.norm(z_axis)

                
                if z_axis_norm < 1e-6:
                    
                    rotation_matrix = np.eye(3)
                else:
                    z_axis_normalized = z_axis / z_axis_norm

                    try:
                        
                        rotation = R.align_vectors([z_axis_normalized], [[0, 0, 1]])[0]
                        rotation_matrix = rotation.as_matrix()
                    except (ValueError, RuntimeError):
                        
                        rotation_matrix = np.eye(3)

                pos_3d = data[:3, i]
                arrows = triad_actor(pos_3d, rotation_matrix, scale=0.2)
                for arrow, arrow_color in arrows:
                    triad_actors.append(plotter.add_mesh(arrow, color=arrow_color))

        
        pos_error = np.linalg.norm(est_pos[i] - targ_pos[i])
        plotter.add_text(
            f"{str_name}\nFrame {i+1}/{T}\nError: {pos_error:.3f} m",
            position="upper_left",
            font_size=12,
            name="title",
            font="times",
        )

    
    save_path.mkdir(parents=True, exist_ok=True)
    movie_path = save_path / f"{str_name}.mp4"
    plotter.open_movie(str(movie_path), framerate=fps)

    for i in range(T):
        update_frame(i)
        plotter.write_frame()

    
    
    
    
    last_frame_path = save_path / f"{str_name}_last_frame.png"
    plotter.screenshot(str(last_frame_path))

    plotter.close()
    return movie_path



if __name__ == "__main__":
    
    
    
    
    
    
    
    
    
    
    
    
    

    
    
    
    
    
    
    
    
    
    import torch

    root = Path(
        "./logs_diffusionSpectrum3D/diffusion_hybrid/version_0/testing/diffusion_TLIO/version_0/label_TLIO/datasets_TLIO_tlio_golden_145820422949970"
    )
    estimates_path = root / "integral_estimates.pt"
    targets_path = root / "integral_targets.pt"
    est_integrated = torch.load(estimates_path, weights_only=False)
    targ_integrated = torch.load(targets_path, weights_only=False)
    animation_fun(
        est=est_integrated,
        targ=targ_integrated,
        str_name=root.name,
        save_path=root,
        fps=100,
    )

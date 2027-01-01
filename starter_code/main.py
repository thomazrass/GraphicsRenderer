# Thomaz Rassier, 261108988

import time

import parser
from scene import Scene
import argparse
from PIL import Image
import pathlib
from hud import HUD
import taichi as ti
import numpy as np
from controller import CameraController
from helperclasses import InspectionData
from render_settings import RenderSettings

OBJECT_TYPES = ["Sphere", "Plane", "AABox", "Mesh"]

parse = argparse.ArgumentParser()
parse.add_argument("-i", "--infile", type=str, help="Name of json file that will define the scene", required = True)
parse.add_argument("-o", "--outdir", type=str, default="out", help="directory for output files, default is ./out")
parse.add_argument('-s', '--show', action='store_true', help="Show the image in a window")
parse.add_argument('-f', '--factor', type=float, default=1.0, help="Scale factor for resolution")
parse.add_argument('-ti', '--taichi', type=str, default='cpu', help="Taichi backend 'cpu', 'vulkan', 'cuda', 'metal', cpu is default")

args = parse.parse_args()

def save_image( image: ti.Vector.field, scene_file_name: str, outdir_name: str ):
        img = image.to_numpy()
        
        # remove the path and extension from scene file, put it in outdir with png extension
        outdir = pathlib.Path(outdir_name)
        outdir.mkdir(exist_ok=True) # Create output directory if it doesn't exist
        fout = str(outdir / pathlib.Path(scene_file_name).stem) + ".png"
        
        print("Saving image to", fout)
        img = np.clip(img, 0, 1)           # Clamp to [0,1]
        img = np.swapaxes(img, 0, 1)       # Change shape to (H, W, 3)        
        img = np.flip(img, axis=0)         # Flip vertically (up/down)
        img_pil = Image.fromarray((img * 255).astype(np.uint8))
        img_pil.save(fout)
        
def pick_object(scene: Scene) -> InspectionData | None:
    scene.pick_object()

    hit = scene.picked_intersection[None]

    if hit.is_hit:
        material = scene.material_field[hit.mat]

        return InspectionData(
            object_type=OBJECT_TYPES[hit.object_type],
            object_id=hit.object_id,
            material_name=scene.material_names[hit.mat],
            position=tuple(hit.position),
            normal=tuple(hit.normal),
            distance=hit.t,
            reflectivity=material.reflectivity,
            transparency=material.transparency,
            ior=material.ior
        )

    return None

if __name__ == "__main__":
    
    arch = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "vulkan": ti.vulkan,
        "metal": ti.metal
    }
    
    init_opitons = {
        'arch': arch[args.taichi],
        'debug': True,
        # 'print_ir': True,
        # 'kernel_profiler': False,
        # 'verbose': False,
        # 'advanced_optimization': False,
        'log_level': ti.DEBUG  #[ti.INFO, ti.TRACE, ti.WARN, ti.ERROR, ti.CRITICAL, ti.DEBUG]
    }
    
    ti.init(**init_opitons)

    settings = RenderSettings()
    full_scene = Scene(settings)

    scene_file_name = args.infile
    parser.load_scene( scene_file_name, args.factor, full_scene )
    
    print("Scene Loaded")

    samples = full_scene.camera.samples
    
    if args.show:
        window = ti.ui.Window(
            "Graphics Renderer",
            (full_scene.camera.width, full_scene.camera.height)
        )
        
        canvas = window.get_canvas()
        gui = window.get_gui()
                
        controller = CameraController()
        hud = HUD(full_scene.camera.width, full_scene.camera.height)
        inspection_data = pick_object(full_scene)
        accumulated_spp = 0
        previous_time = None

        while window.running:
            current_time = time.perf_counter()
            dt = current_time - previous_time if previous_time is not None else 0.0
            previous_time = current_time

            was_visible = hud.inspector_visible
            for event in window.get_events(ti.ui.PRESS):
                hud.handle_key(event.key)
                
            settings_changed = False
            settings_visible = hud.visible and hud.show_settings

            if settings_visible:
                settings_changed = hud.draw_settings(gui, settings)

            camera_changed = controller.update(
                window, full_scene.camera, dt,
                allow_mouse=not settings_visible
            )
            
            if camera_changed or settings_changed:
                full_scene.iter_counter[None] = 0.0
                accumulated_spp = 0

            if hud.inspector_visible and (camera_changed or not was_visible):
                inspection_data = pick_object(full_scene)

            full_scene.render()
            canvas.set_image(full_scene.image)
            # Track samples on the host to avoid a GPU readback every frame.
            accumulated_spp += full_scene.samples_per_frame
            hud.draw(canvas, gui, inspection_data, dt, accumulated_spp, full_scene.samples_per_frame)
            window.show()
        
    else:
        if samples < 0:
            samples = 1  # just do one iteration if not showing and requesting infinite samples
            
        for iteration in range(1, samples + 1):
            full_scene.render()
            print(f"Completed {iteration} / {samples} samples per pixel")
            
    ti.profiler.print_kernel_profiler_info()

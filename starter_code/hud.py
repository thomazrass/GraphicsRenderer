import taichi as ti
from helperclasses import InspectionData
from render_settings import RenderSettings

class HUD:

    # uses normalized coordinates
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.visible = True
        self.controls_height = min(0.44, 125 / height)
        self.left_width = min(0.46, 220 / width)
        self.show_inspector = True
        self.show_performance = True
        self.elapsed = 0.0
        self.frames = 0
        self.frame_time = None
        
        self.crosshair = ti.Vector.field(2, dtype=ti.f32, shape=4)

        size = 5

        dx = size / self.width
        dy = size / self.height

        # Horizontal line
        self.crosshair[0] = [0.5 - dx/2, 0.5]
        self.crosshair[1] = [0.5 + dx/2, 0.5]

        # Vertical line
        self.crosshair[2] = [0.5, 0.5 - dy/2]
        self.crosshair[3] = [0.5, 0.5 + dy/2]
        
        self.show_settings = False

    @property
    def inspector_visible(self):
        return self.visible and self.show_inspector

    def handle_key(self, key):
        if key == 'h':
            self.visible = not self.visible
        elif key == 'i':
            self.show_inspector = not self.show_inspector
        elif key == 'p':
            self.show_performance = not self.show_performance
        elif key == 'g':
            self.show_settings = not self.show_settings

    def draw(self, canvas, gui, inspection_data: InspectionData | None,
             dt, accumulated_spp, samples_per_frame):
        # Average completed frame durations over quarter-second intervals.
        if dt > 0:
            self.frames += 1
            self.elapsed += dt
            if self.elapsed >= 0.25:
                self.frame_time = self.elapsed / self.frames
                self.elapsed = 0.0
                self.frames = 0

        if not self.visible:
            return
        self.draw_crosshair(canvas)
        self.draw_controls(gui)
        
        if self.show_inspector:
            self.draw_inspector(gui, inspection_data)
        if self.show_performance:
            self.draw_performance(gui, accumulated_spp, samples_per_frame)

    def draw_controls(self, gui):
        with gui.sub_window("Controls", 0.02, 0.02, self.left_width, self.controls_height):
            gui.text("H  Toggle All HUD")
            gui.text("I  Toggle Inspector")
            gui.text("P  Toggle Performance")
            gui.text("G  Toggle Graphics Settings")

    def draw_crosshair(self, canvas):

        thickness = 0.5

        canvas.lines(
            vertices=self.crosshair,
            width=thickness / self.height,
            color=(1.0, 1.0, 1.0)
        )
    
    @staticmethod
    def draw_checkbox(gui, label, field) -> bool:

        current_value = bool(field[None])
        new_value = gui.checkbox(label, current_value)

        if new_value != current_value:
            field[None] = int(new_value)
            return True

        return False
        
    def draw_inspector(self, gui, data: InspectionData | None):
        
        width = min(0.46, max(0.33, 265 / self.width))
        height = min(0.96, max(0.70, 270 / self.height))
        margin = 0.02

        with gui.sub_window("Inspector", 1.0 - width - margin, margin, width, height):

            if data is None:
                gui.text("No object selected")

            else:
                gui.text(f"Object: {data.object_type} #{data.object_id}")
                gui.text(f"Material: {data.material_name}")

                gui.text("")
                gui.text("GEOMETRY")

                gui.text(f"Distance: {data.distance:.2f}")
                gui.text(f"Position: {self.format_vec3(data.position)}")
                gui.text(f"Normal: {self.format_vec3(data.normal)}")

                gui.text("")
                gui.text("MATERIAL")

                gui.text(f"Reflectivity: {data.reflectivity:.2%}")
                gui.text(f"Transparency: {data.transparency:.2%}")
                gui.text(f"IOR: {data.ior:.2f}")
                
    def draw_performance(self, gui, accumulated_spp, samples_per_frame):
        top = self.controls_height + 0.04
        height = min(0.98 - top, 145 / self.height)
        rays = self.width * self.height * samples_per_frame
        
        with gui.sub_window("Performance", 0.02, top, self.left_width, height):
            
            if self.frame_time is None:
                gui.text("Measuring frame time...")
            else:
                gui.text(f"FPS: {1 / self.frame_time:.1f}")
                gui.text(f"Frame time: {1000 * self.frame_time:.2f} ms")
                
            gui.text(f"Resolution: {self.width} x {self.height}")
            gui.text(f"Samples: {accumulated_spp:,} SPP")
            gui.text(f"Primary rays/frame: {rays:,}")
            
    def draw_settings(self, gui, settings: RenderSettings) -> bool:

        changed = False

        with gui.sub_window("Graphics Settings", 0.35, 0.2, 0.3, 0.4):

            gui.text("LIGHTING")

            changed |= self.draw_checkbox(
                gui, "Shadows", settings.shadows
            )

            changed |= self.draw_checkbox(
                gui, "Reflections", settings.reflections
            )

            changed |= self.draw_checkbox(
                gui, "Refraction", settings.refraction
            )

        return changed

    @staticmethod
    def format_vec3(vector):
        x, y, z = vector
        return f"({x:.2f}, {y:.2f}, {z:.2f})"
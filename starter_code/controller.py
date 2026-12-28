import taichi as ti
import taichi.math as tm
import math

class CameraController:

    def __init__(self):
        self.movement_speed = 6.5
        self.mouse_sensitivity = 3.0
        self.last_mouse_pos = None
        self.yaw = None
        self.pitch = None

    def update(self, window, camera, dt):
        self.handle_keyboard(window, camera, dt)
        self.handle_mouse(window, camera)

    def handle_keyboard(self, window, camera, dt):
        displacement = self.movement_speed * dt
        direction = tm.vec3(0.0, 0.0, 0.0)
        forward = -camera.w[None]
        right = camera.u[None]

        if window.is_pressed('w'):
            direction += forward

        if window.is_pressed('s'):
            direction -= forward

        if window.is_pressed('a'):
            direction -= right

        if window.is_pressed('d'):
            direction += right
        
        if window.is_pressed(ti.ui.SPACE):
            direction.y += 1.0

        if window.is_pressed(ti.ui.SHIFT):
            direction.y -= 1.0

        if direction.norm() > 0:
            camera.eye_position[None] += direction.normalized() * displacement

    def handle_mouse(self, window, camera):
        if not window.is_pressed(ti.ui.LMB):
            self.last_mouse_pos = None
            return

        current_pos = window.get_cursor_pos()

        if self.last_mouse_pos is None:
            self.last_mouse_pos = current_pos
            if self.yaw is not None:
                return
            forward = -camera.w[None]
            
            # vec{f} = [ cos(theta)*cos(phi) , sin(theta) , cos(theta)*sin(phi)]
            #                      x                y                   z
            # Where:
            # - theta = pitch
            # - phi = yaw
            
            # theta = arcsin(f_y)
            # phi = atan2(f_z,f_x)

            self.yaw = math.atan2(forward.z, forward.x)
            self.pitch = math.asin(max(-1.0, min(1.0, forward.y)))
            return

        dx = current_pos[0] - self.last_mouse_pos[0]
        dy = current_pos[1] - self.last_mouse_pos[1]

        self.last_mouse_pos = current_pos
        
        pitch_limit = math.radians(89)
        
        self.yaw += dx * self.mouse_sensitivity
        self.pitch += dy * self.mouse_sensitivity
        self.pitch = max(-pitch_limit, min(pitch_limit, self.pitch))
        
        # vec{f} = [ cos(theta)*cos(phi) , sin(theta) , cos(theta)*sin(phi)]
        #                      x                y                   z
        # Where:
        # - theta = pitch
        # - phi = yaw
            
        forward = tm.vec3(
            math.cos(self.pitch) * math.cos(self.yaw),
            math.sin(self.pitch),
            math.cos(self.pitch) * math.sin(self.yaw)
        )
        
        world_up = tm.vec3(0.0, 1.0, 0.0)

        w = -forward # already unit vector
        u = world_up.cross(w).normalized()
        v = w.cross(u) # cross product between 2 unit vectors is already unit vector

        camera.w[None] = w
        camera.u[None] = u
        camera.v[None] = v

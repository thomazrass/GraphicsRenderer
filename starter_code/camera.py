# Thomaz Rassier, 261108988

from helperclasses import Ray
import taichi as ti
from pyglm import glm
import taichi.math as tm

@ti.data_oriented
class Camera:
	def __init__(self, width, height, eye_position:glm.vec3, lookat:glm.vec3, up:glm.vec3, fovy, jitter:bool=False, samples:int=1, aperture_radius: float = 0.0, focus_distance: float = None) -> None:
		'''	Initialize the camera with given parameters.
		Args:
			width (int): width of the image in pixels
			height (int): height of the image in pixels
			eye_position (glm.vec3): position of the camera in world space
			lookat (glm.vec3): point the camera is looking at
			up (glm.vec3): up direction for the camera
			fovy (float): vertical field of view in degrees
			jitter (bool): whether to apply jittering within the pixel for anti-aliasing
			samples (int): number of samples per pixel for anti-aliasing
			aperture_radius (float): radius of the camera's aperture for depth of field
			focus_distance (float): distance to the focus plane for depth of field
		Returns:
			None

			Note that while glm types are provided to construct the class, the 
			member variables must be of taich tm.vec3 types so that they used 
			in the create_ray Taichi function.  
		'''
		self.width = width
		self.height = height		
		self.distance_to_plane = 1.0
		self.jitter = jitter
		self.samples = samples
  
		self.aperture_radius = aperture_radius

		if focus_distance is None:
			self.focus_distance = glm.length(lookat - eye_position)
		else:
			self.focus_distance = focus_distance

		w = glm.normalize(eye_position - lookat)
		u = glm.normalize(glm.cross(up, w))
		v = glm.cross(w, u)

		aspect = width / height
		self.top = self.distance_to_plane * glm.tan(glm.radians(fovy) / 2)
		self.bottom = -self.top
		self.right = self.top * aspect
		self.left = -self.right

		self.eye_position = ti.Vector.field(3, dtype=ti.f32, shape=())
  		
    	# convert to Taichi vectors
		self.u = ti.Vector.field(3, dtype=ti.f32, shape=())
		self.v = ti.Vector.field(3, dtype=ti.f32, shape=())
		self.w = ti.Vector.field(3, dtype=ti.f32, shape=())

		self.eye_position[None] = tm.vec3(
			eye_position.x,
			eye_position.y,
			eye_position.z
		)
  
		self.u[None] = tm.vec3(u.x, u.y, u.z)
		self.v[None] = tm.vec3(v.x, v.y, v.z)
		self.w[None] = tm.vec3(w.x, w.y, w.z)

	@ti.func
	def create_ray(self, x, y) -> Ray:
		''' Create a ray going through pixel (x,y) in image space 
		Args:
			x (int): pixel x coordinate
			y (int): pixel y coordinate
		Returns:
			Ray: generated ray from camera through pixel

			If jitter is True, the ray should not go through the exact center of the
			pixel, but instead be through a random point (uniform) inthe pixel area.
		'''

		offset_x = 0.5
		offset_y = 0.5

		# random jitters
		if self.jitter:
			offset_x = ti.random(ti.f32)
			offset_y = ti.random(ti.f32)

		# pixel offsets
		s = (x + offset_x) / self.width
		t = (y + offset_y) / self.height
  
		# pixel coordinates
		pixel_u = self.left + s * (self.right - self.left)
		pixel_v = self.bottom + t * (self.top - self.bottom)

		direction = tm.normalize(pixel_u * self.u[None] + pixel_v * self.v[None] - self.distance_to_plane * self.w[None])
		origin = self.eye_position[None]

		# Depth of field
		if self.aperture_radius > 0.0:

			t_focus = (self.focus_distance / direction.dot(-self.w[None])) # focal plane
			focal_point = origin + t_focus * direction

			# sample the circular aperture
			radius = (self.aperture_radius * tm.sqrt(ti.random(ti.f32)))
			theta = 6.28318530718 * ti.random(ti.f32) # 6.28318530718 is 2*pi, full circle in radians
			lens_x = radius * tm.cos(theta)
			lens_y = radius * tm.sin(theta)

			# offset ray
			origin = (self.eye_position[None] + lens_x * self.u[None] + lens_y * self.v[None])
			direction = tm.normalize(focal_point - origin)

		# randomly sample time during the exposure
		time = ti.random(ti.f32)

		return Ray(origin, direction, time)

	@ti.func
	def create_picking_ray(self) -> Ray:
		''' Create a ray going through the center of the image space 
		Returns:
			Ray: generated ray from camera through center of image
		'''
		return Ray(self.eye_position[None], -self.w[None], 0.5)
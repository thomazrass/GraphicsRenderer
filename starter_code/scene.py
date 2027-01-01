# Thomaz Rassier, 261108988

import geometry as geom
from helperclasses import Ray, Intersection, Light, Material, refractRay
from camera import Camera
from render_settings import RenderSettings

import numpy as np
import taichi as ti
import taichi.math as tm

shadow_epsilon = 10**(-2)

@ti.data_oriented
class Scene:
    def __init__(self, settings: RenderSettings):
        self.settings = settings

        ## Allocate empty fields with default sizes    
        # Taichi does not accept a zero-length field, so we create a field of size at least one if the list is empty.
        # Moreover, different sized fields will cause recompilation when used in kernels, so minimums are set to try
        # to ensure kernel reuse.  Finally, the count fields to track the number of objects must be put into fields
        # to hide the value from the hash used for compilation caching. 
        
        self.nb_spheres = ti.field(dtype=int, shape=())        
        self.spheres = geom.Sphere.field(shape=(10))
        self.nb_planes = ti.field(dtype=int, shape=())
        self.planes = geom.Plane.field(shape=(1))
        self.nb_aaboxes = ti.field(dtype=int, shape=())
        self.aaboxes = geom.AABox.field(shape=(30))
        self.nb_meshes = ti.field(dtype=int, shape=())
        self.meshes = geom.Mesh.field(shape=(5))
        self.nb_lights = ti.field(dtype=int, shape=())
        self.lights = Light.field(shape=(5))
        self.meshes_verts = ti.Vector.field(3, shape=(10000), dtype=float)
        self.meshes_faces = ti.Vector.field(3, shape=(10000), dtype=int)

        self.samples_per_frame = 5
        self.iter_counter = ti.field(dtype=float, shape=())

        # Sizes ideally should match exactly the numpy stuff we plan to load in.
        self.texture_data = ti.Vector.field(3, dtype=ti.f32, shape=(1,256,256))
        self.texture_sizes = ti.field(ti.i32, shape=(1,2)) # could be a vector field instead

        self.material_field = Material.field(shape=(20))

        self.image = ti.Vector.field( n=3, dtype=float, shape=(512, 700) )
        
        self.environment_info = ti.Vector.field(3, dtype=ti.i32, shape=())
        self.environment_info[None] = [-1, 0, 0]
        
        self.material_names = []
        self.picked_intersection = Intersection.field(shape=())
        
    def load(
                self,
                camera: Camera,
                ambient: tm.vec3,
                texture_data: np.array, # NxWxHx3
                texture_sizes: np.array,
                materials,
                objects,
                lights,
                meshes_verts: np.array,
                meshes_faces: np.array,
            ):
        
        self.camera = camera
        self.ambient = ambient  # ambient lighting
        
        print("Texture data shape:", texture_data.shape, "field shape:", self.texture_data.shape)

        if self.texture_data.shape[2] != texture_data.shape[2] or self.texture_data.shape[1] != texture_data.shape[1] or self.texture_data.shape[0] < texture_data.shape[0]:
            print("Warning: reallocating texture_data field to match loaded textures")
            self.texture_data = ti.Vector.field(
                    3,
                    dtype=ti.f32,
                    shape=texture_data.shape[:3]
                )
        print("Texture data shape:", texture_data.shape, "field shape:", self.texture_data.shape)
        self.texture_data.from_numpy(texture_data)

        print("now doing texture sizes")
        if self.texture_sizes.shape[0] != texture_sizes.shape[0]:
            print("Warning: reallocating texture_sizes field to match loaded number of textures")
            self.texture_sizes = ti.field(ti.i32, shape=texture_sizes.shape)
        self.texture_sizes.from_numpy(texture_sizes)

        print("Doing materials")
        if len(materials) > self.material_field.shape[0]:
            print("Warning: reallocating material_field to larger size")
            self.material_field = Material.field(shape=(len(materials)))
        for i,m in enumerate(materials): self.material_field[i] = m

        self.nb_spheres[None] = len(objects["sphere"])        
        if self.nb_spheres[None] > self.spheres.shape[0]:
            print("Warning: reallocating spheres field to larger size")
            self.spheres = geom.Sphere.field(shape=(self.nb_spheres[None]))
        for i,s in enumerate(objects["sphere"]): self.spheres[i] = s
        
        self.nb_planes[None] = len(objects["plane"])
        if self.nb_planes[None] > self.planes.shape[0]:
            print("Warning: reallocating planes field to larger size")
            self.planes = geom.Plane.field(shape=(self.nb_planes[None]))
        for i,p in enumerate(objects["plane"]): self.planes[i] = p

        self.nb_aaboxes[None] = len(objects["box"])
        if self.nb_aaboxes[None] > self.aaboxes.shape[0]:
            print("Warning: reallocating aaboxes field to larger size")
            self.aaboxes = geom.AABox.field(shape=(self.nb_aaboxes[None]))
        for i,a in enumerate(objects["box"]): self.aaboxes[i] = a

        self.nb_meshes[None] = len(objects["mesh"])
        if self.nb_meshes[None] > self.meshes.shape[0]:
            print("Warning: reallocating meshes field to larger size")
            self.meshes = geom.Mesh.field(shape=(self.nb_meshes[None]))
        for i,m in enumerate(objects["mesh"]): self.meshes[i] = m

        print("done with geometry")     

        self.nb_lights[None] = len(lights)
        self.lights = Light.field(shape=max(5, self.nb_lights[None]))
        if self.nb_lights[None] > self.lights.shape[0]:
            print("Warning: reallocating lights field to larger size")
            self.lights = Light.field(shape=(self.nb_lights[None]))
        # TODO: Does this work?  it seems preferable to the for enumerate loop
        #self.lights.copy_from(lights)
        for i,l in enumerate(lights): self.lights[i] = l

        print("done with lights")

        if meshes_verts.shape[0] > 0:
            if self.meshes_verts.shape[0] != meshes_verts.shape[0]:
                self.meshes_verts = ti.Vector.field(
                    3,
                    shape=(meshes_verts.shape[0],),
                    dtype=float
                )

            self.meshes_verts.from_numpy(meshes_verts)

        if meshes_faces.shape[0] > 0:
            if self.meshes_faces.shape[0] != meshes_faces.shape[0]:
                self.meshes_faces = ti.Vector.field(
                    3,
                    shape=(meshes_faces.shape[0],),
                    dtype=int
                )

            self.meshes_faces.from_numpy(meshes_faces)

        if self.image.shape[0] != self.camera.width or self.image.shape[1] != self.camera.height:
            print("Warning: reallocating image field to match camera dimensions")
            self.image = ti.Vector.field( n=3, dtype=float, shape=(self.camera.width, self.camera.height) )

        self.iter_counter[None] = 0.0
        print("Scene loaded into Scene object.")

    @ti.kernel
    def render( self ):
        
        samples_per_frame = self.samples_per_frame
        
        self.iter_counter[None] += 1.0
        
        # for each pixel, generate and trace a ray
        for x,y in ti.ndrange(self.camera.width, self.camera.height):
                        
            # when at top right of image, it we have gone through every pixel
            if (y == x) and x%10 == 0: 
                print(".",end='')
                
            frame_colour = tm.vec3(0.0, 0.0, 0.0)
            
            for s in range(samples_per_frame):
                ray = self.camera.create_ray(x, y)
                frame_colour += self.trace_ray(ray)
                
            # we want the average value
            frame_colour /= samples_per_frame
            
            # The first sample after a camera change replaces the previous view.
            if self.iter_counter[None] == 1.0:
                self.image[x,y] = frame_colour
            else:
                self.image[x,y] += (frame_colour - self.image[x,y]) / self.iter_counter[None]
        print() # end of line after one dot per 10 rows


    @ti.func
    def intersect_scene(self, ray: Ray, t_min: float, t_max: float) -> Intersection:
        
        best = Intersection() # default is no intersection    
        
        ti.loop_config(serialize=True) 
        for i in range(self.nb_spheres[None]):
            hit = geom.intersectSphere(self.spheres[i], ray, t_min, t_max )
            
            if hit.is_hit: 
                best = hit
                best.object_type = 0 # sphere
                best.object_id = i
                t_max = hit.t # keep best hit only
            
        ti.loop_config(serialize=True) 
        for i in range(self.nb_planes[None]):
            hit = geom.intersectPlane(self.planes[i], ray, t_min, t_max )
            
            if hit.is_hit:
                best = hit
                best.object_type = 1 # plane
                best.object_id = i
                t_max = hit.t      
                      
        ti.loop_config(serialize=True) 
        for i in range(self.nb_aaboxes[None]):
            hit = geom.intersectAABox(self.aaboxes[i], ray, t_min, t_max )
            
            if hit.is_hit: 
                best = hit
                best.object_type = 2 # aabox
                best.object_id = i
                t_max = hit.t
            
        ti.loop_config(serialize=True) 
        for i in range(self.nb_meshes[None]):
            hit = geom.intersectMesh(self.meshes[i], self.meshes_verts, self.meshes_faces, ray, t_min, t_max)
            
            if hit.is_hit: 
                best = hit
                best.object_type = 3 # mesh
                best.object_id = i
                t_max = hit.t
            
        return best

    @ti.func
    def trace_ray(self, ray: Ray) -> tm.vec3:

        colour = tm.vec3(0, 0, 0)
        throughput = 1.0

        current_ray = ray

        ti.loop_config(serialize=True)
        for bounce in range(6): #max 6 bounces

            intersect = self.intersect_scene(
                current_ray,
                0.0,
                float('inf')
            )

            if not intersect.is_hit:
                colour += throughput * self.sample_environment(current_ray.direction)
                break

            material = self.material_field[intersect.mat]
            reflectivity = material.reflectivity
            transparency = material.transparency
            
            # reflections and refractions settings
            if not self.settings.reflections[None]:
                reflectivity = 0.0

            if not self.settings.refraction[None]:
                transparency = 0.0

            local_weight = 1.0 - reflectivity - transparency

            # calculate local lighting
            if local_weight > 0.0:

                local_colour = self.compute_shading(intersect, current_ray)
                colour += (throughput * local_weight * local_colour)

            # remaining contribution
            secondary_weight = reflectivity + transparency

            throughput *= secondary_weight

            if throughput < 0.001:
                break

            N = tm.normalize(intersect.normal)
            D = tm.normalize(current_ray.direction)

            new_direction = tm.vec3(0, 0, 0)

            if ti.random(ti.f32) * secondary_weight < reflectivity:

                # mirror reflection
                # R = I - 2(I * N) * N
                new_direction = tm.normalize(D - 2.0 * D.dot(N) * N)

            else:

                # refraction
                new_direction = refractRay(D, N, material.ior)

            # offset the ray on the correct side of the surface
            offset_normal = N

            if new_direction.dot(N) < 0.0:
                offset_normal = -N

            new_origin = (intersect.position + shadow_epsilon * offset_normal)
            current_ray = Ray(new_origin, new_direction, ray.time)

        return colour

    @ti.func
    def compute_shading(self, intersect: Intersection, ray: Ray) -> tm.vec3:

        sample_colour = tm.vec3(0, 0, 0)
        material = self.material_field[intersect.mat]
        kd = material.diffuse
        ks = material.specular

        if material.texture_id != -1:
            u = intersect.texture_coords.x
            v = intersect.texture_coords.y
            kd *= self.getTextureColour(material.texture_id, u, v)

        sample_colour += self.ambient * kd

        N = tm.normalize(intersect.normal)
        V = tm.normalize(-ray.direction)

        ti.loop_config(serialize=True)
        for l in range(self.nb_lights[None]):

            light = self.lights[l]

            L = tm.vec3(0, 0, 0)
            attenuation = 1.0
            light_position = light.vector

            if light.ltype == 2:

                random_u = ti.random(ti.f32) - 0.5
                random_v = ti.random(ti.f32) - 0.5

                light_position += ( random_u * light.edge_u + random_v * light.edge_v)

            # directional light
            if light.ltype == 0:
                L = tm.normalize(light.vector)

            # point light or sampled area light
            else:

                light_direction = (light_position - intersect.position)

                distance = tm.length(light_direction)
                if distance > 0.000001:

                    L = light_direction / distance

                    a = light.attenuation.x
                    b = light.attenuation.y
                    c = light.attenuation.z

                    denominator = (
                        a * distance**2
                        + b * distance
                        + c
                    )

                    if denominator > 0.0:
                        attenuation = 1.0 / denominator

            # lambertian diffuse shading
            diffuse_factor = tm.max(0.0, N.dot(L))
            if diffuse_factor > 0.0:

                diffuse = kd * diffuse_factor

                # blinn-Phong specular shading
                specular = tm.vec3(0, 0, 0)
                halfway = L + V

                if tm.length(halfway) > 0.000001:

                    H = tm.normalize(halfway)
                    specular_factor = (tm.max(0.0, N.dot(H)) ** material.shininess)
                    specular = ks * specular_factor

                light_visible = True
                if self.settings.shadows[None] != 0:
                    # shadow ray
                    shadow_origin = (intersect.position + shadow_epsilon * N)
                    shadow_direction = L
                    shadow_t_max = float('inf')

                    # point and area lights have finite distances
                    if light.ltype != 0:

                        to_light = light_position - shadow_origin
                        shadow_t_max = tm.length(to_light)

                        if shadow_t_max > 0.000001:
                            shadow_direction = to_light / shadow_t_max

                    shadow_ray = Ray(shadow_origin, shadow_direction, ray.time)

                    shadow_hit = self.intersect_scene(
                        shadow_ray,
                        0.0,
                        shadow_t_max
                    )

                    light_visible = not shadow_hit.is_hit

                if light_visible:
                    sample_colour += ((diffuse + specular) * light.colour * attenuation)

        return sample_colour
    
    @ti.func
    def sample_environment(self, direction: tm.vec3) -> tm.vec3:

        colour = tm.vec3(0, 0, 0)
        texture_id = self.environment_info[None][0]

        if texture_id >= 0:

            width = self.environment_info[None][1]
            height = self.environment_info[None][2]

            D = tm.normalize(direction)
            pi = 3.141592653589793

            # Convert direction to spherical texture coordinates
            u = 0.5 + tm.atan2(D.z, D.x) / (2.0 * pi)

            v = tm.acos(min(1.0, max(-1.0, D.y))) / pi

            # Wrap horizontal coordinate
            u = u - tm.floor(u)

            # Convert UV coordinates to pixel coordinates
            x = ti.cast(u * width, ti.i32)
            y = ti.cast(v * height, ti.i32)

            x = min(width - 1, max(0, x))
            y = min(height - 1, max(0, y))

            colour = self.texture_data[texture_id, y, x]

        return colour
    
    @ti.func
    def getTextureColour( self, texture_id: int, u: float, v: float ) -> tm.vec3:
        tex_width = self.texture_sizes[texture_id, 0]
        tex_height = self.texture_sizes[texture_id, 1]
        u = u - tm.floor(u) # wrap!
        v = v - tm.floor(v)
        x = ti.cast(u * tex_width, ti.i32) % tex_width
        y = ti.cast(v * tex_height, ti.i32) % tex_height
        return self.texture_data[texture_id,y,x]
    
    @ti.kernel
    def pick_object(self):
        ray = self.camera.create_picking_ray()

        hit = self.intersect_scene(
            ray,
            0.0,
            float('inf')
        )

        self.picked_intersection[None] = hit
    
# 1. New SimulationApp Import
from isaacsim.simulation_app import SimulationApp
simulation_app = SimulationApp({"headless": False})

# 2. Updated Core Imports (Notice the isaacsim.core.api structure)
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, GroundPlane
import isaacsim.core.utils.prims as prim_utils
import numpy as np
from pxr import UsdPhysics, Gf, Sdf, UsdGeom, UsdLux, PhysxSchema
# from isaacsim.sensors.physics.impl.effort_sensor import EffortSensor

# Initialize World
world = World()
stage = world.stage
light_prim = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/defaultLight"))
light_prim.CreateIntensityAttr(3000)
light_prim.CreateAngleAttr(0.5)
# 1. Wrap the light prim as something "Xformable" (transformable)
xformable = UsdGeom.Xformable(light_prim.GetPrim())

# 2. Add the RotateXYZ operation if it doesn't exist, then set it
# This "authors" the attribute type correctly
xform_op = xformable.AddRotateXYZOp()
xform_op.Set(Gf.Vec3f(-45, 0, 45))

ground = world.scene.add(
    GroundPlane(
        prim_path="/World/GroundPlane",
        z_position=0,
        name="visual_ground",
        # static_friction=0.5,
        # dynamic_friction=0.5,
        # restitution=0.8 # Makes things bounce a bit
    )
)


# 3. Create the Physical Components
# Base (Stationary)
base = FixedCuboid(prim_path="/World/Base", position=np.array([0, 0, 0.025]), 
                   scale=np.array([0.1, 0.1, 0.05]))
# Button (Moving)
button = DynamicCuboid(prim_path="/World/Button", position=np.array([0, 0, 0.06]), 
                       scale=np.array([0.08, 0.08, 0.02]))

# Apply ArticulationRoot to the base so the sensor can find the joint's 'effort'
# This 'claims' the button-base-joint system as an articulation
# PhysxSchema.PhysxArticulationRootAPI.Apply(base.prim)
# 4. Create the Prismatic Joint (Directly via USD Physics)
joint_path = "/World/ButtonJoint"
prismatic_joint = UsdPhysics.PrismaticJoint.Define(stage, Sdf.Path(joint_path))
prismatic_joint.CreateBody0Rel().SetTargets([base.prim_path])
prismatic_joint.CreateBody1Rel().SetTargets([button.prim_path])
prismatic_joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.025))
prismatic_joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, -0.01))

# Configure Axis and Limits
prismatic_joint.CreateAxisAttr("Z")
prismatic_joint.CreateLowerLimitAttr(-0.02) # Max travel down
prismatic_joint.CreateUpperLimitAttr(0.00)  # Max travel up

# 5. Apply the Spring (Linear Drive)
drive_api = UsdPhysics.DriveAPI.Apply(prismatic_joint.GetPrim(), "linear")
drive_api.CreateTypeAttr("force")
STIFFNESS = 1200.0
DAMPING = 40.0
REST_Z = 0.06
CLICK_THRESHOLD = 0.02  # If the button moves down by this much, it's a click
drive_api.CreateStiffnessAttr(STIFFNESS) # Spring strength
drive_api.CreateDampingAttr(DAMPING)      # Prevents jitter
drive_api.CreateTargetPositionAttr(0.035)

world.reset()

# 6. Click Detection Logic
button_was_pressed = False

print("Simulation started. Press the button in the viewport!")

counter = 0
prev_disp = 0.0
stk = []
while simulation_app.is_running():
    world.step(render=True)
    dt = world.get_physics_dt()

    current_z = button.get_world_pose()[0][2]
    disp = REST_Z - current_z
    vel = (disp - prev_disp) / dt
    prev_disp = disp
    force = STIFFNESS * disp + DAMPING * vel
    # force = np.clip(force, 0.0, MAX_FORCE)

    # current_pos = button.get_world_pose()[0] # Returns [x, y, z]
    # z_displacement = 0.06 - current_pos[2]    # Relative to starting height
    
    if disp > CLICK_THRESHOLD and not button_was_pressed:
        print("--- BUTTON CLICKED! ---")
        button_was_pressed = True
    elif disp < (CLICK_THRESHOLD * 0.5): # Reset threshold
        button_was_pressed = False
    counter = counter + 1
    if counter >= 100:
        print(f"Measured Force: {force} N")
        stk.append(force)
        counter = 0

simulation_app.close()
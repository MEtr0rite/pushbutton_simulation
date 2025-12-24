# 1. SimulationApp Launch
from isaacsim.simulation_app import SimulationApp
simulation_app = SimulationApp({"headless": False})

# 2. Imports for Isaac Sim 5.0 API
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, GroundPlane
from isaacsim.sensors.physics.impl.effort_sensor import EffortSensor
import isaacsim.core.utils.prims as prim_utils
from pxr import UsdPhysics, Gf, Sdf, UsdGeom, UsdLux, PhysxSchema
import numpy as np

# Initialize World and Stage
world = World()
stage = world.stage

# 3. Environment: Lighting and Ground
# Distant Light (Sun)
light_prim = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/defaultLight"))
light_prim.CreateIntensityAttr(3000)
xformable = UsdGeom.Xformable(light_prim.GetPrim())
xformable.AddRotateXYZOp().Set(Gf.Vec3f(-45, 0, 45))

# Ground Plane
world.scene.add(GroundPlane(prim_path="/World/GroundPlane", z_position=0))

root_path = "/World/ButtonSystem"
root_xform = UsdGeom.Xform.Define(stage, Sdf.Path(root_path))
# UsdPhysics.ArticulationRootAPI.Apply(base.prim)

# 4. Create the Physical Components
# Base: Stationary on the ground
base = FixedCuboid(
    prim_path=f"{root_path}/Base", 
    position=np.array([0, 0, 0.025]), # Half-height up so bottom is at Z=0
    scale=np.array([0.1, 0.1, 0.05]),
    color=np.array([0.2, 0.2, 0.2])
)

# Button: Floating above the base
button = DynamicCuboid(
    prim_path=f"{root_path}/Button", 
    position=np.array([0, 0, 0.06]), # 0.06m above the )base top
    scale=np.array([0.08, 0.08, 0.02]),
    color=np.array([0.2, 0.2, 0.2])
)
from isaacsim.core.api.materials import PreviewSurface

# create a dark-red glass visual material
green_material = PreviewSurface(
    prim_path="/World/material/green_material",  # path to the material prim to create
    name="green_material",
    color=np.array([0.0, 1.0, 0.0])
)
red_material = PreviewSurface(
    prim_path="/World/material/red_material",  # path to the material prim to create
    name="red_material",
    color=np.array([1.0, 0.0, 0.0])
)

button.apply_visual_material(red_material)

# UsdPhysics.ArticulationRootAPI.Apply(root_xform.GetPrim())
# UsdPhysics.RigidBodyAPI.Apply(base.prim)
# UsdPhysics.RigidBodyAPI.Apply(button.prim)

# 5. D6 Joint: Hard Constraints for Manual Dragging
joint_path = f"{root_path}/linearZ"
prismatic_joint = UsdPhysics.PrismaticJoint.Define(stage, Sdf.Path(joint_path))
prismatic_joint.CreateBody0Rel().SetTargets([base.prim_path])
prismatic_joint.CreateBody1Rel().SetTargets([button.prim_path])

prismatic_joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.025))
prismatic_joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, -0.01))
# Configure Axis and Limits
prismatic_joint.CreateAxisAttr("Z")
prismatic_joint.CreateLowerLimitAttr(0.015) # Max travel down
prismatic_joint.CreateUpperLimitAttr(0.035)  # Max travel up

# 5. Apply the Spring (Linear Drive)
drive_api = UsdPhysics.DriveAPI.Apply(prismatic_joint.GetPrim(), "linear")
drive_api.CreateTypeAttr("force")    # Prevents jitter
drive_api.CreateStiffnessAttr(1200.0) # Spring strength
drive_api.CreateDampingAttr(40.0)      # Motion resistance
drive_api.CreateTargetPositionAttr(0.035)

# 5. Solver Tuning - Essential to keep Prismatic limits "stiff"
# root_rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(root_xform.GetPrim())
# button_rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(button.prim)
# base_rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(base.prim)
# button_rb_api.CreateSleepThresholdAttr(0.0)
# base_rb_api.CreateSleepThresholdAttr(0.0)
# button.prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int, False).Set(64)

world.reset()
world.step(render=False)
force_sensor = EffortSensor(
    prim_path=joint_path,
    sensor_period=0, # Every physics step
    enabled=True
)
world.step(render=False)
force_sensor.initialize()
world.step(render=False)
print(joint_path)
print(force_sensor.dof_names)
print(force_sensor.dof_name)
print(force_sensor.dof_properties)


REST_Z = 0.06
CLICK_THRESHOLD = 0.02
button_was_pressed = False

print("Simulation started. Try dragging the button or dropping objects on it!")
# simulation_app.close()

counter = 0


while simulation_app.is_running():
    world.step(render=True)
    counter = counter + 1
    # Logic: Get displacement and force
    current_z = button.get_world_pose()[0][2]
    displacement = REST_Z - current_z
    
    # Read Force from sensor
    sensor_reading = force_sensor.get_sensor_reading(use_latest_data=True)
    force_value = abs(sensor_reading.value) if sensor_reading else 0.0
    if counter >= 100:
        print(f"--- Force: {force_value}N ---")
        counter = 0

    # Click Feedback
    if displacement > CLICK_THRESHOLD:
        if not button_was_pressed:
            print(f"--- CLICKED! Force: {force_value:.2f}N ---")
            button.apply_visual_material(green_material)
            button_was_pressed = True
    else:
        if button_was_pressed:
            button.apply_visual_material(red_material)
            button_was_pressed = False

simulation_app.close()
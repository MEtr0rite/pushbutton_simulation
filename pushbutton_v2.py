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
UsdPhysics.ArticulationRootAPI.Apply(root_xform.GetPrim())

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
    position=np.array([0, 0, 0.06]), # 0.06m above the base top
    scale=np.array([0.08, 0.08, 0.02]),
    color=np.array([1, 0, 0])
)

# 5. D6 Joint: Hard Constraints for Manual Dragging
joint_path = f"{root_path}/ButtonJoint"
d6_joint = UsdPhysics.Joint.Define(stage, Sdf.Path(joint_path))
d6_joint.CreateBody0Rel().SetTargets([base.prim_path])
d6_joint.CreateBody1Rel().SetTargets([button.prim_path])
# Apply the PhysxJointAPI to enable D6 specific features
physx_joint_api = PhysxSchema.PhysxJointAPI.Apply(d6_joint.GetPrim())

def lock_axis(prim, attr_name, state="locked"):
    attr = prim.CreateAttribute(f"physxJoint:{attr_name}:motion", Sdf.ValueTypeNames.Token, False)
    attr.Set(state)

lock_axis(d6_joint.GetPrim(), "linear:x", "locked")
lock_axis(d6_joint.GetPrim(), "linear:y", "locked")
lock_axis(d6_joint.GetPrim(), "linear:z", "limited")
lock_axis(d6_joint.GetPrim(), "angular:x", "locked")
lock_axis(d6_joint.GetPrim(), "angular:y", "locked")
lock_axis(d6_joint.GetPrim(), "angular:z", "locked")
# 2. Authoring Z-Limits (The Fix for 'CreateLowAttr')
# Instead of CreateLowAttr, we create the attributes manually
def set_d6_limit(prim, axis, limit_type, value):
    # type_name should be Float for limits
    attr_name = f"physxLimit:{axis}:{limit_type}"
    attr = prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Float, False)
    attr.Set(value)

# Apply the Limit API first so the schema is recognized
PhysxSchema.PhysxLimitAPI.Apply(d6_joint.GetPrim(), "linearZ")
set_d6_limit(d6_joint.GetPrim(), "linearZ", "low", -0.01)
set_d6_limit(d6_joint.GetPrim(), "linearZ", "high", 0.05)
set_d6_limit(d6_joint.GetPrim(), "linearZ", "contactDistance", 0.005)

# 6. Linear Drive (The Spring)
# For D6, we target the "transZ" axis
drive_api = UsdPhysics.DriveAPI.Apply(d6_joint.GetPrim(), "transZ")
drive_api.CreateTypeAttr("force")
drive_api.CreateStiffnessAttr(1500.0) # Spring strength
drive_api.CreateDampingAttr(50.0)      # Motion resistance
drive_api.CreateTargetPositionAttr(0.035)

# 7. Articulation and Solver Tuning
# Enable Articulation Root to allow effort sensing
# UsdPhysics.ArticulationRootAPI.Apply(base.prim)

# Increase solver iterations to make limits "stiffer" against mouse dragging
# rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(button.prim)
# rb_api.CreateSolverPositionIterationCountAttr(64)
# rb_api.CreateSolverVelocityIterationCountAttr(16)

# 8. Sensor and Detection Setup
force_sensor = EffortSensor(
    prim_path=joint_path,
    # dof_name="linearZ",
    sensor_period=0, # Every physics step
    enabled=True
)

world.reset()
for _ in range(10):
    world.step(render=False)


REST_Z = 0.06
CLICK_THRESHOLD = 0.02
button_was_pressed = False

print("Simulation started. Try dragging the button or dropping objects on it!")

while simulation_app.is_running():
    world.step(render=True)
    
    # Logic: Get displacement and force
    current_z = button.get_world_pose()[0][2]
    displacement = REST_Z - current_z
    
    # Read Force from sensor
    sensor_reading = force_sensor.get_sensor_reading(use_latest_data=True)
    force_value = abs(sensor_reading.value) if sensor_reading else 0.0

    # Click Feedback
    if displacement > CLICK_THRESHOLD:
        if not button_was_pressed:
            print(f"--- CLICKED! Force: {force_value:.2f}N ---")
            button.set_color(np.array([0, 1, 0])) # Green
            button_was_pressed = True
    else:
        if button_was_pressed:
            button.set_color(np.array([1, 0, 0])) # Red
            button_was_pressed = False

simulation_app.close()
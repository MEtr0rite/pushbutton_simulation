from isaacsim.simulation_app import SimulationApp
simulation_app = SimulationApp({"headless": False})

import numpy as np
from isaacsim.core.prims import RigidPrim
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid, GroundPlane
from pxr import UsdPhysics, Gf, Sdf, UsdGeom, UsdLux, PhysxSchema

# -----------------------------
# World & Lighting
# -----------------------------
world = World()
stage = world.stage

light = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/Light"))
light.CreateIntensityAttr(3000)
UsdGeom.Xformable(light.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45, 0, 45))

world.scene.add(GroundPlane("/World/Ground", z_position=0))

# -----------------------------
# Button Geometry
# -----------------------------
BASE_HEIGHT   = 0.05
BUTTON_HEIGHT = 0.02

from isaacsim.core.api.objects import DynamicSphere

ball = DynamicCuboid(
    prim_path="/World/TestBall",
    name="test_ball",
    position=np.array([0.0, 0.0, 1]),   # above the button
    scale=np.array([0.05, 0.05, 0.05]),
    # radius=0.02,
    mass=0,
    color=np.array([1.0, 0.2, 0.2])
)
base = FixedCuboid(
    prim_path="/World/Base",
    position=np.array([0, 0, BASE_HEIGHT / 2]),
    scale=np.array([0.1, 0.1, BASE_HEIGHT]),
)

button = DynamicCuboid(
    prim_path="/World/Button",
    position=np.array([0, 0, 0.06]),
    scale=np.array([0.08, 0.08, BUTTON_HEIGHT]),
    mass=0.02
)
button.set_collision_enabled(True)

# -----------------------------
# Prismatic Joint (Constraint)
# -----------------------------
joint = UsdPhysics.PrismaticJoint.Define(stage, "/World/ButtonJoint")
joint.CreateBody0Rel().SetTargets([base.prim_path])
joint.CreateBody1Rel().SetTargets([button.prim_path])

# Explicit joint frames (CRITICAL)
joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, BASE_HEIGHT / 2))
joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, -BUTTON_HEIGHT / 2))
joint.CreateAxisAttr("Z")

# Motion limits (hard stopy)
SPRING_TRAVEL = BUTTON_HEIGHT
joint.CreateLowerLimitAttr(- BUTTON_HEIGHT * 1.1)
joint.CreateUpperLimitAttr(BASE_HEIGHT / 2 + BUTTON_HEIGHT / 2)

# Soft spring (drive = constraint spring)
drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
drive.CreateTypeAttr("force")
drive.CreateTargetPositionAttr(BASE_HEIGHT / 2 + BUTTON_HEIGHT / 2)
drive.CreateStiffnessAttr(1200.0)
drive.CreateDampingAttr(40.0)

button_rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(button.prim)
base_rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(base.prim)
# -----------------------------
# Force Model Parameters
# -----------------------------
SPRING_K = 1200.0
DAMPING  = 40.0
STOP_K   = 25000.0
MAX_FORCE = 100.0

CLICK_THRESHOLD  = 0.015
RELEASE_THRESHOLD = 0.008

REST_Z = button.get_world_pose()[0][2]
prev_disp = 0.0
button_pressed = False

# -----------------------------
# Helper: Force Computation
# -----------------------------
def compute_button_force(disp, vel):
    if disp <= SPRING_TRAVEL:
        return SPRING_K * disp + DAMPING * vel
    else:
        return (SPRING_K * SPRING_TRAVEL +
                STOP_K * (disp - SPRING_TRAVEL) +
                DAMPING * vel)

button_view = RigidPrim(
    prim_paths_expr="/World/Button"
)
# button_view.initialize()

# -----------------------------
# Simulation Loop
# -----------------------------
world.reset()
dt = world.get_physics_dt()

print("Spring button simulation running...")

counter = 0

while simulation_app.is_running():
    world.step(render=True)

    z = button.get_world_pose()[0][2]
    disp = REST_Z - z
    vel = (disp - prev_disp) / dt
    prev_disp = disp

    force = compute_button_force(disp, vel)
    force = np.clip(force, 0.0, MAX_FORCE)

    # Apply reaction force to the button (world Z+)
    # button_rb_api.apply_force(
        # Gf.Vec3f(0.0, 0.0, force),
        # Gf.Vec3f(*button.get_world_pose()[0])
    # )
    counter = counter + 1
    if counter >= 10:
        print(force, disp)
        counter = 0
    # button_view.apply_forces(
        # forces=np.array([[0.0, 0.0, force]]),
        # local_frame=False
        # positions=np.array([button.get_world_pose()[0]])
    # )

    # Click detection
    if disp > CLICK_THRESHOLD and not button_pressed:
        print(f"CLICK! Force = {force:.2f} N")
        button_pressed = True
    elif disp < RELEASE_THRESHOLD:
        button_pressed = False

simulation_app.close()

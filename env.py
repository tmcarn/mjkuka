import mujoco
import mujoco.viewer
import numpy as np
import mink
import time

class MockFRI:
    def __init__(self, model, data):
        self.model = model
        self.data = data

    def getMeasuredJointPosition(self):
        return self.data.qpos[:].copy()

    def setJointPosition(self, q):
        self.data.ctrl[:] = q

model = mujoco.MjModel.from_xml_path("mujoco_menagerie/kuka_iiwa_14/scene.xml")
data = mujoco.MjData(model)

fri = MockFRI(model, data)
configuration = mink.Configuration(model)

task = mink.FrameTask(
    frame_name="attachment_site",
    frame_type="site",
    position_cost=1.0,
    orientation_cost=1.0,
)

# Box definition: center, width (x), height (z)
# Box lies in the XZ plane at a fixed Y
center = np.array([0.0, 0.4, 0.4])
w, h = 0.2, 0.2  # half-widths

# Four corners of the box (in order)
corners = np.array([
    center + [-w, 0, -h],  # bottom left
    center + [ w, 0, -h],  # bottom right
    center + [ w, 0,  h],  # top right
    center + [-w, 0,  h],  # top left
])

def box_position(t, speed=2):
    """
    Interpolate smoothly around the box corners.
    t is time in seconds, speed controls how fast (full loop period = 4/speed).
    Returns a position on the box perimeter.
    """
    n = len(corners)
    # Normalized parameter [0, n)
    s = (t * speed) % n
    i = int(s)
    alpha = s - i  # fractional part between corners
    p0 = corners[i % n]
    p1 = corners[(i + 1) % n]
    # Smooth step so it eases in/out at corners
    alpha = alpha * alpha * (3 - 2 * alpha)
    return (1 - alpha) * p0 + alpha * p1

# Fixed orientation
target_rot = mink.SO3.from_matrix(np.array([
    [1,  0,  0],
    [0,  0,  1],
    [0,  -1,  0],
]))

t0 = time.time()

with mujoco.viewer.launch_passive(model, data) as v:
    while v.is_running():
        t = time.time() - t0

        # Update target position each step
        pos = box_position(t)
        target = mink.SE3.from_rotation_and_translation(target_rot, pos)
        task.set_target(target)

        # Solve IK and step
        q = fri.getMeasuredJointPosition()
        configuration.update(q)
        vel = mink.solve_ik(configuration, [task], dt=model.opt.timestep, solver="quadprog")
        new_q = q + vel * model.opt.timestep
        fri.setJointPosition(new_q)
        mujoco.mj_step(model, data)
        v.sync()
        time.sleep(model.opt.timestep * 1)
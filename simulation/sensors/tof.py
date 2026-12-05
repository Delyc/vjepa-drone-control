import omni.usd
from omni.physx import get_physx_scene_query_interface
from pxr import UsdGeom, Gf


class ToFSensor:

    def __init__(
        self,
        name,
        body_path,
        position,
        direction,
        min_range=0.04,
        max_range=3.6,
    ):
        self.name = name
        self.position = Gf.Vec3d(*position)
        self.direction = Gf.Vec3d(*direction)

        self.min_range = min_range
        self.max_range = max_range

        self.stage = omni.usd.get_context().get_stage()
        self.body = self.stage.GetPrimAtPath(body_path)

        self.units = UsdGeom.GetStageMetersPerUnit(self.stage)
        self.query = get_physx_scene_query_interface()

    def read(self):

        # Get the drone's current transformation
        transform = UsdGeom.Xformable(
            self.body
        ).ComputeLocalToWorldTransform(0)

        # Convert sensor position to world coordinates
        origin = transform.Transform(
            self.position / self.units
        )

        # Convert sensor direction to world coordinates
        direction = transform.TransformDir(
            self.direction
        ).GetNormalized()

        # Cast a ray
        hit = self.query.raycast_closest(
            tuple(origin),
            tuple(direction),
            self.max_range / self.units,
        )


        if not hit["hit"]:
            return None

        distance = hit["distance"] * self.units

        # Reject invalid measurements
        if not self.min_range <= distance <= self.max_range:
            return None

        return distance
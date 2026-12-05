#!/usr/bin/env python
"""
| File: 1_px4_single_vehicle.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2023, Marcelo Jacinto. All rights reserved.
| Description: This files serves as an example on how to build an app that makes use of the Pegasus API to run a simulation with a single vehicle, controlled using the MAVLink control backend.
"""
print("RUNNING FILE:", __file__, flush=True)
# Imports to start Isaac Sim from this script
import carb
from isaacsim import SimulationApp

# Start Isaac Sim's simulation environment
# Note: this simulation app must be instantiated right after the SimulationApp import, otherwise the simulator will crash
# as this is the object that will load all the extensions and load the actual simulator.
simulation_app = SimulationApp({"headless": False})


import omni.timeline
from omni.isaac.core.world import World

# Import the Pegasus API for simulating drones
from pegasus.simulator.params import ROBOTS, SIMULATION_ENVIRONMENTS
from pegasus.simulator.logic.backends.px4_mavlink_backend import PX4MavlinkBackend, PX4MavlinkBackendConfig
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface

from sensors.tof import ToFSensor
import numpy as np
from omni.isaac.core.objects import FixedCuboid
from tof_sender import ToFSender
import time


# Auxiliary scipy and numpy modules
import os.path
from scipy.spatial.transform import Rotation

class PegasusApp:
    """
    A Template class that serves as an example on how to build a simple Isaac Sim standalone App.
    """

    def __init__(self):
        """
        Method that initializes the PegasusApp and is used to setup the simulation environment.
        """

        # Acquire the timeline that will be used to start/stop the simulation
        self.timeline = omni.timeline.get_timeline_interface()

        # Start the Pegasus Interface
        self.pg = PegasusInterface()

        # Acquire the World, .i.e, the singleton that controls that is a one stop shop for setting up physics, 
        # spawning asset primitives, etc.
        self.pg._world = World(**self.pg._world_settings)
        self.world = self.pg.world

        print("AVAILABLE ENVIRONMENTS:", list(SIMULATION_ENVIRONMENTS.keys()), flush=True)

        # Launch one of the worlds provided by NVIDIA
        # self.pg.load_environment(SIMULATION_ENVIRONMENTS["Curved Gridroom"])
        self.pg.load_environment(SIMULATION_ENVIRONMENTS["Simple Room"])

        # Create the vehicle
        # Try to spawn the selected robot in the world to the specified namespace
        config_multirotor = MultirotorConfig()
        # Create the multirotor configuration
        mavlink_config = PX4MavlinkBackendConfig({
            "vehicle_id": 0,
            "px4_autolaunch": True,
            "px4_dir": "/px4",
            "px4_vehicle_model": self.pg.px4_default_airframe # CHANGE this line to 'iris' if using PX4 version bellow v1.14
        })
        config_multirotor.backends = [PX4MavlinkBackend(mavlink_config)]

        Multirotor(
            "/World/quadrotor",
            ROBOTS['Iris'],
            0,
            [0.0, 0.0, 0.07],
            Rotation.from_euler("XYZ", [0.0, 0.0, 0.0], degrees=True).as_quat(),
            config=config_multirotor,
        )

        # Left obstacle
        self.world.scene.add(
            FixedCuboid(
                prim_path="/World/left_obstacle",
                name="left_obstacle",
                position=np.array([0.0, 1.5, 0.25]),
                scale=np.array([0.5, 0.2, 0.5]),
                size=1.0,
                color=np.array([0.0, 1.0, 0.0]),
            )
        )

        # Right obstacle
        self.world.scene.add(
            FixedCuboid(
                prim_path="/World/right_obstacle",
                name="right_obstacle",
                position=np.array([0.0, -2.0, 0.25]),
                scale=np.array([0.5, 0.2, 0.5]),
                size=1.0,
                color=np.array([0.0, 0.0, 1.0]),
            )
        )

        self.world.scene.add(
            FixedCuboid(
                prim_path="/World/top_obstacle",
                name="top_obstacle",
                position=np.array([0.0, 0.0, 2.0]),
                scale=np.array([0.5, 0.5, 0.2]),
                size=1.0,
                color=np.array([1.0, 1.0, 0.0]),
            )
        )


        self.world.scene.add(
            FixedCuboid(
                prim_path="/World/test_obstacle",
                name="test_obstacle",
                position=np.array([1.0, 0.0, 0.25]),
                scale=np.array([0.2, 0.5, 0.5]),
                size=1.0,
                color=np.array([1.0, 0.0, 0.0]),
            )
        )

        # Reset the simulation environment so that all articulations (aka robots) are initialized
        self.world.reset()

        body_path = "/World/quadrotor/body"

        self.tof_sensors = {
            "bottom": ToFSensor(
                "bottom", body_path,
                (0, 0, -0.05), (0, 0, -1)
            ),
            "top": ToFSensor(
                "top", body_path,
                (0, 0, 0.10), (0, 0, 1)
            ),
            "front": ToFSensor(
                "front", body_path,
                (0.15, 0, 0), (1, 0, 0)
            ),
            "left": ToFSensor(
                "left", body_path,
                (0, 0.15, 0), (0, 1, 0)
            ),
            "right": ToFSensor(
                "right", body_path,
                (0, -0.15, 0), (0, -1, 0)
            ),
        }


        self.tof_sender = ToFSender(self.tof_sensors)


        # Auxiliar variable for the timeline callback example
        self.stop_sim = False

    def run(self):
        """
        Method that implements the application main loop, where the physics steps are executed.
        """

        # Start the simulation
        self.timeline.play()

        # The "infinite" loop
        frame_count = 0
        start_time = time.monotonic()
        while simulation_app.is_running() and not self.stop_sim:

            # Update the UI of the app and perform the physics step
            self.world.step(render=True)
            self.tof_sender.send()
            frame_count += 1
            elapsed = time.monotonic() - start_time

            if elapsed >= 1.0:
                print(f"Simulation loop: {frame_count / elapsed:.2f} Hz")

                frame_count = 0
                start_time = time.monotonic()
            
        self.tof_sender.close()
        # Cleanup and stop
        carb.log_warn("PegasusApp Simulation App is closing.")
        self.timeline.stop()
        simulation_app.close()

def main():

    # Instantiate the template app
    pg_app = PegasusApp()

    # Run the application loop
    pg_app.run()

if __name__ == "__main__":
    main()

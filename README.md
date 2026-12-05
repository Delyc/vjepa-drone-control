# AeroGest

**Learning-Based Gesture Control for Autonomous Drones**

AeroGest is a vision-based human–robot interaction system that
leverages self-supervised video representations for drone control
through dynamic hand gestures.

The system combines V-JEPA 2 with an attentive probe to recognize
gestures and their execution speed, translating human movements
into drone navigation commands.

## Overview

Traditional gesture recognition systems often rely on predefined
geometric rules or static image classification. AeroGest instead
explores spatiotemporal representation learning to capture both
the spatial structure and temporal dynamics of hand movements.

The project integrates learned visual representations with
real-time flight control and sensor-based obstacle detection
in a simulated environment.



## System Architecture

```mermaid
flowchart TD
    A[Live Camera Feed] --> B[Video Preprocessing]
    B --> C[Frozen V-JEPA 2 Encoder]
    C --> D[Spatiotemporal Representations]
    D --> E[Attentive Probe]
    E --> F[Gesture Classification]
    E --> G[Speed Classification]
    F --> H[Flight Controller]
    G --> H
    I[ToF Sensors] --> H
    H --> J[ROS 2 / MAVROS]
    J --> K[PX4 Autopilot]
    K --> L[Drone]
```
## Methodology

### V-JEPA 2

Video Joint Embedding Predictive Architecture (V-JEPA 2) is
a self-supervised video model that learns spatiotemporal
representations through prediction in latent space.

AeroGest uses a pretrained, frozen V-JEPA 2 encoder to extract
representations from video sequences without fine-tuning
the entire model.

### Attentive Probe

A trainable attentive probe aggregates the spatiotemporal
representations produced by the encoder.

The probe incorporates two classification heads:

- **Gesture Head:** Predicts the intended flight command.
- **Speed Head:** Predicts the intended movement speed.

Only the attentive probe and classification heads are trained,
while the pretrained encoder remains frozen.

### Flight Control

Predicted gestures are translated into position and velocity
setpoints and communicated to PX4 through ROS 2 and MAVROS.

The flight controller manages:

- Takeoff and landing
- Directional movement
- Velocity control
- Position-controlled hovering
- Altitude maintenance
- Yaw stabilization

PX4 handles low-level attitude stabilization and motor control.

### Obstacle Detection

Time-of-Flight (ToF) sensors provide environmental feedback
to the flight controller.

The system uses four sensors positioned at the front, left,
right, and top of the drone.

When an obstacle is detected within the configured safety
distance in the commanded direction, the flight controller
overrides the movement command and initiates hovering.

This architecture separates learned gesture recognition
from deterministic safety-related flight decisions.

## Technology Stack

| Technology | Purpose |
|---|---|
| Isaac Sim | Simulates the physical environment and physics. |
| Pegasus Simulator | Provides the drone model and connects Isaac Sim to PX4. |
| PX4 | Autopilot responsible for flight stabilization and motor control. |
| MAVLink | Communication protocol used by PX4. |
| MAVROS | Bridge between ROS 2 and MAVLink. |
| ROS 2 Jazzy | Communication between robotic software components. |
| V-JEPA 2 | Extracts spatiotemporal representations from video. |
| Attentive Probe | Aggregates relevant features for gesture and speed classification. |
| PyTorch | Model training and inference. |
| OpenCV | Captures and processes live camera frames. |
| ToF Sensors | Provide distance measurements for obstacle detection. |
| Apptainer | Provides containerized simulation and robotics environments. |
| OSCAR | Brown University's high-performance computing cluster for GPU computing. |

## Research Objectives

- Investigate self-supervised video representations for
  human–robot interaction.
- Evaluate spatiotemporal representations for dynamic
  gesture recognition.
- Investigate attentive probing for downstream robotic
  control tasks.
- Assess the importance of temporal information through
  ablation experiments.
- Integrate learned representations with real-time
  robotic control.
- Evaluate recognition accuracy, inference latency,
  and system robustness.

## Evaluation

The learning-based approach is evaluated using:

- Gesture classification accuracy
- Speed classification accuracy
- Temporal ablation experiments
- Inference latency
- Generalization across operating conditions
- End-to-end flight performance
- Obstacle detection and response

## Development Status

- [x] Gesture dataset collection
- [x] V-JEPA 2 feature extraction
- [x] Attentive probe training
- [x] Gesture classification
- [x] Speed classification
- [x] Temporal ablation experiments
- [x] Drone simulation
- [x] PX4 and ROS 2 integration
- [x] ToF sensor integration
- [ ] End-to-end learning-based flight control
- [ ] Real-time performance evaluation
- [ ] Physical drone deployment

## Future Work

- Improve generalization across users and environments.
- Investigate hand-guided attention to reduce background
  interference.
- Optimize video inference for onboard computing.
- Extend the gesture vocabulary to more complex movements.
- Evaluate the system on a physical drone.

## References

- [V-JEPA 2](https://github.com/facebookresearch/vjepa2)
- [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim)
- [Pegasus Simulator](https://github.com/PegasusSimulator/PegasusSimulator)
- [PX4 Autopilot](https://github.com/PX4/PX4-Autopilot)
- [ROS 2](https://docs.ros.org/)
- [MAVROS](https://github.com/mavlink/mavros)

---

**Status:** Under active development. End-to-end integration
of the learning-based control pipeline is ongoing.
Physical flight safety has not yet been validated.

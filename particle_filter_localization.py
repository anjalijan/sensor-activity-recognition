import os
import random
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


class MeasurementType(Enum):
    IMU = "imu"
    LANDMARK = "landmark"


@dataclass
class IMUMeasurement:
    timestamp: float
    ax: float  # acceleration x
    ay: float  # acceleration y
    az: float  # acceleration z
    gx: float  # gyroscope x
    gy: float  # gyroscope y
    gz: float  # gyroscope z
    heading: float  # heading angle in radians
    step_proportion: float  # proportion of step taken (0.0 to 1.0)


@dataclass
class LandmarkMeasurement:
    timestamp: float
    landmark_name: str
    distance: float


class Particle:
    def __init__(self, x: float, y: float, weight: float = 1.0):
        self.x = x
        self.y = y
        self.weight = weight
        self.heading = 0.0  # orientation in radians

    def copy(self):
        p = Particle(self.x, self.y, self.weight)
        p.heading = self.heading
        return p


class ParticleFilterLocalization:
    def __init__(
        self,
        num_particles: int = 1000,
        landmarks: Dict[str, Tuple[float, float]] = None,
        process_noise_std: float = 0.1,
        measurement_noise_std: float = 0.5,
        stride_len: float = 0.7,
        use_map_bounds: bool = True,
        map_width: float = 14.0,
        map_height: float = 3.35,
        save_images: bool = False,
        output_dir: str = "data/output_imgs",
    ):
        self.num_particles = num_particles
        self.landmarks = landmarks if landmarks else {}
        self.process_noise_std = process_noise_std
        self.measurement_noise_std = measurement_noise_std
        self.stride_len = stride_len

        # Initialize particles randomly
        self.particles = []
        self.last_timestamp = None

        # Motion model parameters
        # self.gravity = 9.81  # m/s^2

        # Map boundaries
        self.use_map_bounds = use_map_bounds
        self.map_width = map_width
        self.map_height = map_height
        self.map_bounds = None
        if use_map_bounds:
            self.map_bounds = {"x_min": 0.0, "x_max": map_width, "y_min": 0.0, "y_max": map_height}

        # Plotting attributes
        self.fig = None
        self.ax = None
        self.particle_scatter = None
        self.device_point = None
        self.device_orientation_arrow = None
        self.particle_arrows = []
        self.landmark_points = None
        self.distance_circles = []
        self.trajectory_line = None
        self.trajectory_x = []
        self.trajectory_y = []
        self.map_boundary_patches = []

        # True position tracking
        self.true_position_point = None
        self.true_trajectory_line = None
        self.true_trajectory_x = []
        self.true_trajectory_y = []
        self.current_true_position = None

        # Image saving configuration
        self.save_images = save_images
        self.output_dir = output_dir
        self.image_counter = 0

        # Create output directory if it doesn't exist
        if self.save_images:
            os.makedirs(self.output_dir, exist_ok=True)
            print(f"Images will be saved to: {os.path.abspath(self.output_dir)}")

    def initialize_particles(self, x_range: Tuple[float, float], y_range: Tuple[float, float]):
        """Initialize particles uniformly in the given ranges"""
        self.particles = []

        # Adjust ranges if map bounds are used
        if self.use_map_bounds:
            x_range = (
                max(x_range[0], self.map_bounds["x_min"]),
                min(x_range[1], self.map_bounds["x_max"]),
            )
            y_range = (
                max(y_range[0], self.map_bounds["y_min"]),
                min(y_range[1], self.map_bounds["y_max"]),
            )

        for _ in range(self.num_particles):
            x = random.uniform(x_range[0], x_range[1])
            y = random.uniform(y_range[0], y_range[1])
            particle = Particle(x, y)
            self.particles.append(particle)

    def _apply_boundary_constraints(self, particle: Particle):
        """Apply map boundary constraints to a particle"""
        if not self.use_map_bounds:
            return

        # Clamp position to map boundaries
        particle.x = max(self.map_bounds["x_min"], min(particle.x, self.map_bounds["x_max"]))
        particle.y = max(self.map_bounds["y_min"], min(particle.y, self.map_bounds["y_max"]))

    def predict_with_imu(
        self, measurement: IMUMeasurement, true_position: Tuple[float, float] = None
    ):
        """Predict particle states using IMU data with step-based movement"""
        if self.last_timestamp is None:
            self.last_timestamp = measurement.timestamp
            return

        dt = measurement.timestamp - self.last_timestamp
        if dt <= 0:
            return

        # Update true position if provided
        if true_position is not None:
            self.current_true_position = true_position

        # Calculate step distance
        step_distance = measurement.step_proportion * self.stride_len

        for particle in self.particles:
            # Update heading
            particle.heading = np.radians(measurement.heading)

            # Calculate displacement based on step and heading
            dx = step_distance * np.cos(particle.heading)
            dy = step_distance * np.sin(particle.heading)

            # Update position
            particle.x += dx
            particle.y += dy

            # Add process noise
            particle.x += np.random.normal(0, self.process_noise_std)
            particle.y += np.random.normal(0, self.process_noise_std)

            # Apply boundary constraints
            self._apply_boundary_constraints(particle)

        self.last_timestamp = measurement.timestamp

    def update_with_landmark(self, measurement: LandmarkMeasurement):
        """Update particle weights based on landmark distance measurement"""
        if measurement.landmark_name not in self.landmarks:
            print(f"Warning: Unknown landmark {measurement.landmark_name}")
            return

        landmark_x, landmark_y = self.landmarks[measurement.landmark_name]

        for particle in self.particles:
            # Calculate expected distance to landmark
            expected_dist = np.sqrt((particle.x - landmark_x) ** 2 + (particle.y - landmark_y) ** 2)

            # Calculate likelihood using Gaussian distribution
            error = measurement.distance - expected_dist
            likelihood = np.exp(-0.5 * (error / self.measurement_noise_std) ** 2)

            # Update particle weight
            particle.weight *= likelihood

    def resample(self):
        """Resample particles based on their weights"""
        # Normalize weights
        total_weight = sum(p.weight for p in self.particles)
        if total_weight == 0:
            # Reset weights if all are zero
            for p in self.particles:
                p.weight = 1.0
            total_weight = len(self.particles)

        weights = [p.weight / total_weight for p in self.particles]

        new_particles = []
        r = random.uniform(0, 1.0 / self.num_particles)
        c = weights[0]
        i = 0

        for m in range(self.num_particles):
            u = r + m / self.num_particles
            while u > c:
                i += 1
                if i >= len(weights):
                    i = len(weights) - 1
                    break
                c += weights[i]

            new_particle = self.particles[i].copy()
            new_particle.weight = 1.0
            new_particles.append(new_particle)

        self.particles = new_particles

    def get_estimated_position(self) -> Tuple[float, float, float]:
        """Get weighted average position and confidence"""
        total_weight = sum(p.weight for p in self.particles)
        if total_weight == 0:
            total_weight = len(self.particles)
            weights = [1.0 / len(self.particles) for _ in self.particles]
        else:
            weights = [p.weight / total_weight for p in self.particles]

        x_est = sum(p.x * w for p, w in zip(self.particles, weights))
        y_est = sum(p.y * w for p, w in zip(self.particles, weights))

        # Calculate confidence as inverse of weighted variance
        var_x = sum(w * (p.x - x_est) ** 2 for p, w in zip(self.particles, weights))
        var_y = sum(w * (p.y - y_est) ** 2 for p, w in zip(self.particles, weights))
        confidence = 1.0 / (1.0 + np.sqrt(var_x + var_y))

        return x_est, y_est, confidence

    def get_estimated_orientation(self) -> float:
        """Get weighted average orientation"""
        total_weight = sum(p.weight for p in self.particles)
        if total_weight == 0:
            weights = [1.0 / len(self.particles) for _ in self.particles]
        else:
            weights = [p.weight / total_weight for p in self.particles]

        # Use circular mean for angles
        sin_sum = sum(w * np.sin(p.heading) for p, w in zip(self.particles, weights))
        cos_sum = sum(w * np.cos(p.heading) for p, w in zip(self.particles, weights))

        return np.arctan2(sin_sum, cos_sum)

    def setup_plot(self, x_lim: Tuple[float, float] = None, y_lim: Tuple[float, float] = None):
        """Setup the dynamic plot"""
        plt.ion()  # Turn on interactive mode
        self.fig, self.ax = plt.subplots(figsize=(12, 10))

        # Set plot limits based on map bounds or provided limits
        if self.use_map_bounds:
            x_lim = (-1, self.map_width + 1)
            y_lim = (-1, self.map_height + 1)
        else:
            x_lim = x_lim or (-10, 25)
            y_lim = y_lim or (-10, 30)

        self.ax.set_xlim(x_lim)
        self.ax.set_ylim(y_lim)
        self.ax.set_xlabel("X Position (m)")
        self.ax.set_ylabel("Y Position (m)")
        self.ax.set_title("Particle Filter Localization")
        self.ax.grid(True, alpha=0.3)

        # Draw map boundaries if enabled
        if self.use_map_bounds:
            map_rect = patches.Rectangle(
                (self.map_bounds["x_min"], self.map_bounds["y_min"]),
                self.map_width,
                self.map_height,
                linewidth=3,
                edgecolor="black",
                facecolor="lightgray",
                alpha=0.3,
            )
            self.ax.add_patch(map_rect)
            self.map_boundary_patches.append(map_rect)

            # Add map dimension labels
            self.ax.text(
                self.map_width / 2,
                -0.5,
                f"{self.map_width}m",
                ha="center",
                va="top",
                fontsize=12,
                fontweight="bold",
            )
            self.ax.text(
                -0.5,
                self.map_height / 2,
                f"{self.map_height}m",
                ha="right",
                va="center",
                rotation=90,
                fontsize=12,
                fontweight="bold",
            )

        # Plot landmarks
        if self.landmarks:
            landmark_x = [pos[0] for pos in self.landmarks.values()]
            landmark_y = [pos[1] for pos in self.landmarks.values()]
            self.landmark_points = self.ax.scatter(
                landmark_x, landmark_y, c="red", s=200, marker="^", label="Landmarks", zorder=5
            )

            # Add landmark labels
            for name, (x, y) in self.landmarks.items():
                self.ax.annotate(
                    name, (x, y), xytext=(5, 5), textcoords="offset points", fontsize=10
                )

        # Initialize empty plots for particles and device
        self.particle_scatter = self.ax.scatter([], [], c="blue", s=1, alpha=0.5, label="Particles")
        self.device_point = self.ax.scatter(
            [], [], c="green", s=100, marker="o", label="Estimated Position", zorder=4
        )

        # Initialize true position point
        self.true_position_point = self.ax.scatter(
            [], [], c="red", s=100, marker="s", label="True Position", zorder=4
        )

        # Initialize trajectory lines
        (self.trajectory_line,) = self.ax.plot(
            [], [], "g-", alpha=0.7, linewidth=2, label="Estimated Trajectory"
        )
        (self.true_trajectory_line,) = self.ax.plot(
            [], [], "r--", alpha=0.7, linewidth=2, label="True Trajectory"
        )

        self.ax.legend()
        plt.draw()

    def update_plot(self, current_measurement=None):
        """Update the dynamic plot"""
        if self.fig is None:
            return

        # Clear previous distance circles
        for circle in self.distance_circles:
            circle.remove()
        self.distance_circles.clear()

        # Clear previous particle arrows
        for arrow in self.particle_arrows:
            arrow.remove()
        self.particle_arrows.clear()

        # Update particles
        if self.particles:
            particle_x = [p.x for p in self.particles]
            particle_y = [p.y for p in self.particles]
            weights = [p.weight for p in self.particles]

            # Normalize weights for color mapping
            max_weight = max(weights) if max(weights) > 0 else 1
            normalized_weights = [w / max_weight for w in weights]

            self.particle_scatter.set_offsets(np.column_stack([particle_x, particle_y]))
            self.particle_scatter.set_alpha(np.array(normalized_weights) * 0.8 + 0.1)

            # Draw orientation arrows for top particles (highest weights)
            top_particles_indices = np.argsort(weights)[-50:]  # Show top 50 particles
            arrow_scale = min(self.map_width, self.map_height) * 0.05

            for idx in top_particles_indices:
                p = self.particles[idx]
                weight_alpha = normalized_weights[idx] * 0.8 + 0.2

                dx = arrow_scale * np.cos(p.heading)
                dy = arrow_scale * np.sin(p.heading)

                arrow = self.ax.arrow(
                    p.x,
                    p.y,
                    dx,
                    dy,
                    head_width=arrow_scale * 0.3,
                    head_length=arrow_scale * 0.2,
                    fc="blue",
                    ec="blue",
                    alpha=weight_alpha * 0.6,
                    length_includes_head=True,
                )
                self.particle_arrows.append(arrow)

        # Update estimated position and orientation
        x_est, y_est, confidence = self.get_estimated_position()
        heading_est = self.get_estimated_orientation()

        self.device_point.set_offsets([[x_est, y_est]])

        # Update true position if available
        if self.current_true_position is not None:
            true_x, true_y = self.current_true_position
            self.true_position_point.set_offsets([[true_x, true_y]])

            # Update true trajectory
            self.true_trajectory_x.append(true_x)
            self.true_trajectory_y.append(true_y)
            self.true_trajectory_line.set_data(self.true_trajectory_x, self.true_trajectory_y)

        # Update orientation arrow for estimated position
        if self.device_orientation_arrow:
            self.device_orientation_arrow.remove()

        arrow_scale = min(self.map_width, self.map_height) * 0.08
        dx = arrow_scale * np.cos(heading_est)
        dy = arrow_scale * np.sin(heading_est)

        self.device_orientation_arrow = self.ax.arrow(
            x_est,
            y_est,
            dx,
            dy,
            head_width=arrow_scale * 0.4,
            head_length=arrow_scale * 0.3,
            fc="green",
            ec="darkgreen",
            alpha=0.9,
            length_includes_head=True,
            linewidth=2,
        )

        # Update trajectory
        self.trajectory_x.append(x_est)
        self.trajectory_y.append(y_est)
        self.trajectory_line.set_data(self.trajectory_x, self.trajectory_y)

        # Draw distance measurement if it's a landmark measurement
        if (
            current_measurement
            and isinstance(current_measurement, LandmarkMeasurement)
            and current_measurement.landmark_name in self.landmarks
        ):
            landmark_pos = self.landmarks[current_measurement.landmark_name]
            circle = patches.Circle(
                landmark_pos,
                current_measurement.distance,
                fill=False,
                color="orange",
                linewidth=2,
                alpha=0.7,
            )
            self.ax.add_patch(circle)
            self.distance_circles.append(circle)

        # Update title with confidence, orientation, and error if true position is known
        heading_deg = np.degrees(heading_est) % 360
        title = f"Particle Filter Localization - Confidence: {confidence:.3f}, Heading: {heading_deg:.1f}°"

        if self.current_true_position is not None:
            true_x, true_y = self.current_true_position
            error = np.sqrt((x_est - true_x) ** 2 + (y_est - true_y) ** 2)
            title += f", Error: {error:.3f}m"

        self.ax.set_title(title)

        plt.draw()
        plt.pause(0.001)

        # Save image if enabled
        if self.save_images:
            self._save_current_plot()

    def _save_current_plot(self):
        """Save the current plot as an image with sequential naming"""
        filename = f"plot_{self.image_counter:04d}.png"
        filepath = os.path.join(self.output_dir, filename)

        try:
            self.fig.savefig(
                filepath, dpi=70, bbox_inches="tight", facecolor="white", edgecolor="none"
            )
            self.image_counter += 1
            print(f"Saved image: {filename}")
        except Exception as e:
            print(f"Error saving image {filename}: {e}")

    def process_measurement(
        self,
        measurement_type: MeasurementType,
        measurement_data,
        update_plot: bool = True,
        true_position: Tuple[float, float] = None,
    ):
        """Process a measurement and update the filter"""
        if measurement_type == MeasurementType.IMU:
            self.predict_with_imu(measurement_data, true_position)
        elif measurement_type == MeasurementType.LANDMARK:
            self.update_with_landmark(measurement_data)
            # if len(self.particles) > 0:
            self.resample()

        if update_plot:
            self.update_plot(measurement_data)

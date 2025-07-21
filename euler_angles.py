import queue
import time

import matplotlib.pyplot as plt
import numpy as np


class IMUStateEstimator:
    def __init__(
        self,
        sampling_rate=0.01,
        initial_yaw_offset=None,
        use_gyro_for_yaw=True,
        yaw_estimation_method="magnetometer",
    ):
        self.Ts = sampling_rate

        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0

        self.roll_gyro = 0.0
        self.pitch_gyro = 0.0

        self.prev_time = None

        self.roll_kalman = 0.0
        self.roll_dot_kalman = 0.0
        self.P_roll = np.eye(2) * 1.0

        self.pitch_kalman = 0.0
        self.pitch_dot_kalman = 0.0
        self.P_pitch = np.eye(2) * 1.0

        self.yaw_kalman = 0.0
        self.yaw_dot_kalman = 0.0
        self.P_yaw = np.eye(2) * 1.0

        self.A = np.array([[1, self.Ts], [0, 1]])
        self.B = np.array([[0.5 * self.Ts**2], [self.Ts]])
        self.H = np.array([[1, 0]])

        gyro_angle_noise = 0.1
        gyro_rate_noise = 0.07
        self.Q = np.array([[gyro_angle_noise, 0], [0, gyro_rate_noise**2]])

        acc_angle_noise = 2.0
        mag_angle_noise = 3.0

        self.R_acc = np.array([[acc_angle_noise**2]])
        self.R_mag = np.array([[mag_angle_noise**2]])

        self.mag_offset_x = 0.0
        self.mag_offset_y = 0.0
        self.mag_offset_z = 0.0

        self.yaw_mag_initialized = False
        self.yaw_mag_offset = 0.0

        self.initial_yaw_offset = initial_yaw_offset
        self.yaw_offset_applied = False

        self.use_gyro_for_yaw = use_gyro_for_yaw
        self.yaw_estimation_method = yaw_estimation_method
        self.yaw_gyro = 0.0

        self.sensor_states = {
            "ax": 0.0,
            "ay": 0.0,
            "az": 0.0,
            "gx": 0.0,
            "gy": 0.0,
            "gz": 0.0,
            "mx": 0.0,
            "my": 0.0,
            "mz": 0.0,
        }

        self.sensor_P = {axis: 1.0 for axis in self.sensor_states.keys()}

        # Process and measurement noise for individual axes
        # Accelerometer: 0.122 mg noise
        # Gyroscope: 70 mdps noise
        # Magnetometer: 0.014 uT noise
        self.axis_process_noise = {
            "ax": 0.01,
            "ay": 0.01,
            "az": 0.01,
            "gx": 0.005,
            "gy": 0.005,
            "gz": 0.005,
            "mx": 0.1,
            "my": 0.1,
            "mz": 0.1,
        }

        self.axis_measurement_noise = {
            "ax": 0.12,
            "ay": 0.12,
            "az": 0.12,
            "gx": 0.00122,
            "gy": 0.00122,
            "gz": 0.00122,
            "mx": 0.014,
            "my": 0.014,
            "mz": 0.014,
        }

    def calculate_angles_from_accelerometer(self, ax, ay, az):
        acc_norm = np.sqrt(ax**2 + ay**2 + az**2)
        if acc_norm == 0:
            return 0.0, 0.0

        ax_norm = ax / acc_norm
        ay_norm = ay / acc_norm
        az_norm = az / acc_norm

        roll_acc = np.arctan2(ay_norm, np.sqrt(ax_norm**2 + az_norm**2)) * 180.0 / np.pi
        pitch_acc = np.arctan2(-ax_norm, np.sqrt(ay_norm**2 + az_norm**2)) * 180.0 / np.pi

        return roll_acc, pitch_acc

    def calculate_heading_from_magnetometer(self, mx, my, mz, roll, pitch):
        mx_cal = mx - self.mag_offset_x
        my_cal = my - self.mag_offset_y
        mz_cal = mz - self.mag_offset_z

        roll_rad = np.radians(roll)
        pitch_rad = np.radians(pitch)

        cos_roll = np.cos(roll_rad)
        sin_roll = np.sin(roll_rad)
        cos_pitch = np.cos(pitch_rad)
        sin_pitch = np.sin(pitch_rad)

        Xh = mx_cal * cos_pitch + my_cal * sin_roll * sin_pitch + mz_cal * cos_roll * sin_pitch
        Yh = my_cal * cos_roll - mz_cal * sin_roll

        heading = np.arctan2(-Yh, Xh) * 180.0 / np.pi
        heading = heading % 360.0

        return heading

    def euler_rates_to_body_rates(self, roll, pitch, yaw, roll_dot, pitch_dot, yaw_dot):
        phi = np.radians(roll)
        theta = np.radians(pitch)

        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)

        if abs(cos_theta) < 1e-6:
            cos_theta = 1e-6 * np.sign(cos_theta)

        p = roll_dot - yaw_dot * sin_theta
        q = pitch_dot * cos_phi + yaw_dot * cos_theta * sin_phi
        r = -pitch_dot * sin_phi + yaw_dot * cos_theta * cos_phi

        return p, q, r

    def body_rates_to_euler_rates(self, roll, pitch, gx, gy, gz):
        phi = np.radians(roll)
        theta = np.radians(pitch)

        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        tan_theta = np.tan(theta)

        if abs(cos_theta) < 1e-6:
            cos_theta = 1e-6 * np.sign(cos_theta)

        roll_dot = gx + gy * sin_phi * tan_theta + gz * cos_phi * tan_theta
        pitch_dot = gy * cos_phi - gz * sin_phi
        yaw_dot = (gy * sin_phi + gz * cos_phi) / cos_theta

        return roll_dot, pitch_dot, yaw_dot

    def apply_kalman_filter(
        self,
        angle_state,
        angle_dot_state,
        P,
        angle_measured,
        angle_dot_gyro,
        is_valid_measurement=True,
        measurement_type="acc",
        use_gyro_control=True,
    ):
        x = np.array([[angle_state], [angle_dot_state]])
        u = np.array([[angle_dot_gyro]]) if use_gyro_control else np.array([[0.0]])

        x_pred = self.A @ x + (self.B @ u if use_gyro_control else x)
        P_pred = self.A @ P @ self.A.T + self.Q

        if not is_valid_measurement:
            return x_pred[0, 0], x_pred[1, 0], P_pred

        R = self.R_mag if measurement_type == "mag" else self.R_acc
        z = np.array([[angle_measured]])

        # Handle angle wrapping for yaw
        if hasattr(self, "_is_yaw_filter") and self._is_yaw_filter:
            angle_diff = angle_measured - x_pred[0, 0]
            if angle_diff > 180:
                angle_diff -= 360
            elif angle_diff < -180:
                angle_diff += 360
            z = np.array([[x_pred[0, 0] + angle_diff]])

        y = z - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        x_updated = x_pred + K @ y
        P_updated = (np.eye(2) - K @ self.H) @ P_pred

        return x_updated[0, 0], x_updated[1, 0], P_updated

    def apply_1d_kalman_filter(self, axis_name, measurement, dt):
        x_prev = self.sensor_states[axis_name]
        P_prev = self.sensor_P[axis_name]

        Q = self.axis_process_noise[axis_name]
        R = self.axis_measurement_noise[axis_name]

        x_pred = x_prev
        P_pred = P_prev + Q

        K = P_pred / (P_pred + R)
        x_updated = x_pred + K * (measurement - x_pred)
        P_updated = (1 - K) * P_pred

        self.sensor_states[axis_name] = x_updated
        self.sensor_P[axis_name] = P_updated

        return x_updated

    def update(
        self, ax, ay, az, gx, gy, gz, mx, my, mz, timestamp=None, return_filtered_axes=False
    ):
        current_time = timestamp if timestamp is not None else time.time()
        if self.prev_time is None:
            self.prev_time = current_time
            dt = self.Ts
        else:
            dt = current_time - self.prev_time
            self.prev_time = current_time

        ax_filtered = self.apply_1d_kalman_filter("ax", ax, dt)
        ay_filtered = self.apply_1d_kalman_filter("ay", ay, dt)
        az_filtered = self.apply_1d_kalman_filter("az", az, dt)

        gx_filtered = self.apply_1d_kalman_filter("gx", gx, dt)
        gy_filtered = self.apply_1d_kalman_filter("gy", gy, dt)
        gz_filtered = self.apply_1d_kalman_filter("gz", gz, dt)

        mx_filtered = self.apply_1d_kalman_filter("mx", mx, dt)
        my_filtered = self.apply_1d_kalman_filter("my", my, dt)
        mz_filtered = self.apply_1d_kalman_filter("mz", mz, dt)

        self.B = np.array([[0.5 * dt**2], [dt]])

        roll_acc, pitch_acc = self.calculate_angles_from_accelerometer(
            ax_filtered, ay_filtered, az_filtered
        )

        roll_dot_euler, pitch_dot_euler, yaw_dot_euler = self.body_rates_to_euler_rates(
            self.roll_kalman, self.pitch_kalman, gx_filtered, gy_filtered, gz_filtered
        )

        self.roll_gyro += roll_dot_euler * dt
        self.pitch_gyro += pitch_dot_euler * dt

        self.yaw_gyro += yaw_dot_euler * dt
        self.yaw_gyro = self.yaw_gyro % 360

        acc_magnitude = np.sqrt(ax**2 + ay**2 + az**2)
        is_acc_valid = 0.6 < acc_magnitude < 2.0

        self.roll_kalman, self.roll_dot_kalman, self.P_roll = self.apply_kalman_filter(
            self.roll_kalman,
            self.roll_dot_kalman,
            self.P_roll,
            roll_acc,
            roll_dot_euler,
            is_acc_valid,
            "acc",
        )

        self.pitch_kalman, self.pitch_dot_kalman, self.P_pitch = self.apply_kalman_filter(
            self.pitch_kalman,
            self.pitch_dot_kalman,
            self.P_pitch,
            pitch_acc,
            pitch_dot_euler,
            is_acc_valid,
            "acc",
        )

        if self.yaw_estimation_method == "gyroscope":
            yaw_measurement = self.yaw_gyro
            is_yaw_valid = True
            yaw_measurement_type = "gyro"

            if self.initial_yaw_offset is not None and not self.yaw_offset_applied:
                self.yaw_mag_offset = yaw_measurement - self.initial_yaw_offset
                self.yaw_offset_applied = True

            if self.yaw_offset_applied:
                yaw_measurement = (yaw_measurement - self.yaw_mag_offset) % 360.0

            if not self.yaw_mag_initialized:
                self.yaw_kalman = yaw_measurement
                self.yaw_mag_initialized = True

        else:
            yaw_measurement = self.calculate_heading_from_magnetometer(
                mx_filtered, my_filtered, mz_filtered, self.roll_kalman, self.pitch_kalman
            )
            mag_magnitude = np.sqrt(mx_filtered**2 + my_filtered**2 + mz_filtered**2)

            if self.initial_yaw_offset is not None and not self.yaw_offset_applied:
                if 20.0 < mag_magnitude < 80.0:
                    self.yaw_mag_offset = yaw_measurement - self.initial_yaw_offset
                    self.yaw_offset_applied = True

            if self.yaw_offset_applied:
                yaw_measurement = (yaw_measurement - self.yaw_mag_offset) % 360.0

            valid_mag_magnitude = 20.0 < mag_magnitude < 80.0
            valid_mag_magnitude = True
            is_yaw_valid = valid_mag_magnitude and self.yaw_mag_initialized
            yaw_measurement_type = "mag"

            if not self.yaw_mag_initialized:
                if 20.0 < mag_magnitude < 80.0:
                    self.yaw_kalman = yaw_measurement
                    self.yaw_mag_initialized = True

        self._is_yaw_filter = True
        self.yaw_kalman, self.yaw_dot_kalman, self.P_yaw = self.apply_kalman_filter(
            self.yaw_kalman,
            self.yaw_dot_kalman,
            self.P_yaw,
            yaw_measurement,
            yaw_dot_euler,
            is_yaw_valid,
            yaw_measurement_type,
            self.use_gyro_for_yaw,
        )
        self._is_yaw_filter = False

        self.yaw_kalman = self.yaw_kalman % 360

        result = {
            "roll": self.roll_kalman,
            "pitch": self.pitch_kalman,
            "yaw": self.yaw_kalman,
            "roll_acc": roll_acc,
            "pitch_acc": pitch_acc,
            "yaw_mag": self.calculate_heading_from_magnetometer(
                mx_filtered, my_filtered, mz_filtered, self.roll_kalman, self.pitch_kalman
            )
            if self.yaw_mag_initialized
            else None,
            "yaw_gyro": self.yaw_gyro,
            "roll_gyro": self.roll_gyro,
            "pitch_gyro": self.pitch_gyro,
        }
        if return_filtered_axes:
            result.update(
                {
                    "ax_filtered": ax_filtered,
                    "ay_filtered": ay_filtered,
                    "az_filtered": az_filtered,
                    "gx_filtered": gx_filtered,
                    "gy_filtered": gy_filtered,
                    "gz_filtered": gz_filtered,
                    "mx_filtered": mx_filtered,
                    "my_filtered": my_filtered,
                    "mz_filtered": mz_filtered,
                }
            )
        return result


def plot_worker(q):
    import matplotlib

    matplotlib.use("TkAgg")

    time_data = []
    roll_acc_data, pitch_acc_data, yaw_mag_data = [], [], []
    roll_gyro_data, pitch_gyro_data, yaw_gyro_data = [], [], []
    roll_kalman_data, pitch_kalman_data, yaw_kalman_data = [], [], []

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8))

    (roll_acc_line,) = ax1.plot([], [], "r-", label="Accelerometer", alpha=0.5)
    (roll_gyro_line,) = ax1.plot([], [], "g-", label="Gyroscope", alpha=0.5)
    (roll_kalman_line,) = ax1.plot([], [], "b-", label="Kalman Filter", linewidth=2)
    ax1.set_title("Roll Angle")
    ax1.set_ylabel("Angle (degrees)")
    ax1.legend()
    ax1.grid(True)

    (pitch_acc_line,) = ax2.plot([], [], "r-", label="Accelerometer", alpha=0.5)
    (pitch_gyro_line,) = ax2.plot([], [], "g-", label="Gyroscope", alpha=0.5)
    (pitch_kalman_line,) = ax2.plot([], [], "b-", label="Kalman Filter", linewidth=2)
    ax2.set_title("Pitch Angle")
    ax2.set_ylabel("Angle (degrees)")
    ax2.legend()
    ax2.grid(True)

    (yaw_mag_line,) = ax3.plot([], [], "r-", label="Magnetometer", alpha=0.5)
    (yaw_gyro_line,) = ax3.plot([], [], "g-", label="Gyroscope", alpha=0.5)
    (yaw_kalman_line,) = ax3.plot([], [], "b-", label="Kalman Filter", linewidth=2)
    ax3.set_title("Yaw Angle (Heading)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Angle (degrees)")
    ax3.legend()
    ax3.grid(True)

    plt.tight_layout()
    start_time = time.time()

    def update_plot(frame):
        while True:
            try:
                data = q.get_nowait()

                current_time = time.time() - start_time
                time_data.append(current_time)

                roll_acc_data.append(data["roll_acc"])
                pitch_acc_data.append(data["pitch_acc"])
                if data["yaw_mag"] is not None:
                    yaw_mag_data.append(data["yaw_mag"])

                roll_gyro_data.append(data["roll_gyro"])
                pitch_gyro_data.append(data["pitch_gyro"])

                roll_kalman_data.append(data["roll"])
                pitch_kalman_data.append(data["pitch"])
                yaw_kalman_data.append(data["yaw"])

            except queue.Empty:
                break

        max_points = 200
        time_data[:] = time_data[-max_points:]
        roll_acc_data[:] = roll_acc_data[-max_points:]
        pitch_acc_data[:] = pitch_acc_data[-max_points:]
        roll_gyro_data[:] = roll_gyro_data[-max_points:]
        pitch_gyro_data[:] = pitch_gyro_data[-max_points:]
        roll_kalman_data[:] = roll_kalman_data[-max_points:]
        pitch_kalman_data[:] = pitch_kalman_data[-max_points:]
        yaw_kalman_data[:] = yaw_kalman_data[-max_points:]
        if yaw_mag_data:
            yaw_mag_data[:] = yaw_mag_data[-max_points:]

        roll_acc_line.set_data(time_data, roll_acc_data)
        roll_gyro_line.set_data(time_data, roll_gyro_data)
        roll_kalman_line.set_data(time_data, roll_kalman_data)

        pitch_acc_line.set_data(time_data, pitch_acc_data)
        pitch_gyro_line.set_data(time_data, pitch_gyro_data)
        pitch_kalman_line.set_data(time_data, pitch_kalman_data)

        if yaw_mag_data:
            yaw_mag_line.set_data(time_data, yaw_mag_data)
        yaw_kalman_line.set_data(time_data, yaw_kalman_data)

        for ax in [ax1, ax2, ax3]:
            ax.relim()
            ax.autoscale_view()

        return (
            roll_acc_line,
            roll_gyro_line,
            roll_kalman_line,
            pitch_acc_line,
            pitch_gyro_line,
            pitch_kalman_line,
            yaw_kalman_line,
            yaw_mag_line,
        )

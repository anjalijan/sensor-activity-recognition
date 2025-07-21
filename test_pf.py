# %%
import os

import numpy as np
import pandas as pd

from particle_filter_localization import (
    IMUMeasurement,
    LandmarkMeasurement,
    MeasurementType,
    ParticleFilterLocalization,
)

np.random.seed(123)

# %%
merged_df = pd.read_csv(f"{os.path.dirname(__file__)}/data/final_measurements/merged_data.csv")
merged_df

first_valid_idx = merged_df["yaw"].notna().idxmax()
merged_df = merged_df.iloc[first_valid_idx:].reset_index(drop=True)
merged_df["device_timestamp"] = merged_df["device_timestamp"] - merged_df["device_timestamp"].min()


# landmarks = {
#     "Anjali's S21 FE": (1.6, 2.0),
#     "Galaxy A53 5G": (1.6, 12.0)
# }


# %%
def generate_true_path(start, n1, n2, n3, n4, n5, n6):
    path = []
    x, y = start

    # Move right
    x_end = 13.6
    for i in range(n1):
        xi = x + (x_end - x) * i / (n1 - 1)
        path.append((xi, y))
    x = x_end

    # Move down
    y_end = 0.4
    for i in range(1, n2 + 1):
        yi = y - (y - y_end) * i / n2
        path.append((x, yi))
    y = y_end

    # Move left
    x_start = start[0]
    for i in range(1, n3 + 1):
        xi = x - (x - x_start) * i / n3
        path.append((xi, y))
    x = x_start

    # Move up
    y_start = start[1]
    for i in range(1, n4 + 1):
        yi = y + (y_start - y) * i / n4
        path.append((x, yi))
    y = y_start

    # Repeat right
    for i in range(n5):
        xi = x + (x_end - x) * i / (n5 - 1)
        path.append((xi, y))
    x = x_end

    # Repeat down
    for i in range(1, n6 + 1):
        yi = y - (y - y_end) * i / n6
        path.append((x, yi))
    y = y_end

    return path


n1, n2, n3, n4, n5, n6 = 740, 130, 730, 140, 670, 220
true_path = generate_true_path((0.4, 3.0), n1, n2, n3, n4, n5, n6)
true_i = 0
landmarks = {
    "Anjali's S21 FE": (0.0, 3.35),
    "Galaxy A53 5G": (14.0, 0.0),
    "Rohi": (0.0, 0.0),
    "V2321": (14.0, 3.35),
}


# Initialize particle filter
pf = ParticleFilterLocalization(
    num_particles=1000,
    landmarks=landmarks,
    process_noise_std=0.01,
    measurement_noise_std=0.01,
    stride_len=0.55,
    use_map_bounds=True,
    save_images=True,
    output_dir=f"{os.path.dirname(__file__)}/data/output_imgs",
)

# Initialize particles in a region
# start_x, start_y = landmarks["Anjali's S21 FE"]
# pf.initialize_particles(x_range=(start_x - 0.2, start_x + 0.2), y_range=(start_y - 0.2, start_y + 0.2))
pf.initialize_particles(x_range=(0, 14), y_range=(0, 3.35))

pf.setup_plot()

for index, row in merged_df.iterrows():
    if pd.notna(row["yaw"]):
        imu_measurement = IMUMeasurement(
            timestamp=row["device_timestamp"] / 1000,
            ax=row["ax_filtered"],
            ay=row["ay_filtered"],
            az=row["az_filtered"],
            gx=row["gx_filtered"],
            gy=row["gy_filtered"],
            gz=row["gz_filtered"],
            heading=row["yaw"],
            step_proportion=row["is_step_proportion"],
        )

        pf.process_measurement(
            MeasurementType.IMU, imu_measurement, update_plot=True, true_position=true_path[true_i]
        )
        true_i += 1

        x, y, conf = pf.get_estimated_position()
        print(
            f"{row['device_timestamp'] / 1000} - Position: ({x:.2f}, {y:.2f}), Confidence: {conf:.3f}"
        )

    if pd.notna(row["estimated_distance"]):
        landmark_measurement = LandmarkMeasurement(
            timestamp=row["device_timestamp"],
            landmark_name=row["name"],
            distance=row["estimated_distance"],
        )
        pf.process_measurement(MeasurementType.LANDMARK, landmark_measurement, update_plot=True)

        x, y, conf = pf.get_estimated_position()
        print(
            f"{row['device_timestamp'] / 1000} - Position: ({x:.2f}, {y:.2f}), Confidence: {conf:.3f}"
        )


# %%

import pandas as pd
import matplotlib.pyplot as plt

# Read tracking data
df = pd.read_csv("tracks.csv")

plt.figure(figsize=(10,8))

# Plot each person's trajectory
for pid in df["person_id"].unique():

    person = df[df["person_id"] == pid]

    plt.plot(
        person["cx"],
        person["cy"],
        label=f"ID {pid}"
    )

# In image coordinates, y increases downward
plt.gca().invert_yaxis()

plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.title("Pedestrian Trajectories")

plt.legend()
plt.grid(True)

plt.show()
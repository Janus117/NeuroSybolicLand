import os
import subprocess
import sys


def is_valid_bag(bag_path):
    try:
        result = subprocess.run(
            ['ros2', 'bag', 'info', bag_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        return True
    except subprocess.CalledProcessError:
        return False

def merge_rosbags(folder_path, output_bag):
    # Find all bag directories in the folder
    bag_dirs = [os.path.join(folder_path, d) for d in os.listdir(folder_path)
                if os.path.isdir(os.path.join(folder_path, d)) and
                os.path.exists(os.path.join(folder_path, d, 'metadata.yaml'))]
    bag_dirs.sort()  # Optional: sort for deterministic order

    if not bag_dirs:
        print("No ROS2 bag directories found in the folder.")
        return

    # Remove output bag if it exists
    if os.path.exists(output_bag):
        os.remove(output_bag)

    # Merge bags
    cmd = ['ros2', 'bag', 'merge', '-o', output_bag] + bag_dirs
    print(f"Merging bags: {bag_dirs} into {output_bag}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error during merging: {e}")
        return

    # Check if merged bag is valid
    if not is_valid_bag(output_bag):
        print("Warning: The merged bag appears to be corrupted.")
    else:
        print("Merged bag created successfully.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python merge_bags.py <folder_with_bags> <output_bag_name>")
        sys.exit(1)
    folder = sys.argv[1]
    output = sys.argv[2]
    merge_rosbags(folder, output)
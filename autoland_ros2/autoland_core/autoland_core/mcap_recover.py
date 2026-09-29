#!/usr/bin/env python3
""" 
This file recovers .mcap files in a specified folder.
"""

import os
import shutil
import subprocess
import tempfile
import sys

def recover_mcap_files(input_folder):
    # Create a temporary directory for recovered files
    tmp_dir = os.path.join(input_folder, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    # List all .mcap files in the input folder
    mcap_files = [f for f in os.listdir(input_folder) if f.endswith('.mcap') and os.path.isfile(os.path.join(input_folder, f))]
    if not mcap_files:
        print("No .mcap files found in the specified folder.")
        return
    else:
        print(f"Found {len(mcap_files)} .mcap files.")

    # Recover each file and store in tmp
    for file in mcap_files:
        print(f"Recovering {file}...")
        input_path = os.path.join(input_folder, file)
        if os.path.getsize(input_path) == 0:
            print(f"Deleting zero-size file: {file}")
            os.remove(input_path)
        tmp_output_path = os.path.join(tmp_dir, file)
        # Run mcap recover with error handling
        try:
            subprocess.run(['mcap', 'recover', input_path, '-o', tmp_output_path], check=True)
        except FileNotFoundError:
            print("Error: 'mcap' command not found. Please ensure mcap cli is installed (https://mcap.dev/guides/cli) and in your PATH.")
            shutil.rmtree(tmp_dir)
            sys.exit(1)
        except subprocess.CalledProcessError as e:
            print(f"Error recovering {file}: {e}")
            shutil.rmtree(tmp_dir)
            sys.exit(1)
    # Replace original files with recovered ones
    for file in mcap_files:
        orig_path = os.path.join(input_folder, file)
        recovered_path = os.path.join(tmp_dir, file)
        shutil.move(recovered_path, orig_path)

    # Delete tmp directory
    shutil.rmtree(tmp_dir)

def main():
    if len(sys.argv) != 2:
        print("Usage: ros2 run autoland_core mcap_recover.py <folder containing mcap rosbag files>")
        exit(1)
    recover_mcap_files(sys.argv[1])


if __name__ == "__main__":
    main()

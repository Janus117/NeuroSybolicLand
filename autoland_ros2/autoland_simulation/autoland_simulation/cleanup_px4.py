#!/usr/bin/env python3
"""kills all process related to px4. most likely used for cleanup after simulation."""
import subprocess
import os
import sys

def cleanup_px4():
    print("Cleaning up PX4 processes...")
    try:
        # Find PX4 processes
        result = subprocess.run(['pgrep', '-f', 'px4'], 
                               stdout=subprocess.PIPE, 
                               text=True)
        
        if result.stdout:
            pids = result.stdout.strip().split('\n')
            print(f"Found {len(pids)} PX4 processes")
            
            # Kill each process
            for pid in pids:
                if pid:
                    print(f"Killing PX4 process with PID {pid}")
                    subprocess.run(['kill', '-9', pid], check=False)
        else:
            print("No PX4 processes found")
            
        # Additional cleanup for any other related processes
        subprocess.run(['pkill', '-f', 'px4'], check=False)
        subprocess.run(['pkill', '-f', 'simulator_mavlink'], check=False)
        
        print("Cleanup complete")
        return True
    except Exception as e:
        print(f"Error during cleanup: {e}")
        return False

if __name__ == "__main__":
    success = cleanup_px4()
    sys.exit(0 if success else 1) 
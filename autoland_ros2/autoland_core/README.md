# Autoland Core

Autoland core contains scripts meant to aid the takeoff landing or control of the system.



## Use:

### Bag reading and recovery
this project stores bags as mcap files to play they just run
```bash
ros2 bag play {folder containing mcap files}
```
if the bags have been corrupted, you can fix them by running
```bash
ros2 run autoland_core mcap_recover {mcap bag folder}
```
make sure you've put the mcap cli on your path by following the [installation instructions](https://mcap.dev/guides/cli)

if you still cant play the bag after recovering it, then its because the metadata file is corrupted or missing, to fix run
```bash
ros2 bag reindex {mcap bag folder}
```

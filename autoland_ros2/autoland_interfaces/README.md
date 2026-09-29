# Autoland Interfaces


low level package containsing msg, service and action files for the other autoland components.


### Msgs:


### Srvs:

```c
bool process_current_image
---
bool success
string message
geometry_msgs/Pose landing_pose
bool landing_site_found
float64 confidence_score
```

### Acts:
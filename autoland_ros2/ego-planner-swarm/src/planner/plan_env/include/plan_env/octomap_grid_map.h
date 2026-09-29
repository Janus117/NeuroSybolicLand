#ifndef OCTOMAP_GRID_MAP_H
#define OCTOMAP_GRID_MAP_H

// Replace ROS1 headers with ROS2 equivalents
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <Eigen/Eigen>
#include <unordered_map>

#include <Eigen/StdVector>
#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <iostream>
#include <random>
#include <nav_msgs/msg/odometry.hpp>
#include <queue>
#include <tuple>
#include <visualization_msgs/msg/marker.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

// Replace message_filters headers with ROS2 versions
#include <message_filters/subscriber.hpp>
#include <message_filters/sync_policies/approximate_time.hpp>
#include <message_filters/sync_policies/exact_time.hpp>
#include <message_filters/time_synchronizer.hpp>

#include <octomap/octomap.h>
#include <octomap_msgs/msg/octomap.hpp>
#include <octomap_msgs/conversions.h>
// Note: octomap_msgs conversions header might need to be updated based on ROS2 package

using namespace std;

// GridMap is treated as a helper class using a node, not inheriting from rclcpp::Node,
// to align with the .cpp structure using initMap and a node_ptr_ member.
class GridMap {
public:
    GridMap();
    void initMap(rclcpp::Node::SharedPtr node);
    int getOccupancy(Eigen::Vector3d pos);
    int getInflateOccupancy(Eigen::Vector3d pos);
    double getResolution() const;
    void reset();
    bool getOdomDepthTimeout() { return false; }
    void publishOccupancyPointCloud();
    bool isInMap(const Eigen::Vector3d& pos) const;
    void checkOccupiedPositions();
    typedef std::shared_ptr<GridMap> Ptr;

private:
    rclcpp::Node::SharedPtr node_ptr_;

    // Replace ROS1 subscribers/publishers with ROS2 versions
    rclcpp::Subscription<octomap_msgs::msg::Octomap>::SharedPtr octomap_sub_;
    std::shared_ptr<octomap::OcTree> octree_;

    double resolution_;
    struct EigenVector3iHash {
        std::size_t operator()(const Eigen::Vector3i& v) const {
            std::size_t seed = 0;
            for (int i = 0; i < 3; ++i) {
                seed ^= std::hash<int>()(v[i]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
            }
            return seed;
        }
    };

    // Update callback signature for ROS2
    void octomapCallback(const octomap_msgs::msg::Octomap::SharedPtr msg);
    void clearMap();
    Eigen::Vector3i posToIndex(const Eigen::Vector3d& pos) const;
    Eigen::Vector3d indexToPos(const Eigen::Vector3i& index) const;
};

#endif // GRID_MAP_H

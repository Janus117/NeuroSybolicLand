#include "plan_env/octomap_grid_map.h"

#include <cmath>

GridMap::GridMap() : node_ptr_(nullptr), resolution_(0.1), octree_(std::make_shared<octomap::OcTree>(0.1)) { // Assuming node_ptr_ replaces nh_
    // Default constructor
    RCLCPP_INFO(rclcpp::get_logger("GridMap"), "GridMap constructor called");
}


void GridMap::initMap(rclcpp::Node::SharedPtr node) {
    node_ptr_ = node;
    // Declare and get parameters using ROS2 style
    node->declare_parameter("grid_map.resolution", 0.1);
    resolution_ = node->get_parameter("grid_map.resolution").as_double();

    // Create subscription using ROS2 syntax
    octomap_sub_ = node->create_subscription<octomap_msgs::msg::Octomap>(
        "/octomap_binary", 
        10, 
        std::bind(&GridMap::octomapCallback, this, std::placeholders::_1));

    // Initialize the map
    clearMap();

    RCLCPP_INFO(node_ptr_->get_logger(), "GridMap initialized with resolution: %f", resolution_);
}

Eigen::Vector3d GridMap::indexToPos(const Eigen::Vector3i& index) const {
    return index.cast<double>() * resolution_;
}

int GridMap::getOccupancy(Eigen::Vector3d pos) {
    if (!octree_) {
        RCLCPP_WARN_THROTTLE(
            node_ptr_->get_logger(),
            *node_ptr_->get_clock(),
            1000,  // milliseconds
            "OcTree is not initialized"
        );
        return false;
    }

    octomap::point3d query(pos.x(), pos.y(), pos.z());
    octomap::OcTreeNode* result = octree_->search(query);
    if (result) {
        return octree_->isNodeOccupied(result); // Returns 1 if occupied, 0 if free
    }
    return 0; // Node not found, treat as not occupied (0
}

int GridMap::getInflateOccupancy(Eigen::Vector3d pos) {
    if (!octree_) {
        RCLCPP_WARN_THROTTLE(
            node_ptr_->get_logger(),
            *node_ptr_->get_clock(),
            1000,  // milliseconds
            "OcTree is not initialized"
        );
        return false;
    }

    octomap::point3d query(pos.x(), pos.y(), pos.z());
    if (pos.z() < 0.5) {
        return false;
    }

    float safety_margin_ = 0.6;
    int total_nodes = (safety_margin_ / octree_->getResolution() * 2 + 1) * 
                      (safety_margin_ / octree_->getResolution() * 2 + 1) * 
                      (safety_margin_ / octree_->getResolution() * 2 + 1);
    int num_occupied = 0;

    // Check for collisions within the safety margin
    for (double dx = -safety_margin_; dx <= safety_margin_; dx += octree_->getResolution()) {
        for (double dy = -safety_margin_; dy <= safety_margin_; dy += octree_->getResolution()) {
            for (double dz = -safety_margin_; dz <= safety_margin_; dz += octree_->getResolution()) {
                octomap::point3d check_point = query + octomap::point3d(dx, dy, dz);
                if (check_point.z() < 0) {
                    num_occupied++;
                } else {
                    octomap::OcTreeNode* result = octree_->search(check_point);
                    if (result && octree_->isNodeOccupied(result)) {
                        num_occupied++;
                    }
                }

                if (num_occupied >= 5) {
                    return true; // Collision detected within safety margin
                }
            }
        }
    }
    return false;
}

bool GridMap::isInMap(const Eigen::Vector3d& pos) const {
    if (!octree_) {
        return false;
    }
    
    octomap::point3d query(pos.x(), pos.y(), pos.z());
    octomap::OcTreeNode* result = octree_->search(query);
    
    return result != nullptr;
}

double GridMap::getResolution() const {
    return resolution_;
}

void GridMap::octomapCallback(const octomap_msgs::msg::Octomap::SharedPtr msg) {
    // Convert the binary OctoMap message to an OcTree object
    octomap::AbstractOcTree* abstract_tree = octomap_msgs::binaryMsgToMap(*msg);
    if (abstract_tree) {
        octree_ = std::shared_ptr<octomap::OcTree>(dynamic_cast<octomap::OcTree*>(abstract_tree));
        octree_->setOccupancyThres(0.7);
        resolution_ = octree_->getResolution();
    }
}

void GridMap::clearMap() {
    if (octree_) {
        octree_->clear();
    }
}

Eigen::Vector3i GridMap::posToIndex(const Eigen::Vector3d& pos) const {
    return (pos / resolution_).array().round().cast<int>();
}

void GridMap::reset() {
    clearMap();
    resolution_ = 1;
    RCLCPP_INFO(node_ptr_->get_logger(), "GridMap has been reset. OcTree cleared.");
}
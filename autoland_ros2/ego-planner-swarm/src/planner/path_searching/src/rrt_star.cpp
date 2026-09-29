#include "path_searching/rrt_star.h"
#include <cmath>
#include <algorithm>

RRTStar::RRTStar() : gen_(rd_()), dis_(0.0, 1.0)
{
    setParameters(); // Use default parameters
    setAdaptiveBounds(); // Use default adaptive bounds
    setAdaptiveTimeout(); // Use default adaptive timeout
}

RRTStar::~RRTStar() {}

void RRTStar::initGridMap(GridMap::Ptr occ_map)
{
    grid_map_ = occ_map;
}

void RRTStar::setParameters(double step_size, double search_radius, 
                           double goal_tolerance, int max_iterations)
{
    step_size_ = step_size;
    search_radius_ = search_radius;
    goal_tolerance_ = goal_tolerance;
    max_iterations_ = max_iterations;
}

void RRTStar::setAdaptiveBounds(const Eigen::Vector3d& base_bounds,
                               double expansion_factor, int max_expansions)
{
    base_bounds_ = base_bounds;
    bound_expansion_factor_ = expansion_factor;
    max_bound_expansions_ = max_expansions;
    current_expansion_level_ = 0;
    current_bounds_ = base_bounds_;
}

void RRTStar::setAdaptiveTimeout(double base_timeout, double scaling_factor, double max_timeout)
{
    base_timeout_ = base_timeout;
    timeout_scaling_factor_ = scaling_factor;
    max_timeout_ = max_timeout;
}

RRT_STAR_RET RRTStar::rrtStarSearch(Eigen::Vector3d start_pt, Eigen::Vector3d end_pt)
{
    rclcpp::Time time_start = rclcpp::Clock().now();
    
    // Calculate adaptive timeout based on current bounds
    double adaptive_timeout = calculateAdaptiveTimeout();
    
    clear();
    
    // Check if start and end points are valid
    if (grid_map_->getInflateOccupancy(start_pt) || grid_map_->getInflateOccupancy(end_pt))
    {
        RCLCPP_ERROR(rclcpp::get_logger("rrt_star"), "Start or goal point is in obstacle!");
        return RRT_STAR_RET::INIT_ERR;
    }
    
    // Initialize tree with start node
    auto start_node = std::make_shared<RRTNode>(start_pt);
    start_node->cost = 0.0;
    start_node->id = 0;
    tree_.push_back(start_node);
    
    for (int iter = 0; iter < max_iterations_; ++iter)
    {
        // Sample random point (with goal bias)
        Eigen::Vector3d rand_point;
        if (dis_(gen_) < 0.1) // 10% goal bias
        {
            rand_point = end_pt;
        }
        else
        {
            rand_point = sampleRandomPoint(start_pt, end_pt);
        }
        
        // Find nearest node
        auto nearest_node = findNearestNode(rand_point);
        
        // Steer from nearest node toward random point
        Eigen::Vector3d new_point = steer(nearest_node->position, rand_point);
        
        // Check collision
        if (!isCollisionFree(nearest_node->position, new_point))
            continue;
            
        // Create new node
        auto new_node = std::make_shared<RRTNode>(new_point, nearest_node);
        new_node->cost = nearest_node->cost + (new_point - nearest_node->position).norm();
        new_node->id = tree_.size();
        
        // Find near nodes for rewiring
        auto near_nodes = findNearNodes(new_point, search_radius_);
        
        // Choose parent with minimum cost
        auto best_parent = nearest_node;
        double min_cost = new_node->cost;
        
        for (auto& near_node : near_nodes)
        {
            if (isCollisionFree(near_node->position, new_point))
            {
                double cost = near_node->cost + (new_point - near_node->position).norm();
                if (cost < min_cost)
                {
                    best_parent = near_node;
                    min_cost = cost;
                }
            }
        }
        
        new_node->parent = best_parent;
        new_node->cost = min_cost;
        best_parent->children.push_back(new_node);
        tree_.push_back(new_node);
        
        // Rewire tree
        rewire(new_node, near_nodes);
        
        // Check if goal is reached
        if (isGoalReached(new_point, end_pt))
        {
            goal_node_ = new_node;
            RCLCPP_INFO(rclcpp::get_logger("rrt_star"), 
                       "RRT* found path in %d iterations (timeout: %.2fs)", iter, adaptive_timeout);
            return RRT_STAR_RET::SUCCESS;
        }
        
        // Check adaptive timeout
        rclcpp::Time time_now = rclcpp::Clock().now();
        if ((time_now - time_start).seconds() > adaptive_timeout)
        {
            RCLCPP_WARN(rclcpp::get_logger("rrt_star"), 
                       "RRT* search timeout! Used %.2fs (adaptive timeout for bounds [%.1f,%.1f,%.1f])", 
                       adaptive_timeout, current_bounds_.x(), current_bounds_.y(), current_bounds_.z());
            return RRT_STAR_RET::SEARCH_ERR;
        }
    }
    
    RCLCPP_WARN(rclcpp::get_logger("rrt_star"), 
               "RRT* failed to find path in %d iterations", max_iterations_);
    return RRT_STAR_RET::SEARCH_ERR;
}

RRT_STAR_RET RRTStar::rrtStarSearchWithAdaptiveBounds(Eigen::Vector3d start_pt, Eigen::Vector3d end_pt)
{
    resetBounds();
    initializeBounds(start_pt, end_pt);
    
    RCLCPP_INFO(rclcpp::get_logger("rrt_star"), 
               "Starting RRT* with adaptive bounds [%.1f, %.1f, %.1f] and timeout %.2fs",
               current_bounds_.x(), current_bounds_.y(), current_bounds_.z(), calculateAdaptiveTimeout());
    
    // Try planning with progressively larger bounds and timeouts
    for (int attempt = 0; attempt <= max_bound_expansions_; ++attempt)
    {
        double current_timeout = calculateAdaptiveTimeout();
        
        RCLCPP_INFO(rclcpp::get_logger("rrt_star"), 
                   "RRT* attempt %d with bounds [%.1f, %.1f, %.1f] and timeout %.2fs",
                   attempt + 1, current_bounds_.x(), current_bounds_.y(), current_bounds_.z(), current_timeout);
        
        RRT_STAR_RET result = rrtStarSearch(start_pt, end_pt);
        
        if (result == RRT_STAR_RET::SUCCESS)
        {
            RCLCPP_INFO(rclcpp::get_logger("rrt_star"), 
                       "RRT* succeeded with bound expansion level %d (timeout: %.2fs)", attempt, current_timeout);
            return RRT_STAR_RET::SUCCESS;
        }
        
        if (result == RRT_STAR_RET::INIT_ERR)
        {
            return RRT_STAR_RET::INIT_ERR; // Don't retry for initialization errors
        }
        
        // Expand bounds for next attempt (which will also increase timeout)
        if (attempt < max_bound_expansions_)
        {
            expandBounds();
            double next_timeout = calculateAdaptiveTimeout();
            RCLCPP_WARN(rclcpp::get_logger("rrt_star"), 
                       "RRT* failed with timeout %.2fs, expanding bounds to [%.1f, %.1f, %.1f] with new timeout %.2fs",
                       current_timeout, current_bounds_.x(), current_bounds_.y(), current_bounds_.z(), next_timeout);
        }
    }
    
    RCLCPP_ERROR(rclcpp::get_logger("rrt_star"), 
                "RRT* failed even with maximum bound expansion and timeout %.2fs", calculateAdaptiveTimeout());
    return RRT_STAR_RET::SEARCH_ERR;
}

std::vector<Eigen::Vector3d> RRTStar::getPath()
{
    if (!goal_node_)
        return std::vector<Eigen::Vector3d>();
        
    return reconstructPath(goal_node_);
}

// Adaptive bounds implementation
void RRTStar::initializeBounds(const Eigen::Vector3d& start_pt, const Eigen::Vector3d& end_pt)
{
    // Calculate distance-based minimum bounds
    double distance = (end_pt - start_pt).norm();
    min_bound_distance_ = std::max(distance * 0.5, 5.0); // At least 50% of distance or 5m
    
    // Calculate obstacle complexity
    double complexity = calculateObstacleComplexity(start_pt, end_pt);
    
    // Adjust initial bounds based on complexity and distance
    current_bounds_ = base_bounds_;
    
    // For longer distances, increase bounds
    if (distance > 20.0)
    {
        current_bounds_ *= (1.0 + distance / 50.0);
    }
    
    // For complex environments, start with larger bounds
    if (complexity > 0.3)
    {
        current_bounds_ *= (1.0 + complexity);
    }
    
    // Ensure minimum bounds
    current_bounds_.x() = std::max(current_bounds_.x(), min_bound_distance_);
    current_bounds_.y() = std::max(current_bounds_.y(), min_bound_distance_);
    current_bounds_.z() = std::max(current_bounds_.z(), min_bound_distance_ * 0.6);
}

void RRTStar::expandBounds()
{
    if (current_expansion_level_ < max_bound_expansions_)
    {
        current_expansion_level_++;
        current_bounds_ *= bound_expansion_factor_;
        
        // Cap maximum bounds to prevent excessive computation
        current_bounds_.x() = std::min(current_bounds_.x(), 50.0);
        current_bounds_.y() = std::min(current_bounds_.y(), 50.0);
        current_bounds_.z() = std::min(current_bounds_.z(), 20.0);
    }
}

void RRTStar::resetBounds()
{
    current_expansion_level_ = 0;
    current_bounds_ = base_bounds_;
}

double RRTStar::calculateObstacleComplexity(const Eigen::Vector3d& start_pt, const Eigen::Vector3d& end_pt)
{
    if (!grid_map_) return 0.0;
    
    // Sample points between start and goal to estimate obstacle density
    Eigen::Vector3d direction = end_pt - start_pt;
    double distance = direction.norm();
    
    if (distance < 1e-6) return 0.0;
    
    direction.normalize();
    
    int total_samples = static_cast<int>(distance / 0.5) + 1; // Sample every 0.5m
    int obstacle_count = 0;
    
    for (int i = 0; i <= total_samples; i++)
    {
        double ratio = static_cast<double>(i) / total_samples;
        Eigen::Vector3d sample_pt = start_pt + direction * (distance * ratio);
        
        // Check in a small area around the sample point
        for (double dx = -1.0; dx <= 1.0; dx += 0.5)
        {
            for (double dy = -1.0; dy <= 1.0; dy += 0.5)
            {
                Eigen::Vector3d check_pt = sample_pt + Eigen::Vector3d(dx, dy, 0);
                if (grid_map_->isInMap(check_pt) && grid_map_->getInflateOccupancy(check_pt))
                {
                    obstacle_count++;
                    break; // Found obstacle in this region
                }
            }
        }
    }
    
    return static_cast<double>(obstacle_count) / total_samples;
}

// Helper function implementations (updated to use adaptive bounds)
Eigen::Vector3d RRTStar::sampleRandomPoint(const Eigen::Vector3d& start_pt, const Eigen::Vector3d& end_pt)
{
    // Use adaptive bounds instead of fixed bounds
    Eigen::Vector3d min_bound = start_pt.cwiseMin(end_pt) - current_bounds_;
    Eigen::Vector3d max_bound = start_pt.cwiseMax(end_pt) + current_bounds_;
    
    Eigen::Vector3d point;
    point.x() = min_bound.x() + dis_(gen_) * (max_bound.x() - min_bound.x());
    point.y() = min_bound.y() + dis_(gen_) * (max_bound.y() - min_bound.y());
    point.z() = min_bound.z() + dis_(gen_) * (max_bound.z() - min_bound.z());
    
    return point;
}

std::shared_ptr<RRTNode> RRTStar::findNearestNode(const Eigen::Vector3d& point)
{
    std::shared_ptr<RRTNode> nearest = tree_[0];
    double min_dist = (point - nearest->position).norm();
    
    for (auto& node : tree_)
    {
        double dist = (point - node->position).norm();
        if (dist < min_dist)
        {
            min_dist = dist;
            nearest = node;
        }
    }
    
    return nearest;
}

std::vector<std::shared_ptr<RRTNode>> RRTStar::findNearNodes(const Eigen::Vector3d& point, double radius)
{
    std::vector<std::shared_ptr<RRTNode>> near_nodes;
    
    for (auto& node : tree_)
    {
        if ((point - node->position).norm() <= radius)
        {
            near_nodes.push_back(node);
        }
    }
    
    return near_nodes;
}

Eigen::Vector3d RRTStar::steer(const Eigen::Vector3d& from, const Eigen::Vector3d& to)
{
    Eigen::Vector3d direction = to - from;
    double distance = direction.norm();
    
    if (distance <= step_size_)
        return to;
    
    direction.normalize();
    return from + direction * step_size_;
}

bool RRTStar::isCollisionFree(const Eigen::Vector3d& from, const Eigen::Vector3d& to)
{
    // Simple collision checking - can be improved
    Eigen::Vector3d direction = to - from;
    double distance = direction.norm();
    int steps = std::max(1, (int)(distance / 0.05)); // Check every 5cm
    
    for (int i = 0; i <= steps; ++i)
    {
        Eigen::Vector3d point = from + direction * ((double)i / steps);
        if (!grid_map_->isInMap(point) || grid_map_->getInflateOccupancy(point))
            return false;
    }
    
    return true;
}

bool RRTStar::isGoalReached(const Eigen::Vector3d& point, const Eigen::Vector3d& goal)
{
    return (point - goal).norm() <= goal_tolerance_;
}

void RRTStar::rewire(std::shared_ptr<RRTNode> new_node, 
                    const std::vector<std::shared_ptr<RRTNode>>& near_nodes)
{
    for (auto& near_node : near_nodes)
    {
        if (near_node == new_node->parent)
            continue;
            
        double new_cost = new_node->cost + (near_node->position - new_node->position).norm();
        
        if (new_cost < near_node->cost && isCollisionFree(new_node->position, near_node->position))
        {
            // Remove from old parent's children
            if (near_node->parent)
            {
                auto& siblings = near_node->parent->children;
                siblings.erase(std::remove(siblings.begin(), siblings.end(), near_node), siblings.end());
            }
            
            // Set new parent
            near_node->parent = new_node;
            near_node->cost = new_cost;
            new_node->children.push_back(near_node);
        }
    }
}

std::vector<Eigen::Vector3d> RRTStar::reconstructPath(std::shared_ptr<RRTNode> goal_node)
{
    std::vector<Eigen::Vector3d> path;
    auto current = goal_node;
    
    while (current)
    {
        path.push_back(current->position);
        current = current->parent;
    }
    
    std::reverse(path.begin(), path.end());
    return path;
}

void RRTStar::clear()
{
    tree_.clear();
    goal_node_ = nullptr;
}

double RRTStar::calculateAdaptiveTimeout() const
{
    // Calculate timeout scaling based on current bounds compared to base bounds
    double bound_scale = current_bounds_.norm() / base_bounds_.norm();
    
    // Apply timeout scaling: larger bounds need more time
    double adaptive_timeout = base_timeout_ * std::pow(timeout_scaling_factor_, bound_scale - 1.0);
    
    // Cap the timeout to prevent excessive computation
    adaptive_timeout = std::min(adaptive_timeout, max_timeout_);
    
    // Ensure minimum timeout
    adaptive_timeout = std::max(adaptive_timeout, base_timeout_);
    
    return adaptive_timeout;
}
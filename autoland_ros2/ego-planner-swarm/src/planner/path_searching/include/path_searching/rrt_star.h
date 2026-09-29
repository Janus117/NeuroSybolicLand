#ifndef _RRT_STAR_H_
#define _RRT_STAR_H_

#include <iostream>
#include <rclcpp/rclcpp.hpp>
#include <Eigen/Eigen>
#include <plan_env/octomap_grid_map.h>
#include <vector>
#include <memory>
#include <random>

enum RRT_STAR_RET
{
    SUCCESS,
    INIT_ERR,
    SEARCH_ERR
};

struct RRTNode
{
    Eigen::Vector3d position;
    std::shared_ptr<RRTNode> parent;
    std::vector<std::shared_ptr<RRTNode>> children;
    double cost;
    int id;
    
    RRTNode(const Eigen::Vector3d& pos, std::shared_ptr<RRTNode> par = nullptr) 
        : position(pos), parent(par), cost(0.0), id(0) {}
};

class RRTStar
{
private:
    GridMap::Ptr grid_map_;
    
    // RRT* parameters
    double step_size_;
    double search_radius_;
    double goal_tolerance_;
    int max_iterations_;
    
    // Adaptive bounding parameters
    Eigen::Vector3d base_bounds_;        // Base expansion around start/goal
    Eigen::Vector3d current_bounds_;     // Current adaptive bounds
    double bound_expansion_factor_;      // Factor to expand bounds when planning fails
    int max_bound_expansions_;          // Maximum number of bound expansions
    int current_expansion_level_;       // Current expansion level
    double min_bound_distance_;         // Minimum bound distance based on start-goal distance
    
    // Adaptive timeout parameters
    double base_timeout_;               // Base timeout for default bounds
    double timeout_scaling_factor_;     // Factor to scale timeout with bounds
    double max_timeout_;               // Maximum allowed timeout
    
    // Random number generation
    std::random_device rd_;
    std::mt19937 gen_;
    std::uniform_real_distribution<double> dis_;
    
    // Tree storage
    std::vector<std::shared_ptr<RRTNode>> tree_;
    std::shared_ptr<RRTNode> goal_node_;
    
    // Helper functions
    Eigen::Vector3d sampleRandomPoint(const Eigen::Vector3d& start_pt, const Eigen::Vector3d& end_pt);
    std::shared_ptr<RRTNode> findNearestNode(const Eigen::Vector3d& point);
    std::vector<std::shared_ptr<RRTNode>> findNearNodes(const Eigen::Vector3d& point, double radius);
    Eigen::Vector3d steer(const Eigen::Vector3d& from, const Eigen::Vector3d& to);
    bool isCollisionFree(const Eigen::Vector3d& from, const Eigen::Vector3d& to);
    bool isGoalReached(const Eigen::Vector3d& point, const Eigen::Vector3d& goal);
    double calculateCost(std::shared_ptr<RRTNode> node);
    void rewire(std::shared_ptr<RRTNode> new_node, const std::vector<std::shared_ptr<RRTNode>>& near_nodes);
    std::vector<Eigen::Vector3d> reconstructPath(std::shared_ptr<RRTNode> goal_node);
    
    // Adaptive bounds functions
    void initializeBounds(const Eigen::Vector3d& start_pt, const Eigen::Vector3d& end_pt);
    void expandBounds();
    void resetBounds();
    double calculateObstacleComplexity(const Eigen::Vector3d& start_pt, const Eigen::Vector3d& end_pt);
    
    // Adaptive timeout functions
    double calculateAdaptiveTimeout() const;
    
public:
    typedef std::shared_ptr<RRTStar> Ptr;
    
    RRTStar();
    ~RRTStar();
    
    void initGridMap(GridMap::Ptr occ_map);
    void setParameters(double step_size = 0.2, double search_radius = 1.0, 
                      double goal_tolerance = 0.3, int max_iterations = 5000);
    void setAdaptiveBounds(const Eigen::Vector3d& base_bounds = Eigen::Vector3d(5.0, 5.0, 3.0),
                          double expansion_factor = 1.5, int max_expansions = 3);
    void setAdaptiveTimeout(double base_timeout = 0.2, double scaling_factor = 1.5, double max_timeout = 2.0);
    
    RRT_STAR_RET rrtStarSearch(Eigen::Vector3d start_pt, Eigen::Vector3d end_pt);
    RRT_STAR_RET rrtStarSearchWithAdaptiveBounds(Eigen::Vector3d start_pt, Eigen::Vector3d end_pt);
    std::vector<Eigen::Vector3d> getPath();
    
    void clear();
};

#endif
#include "path_searching/oct_a_star.h"

using namespace std;
using namespace Eigen;

AStar::~AStar()
{
    // Clean up any remaining GridNodes
}

void AStar::initGridMap(GridMap::Ptr occ_map)
{
    grid_map_ = occ_map;
    step_size_ = grid_map_->getResolution();
    inv_step_size_ = 1 / step_size_;
}

double AStar::getHeu(GridNodePtr node1, GridNodePtr node2)
{
    return (node1->position - node2->position).norm();
}

bool AStar::adjustStartEndPoints(Vector3d& start_pt, Vector3d& end_pt)
{
    if (grid_map_->getInflateOccupancy(start_pt))
    {
        ROS_WARN("Start point is inside an obstacle.");
        do
        {
            start_pt = (start_pt - end_pt).normalized() * step_size_ + start_pt;
            if (!grid_map_->isInMap(start_pt))
            {
                return false;
            }
        } while (grid_map_->getInflateOccupancy(start_pt));
    }

    if (grid_map_->getInflateOccupancy(end_pt))
    {
        ROS_WARN("End point is inside an obstacle.");
        do
        {
            end_pt = (end_pt - start_pt).normalized() * step_size_ + end_pt;
            if (!grid_map_->isInMap(end_pt))
            {
                return false;
            }
        } while (grid_map_->getInflateOccupancy(end_pt));
    }

    return true;
}

vector<GridNodePtr> AStar::retrievePath(GridNodePtr current)
{
    vector<GridNodePtr> path;
    while (current != NULL)
    {
        path.push_back(current);
        current = current->cameFrom;
    }
    reverse(path.begin(), path.end());
    return path;
}

ASTAR_RET AStar::AstarSearch(Vector3d start_pt, Vector3d end_pt)
{
    ros::Time time_1 = ros::Time::now();
    ++rounds_;

    if (!adjustStartEndPoints(start_pt, end_pt))
    {
        return ASTAR_RET::INIT_ERR;
    }

    auto startPtr = new GridNode;
    startPtr->position = start_pt;
    startPtr->rounds = rounds_;
    startPtr->gScore = 0;
    startPtr->fScore = getHeu(startPtr, new GridNode{.position = end_pt});
    startPtr->state = GridNode::OPENSET;
    startPtr->cameFrom = NULL;

    openSet_.push(startPtr);

    GridNodePtr current = NULL;
    int num_iter = 0;

    while (!openSet_.empty())
    {
        num_iter++;
        current = openSet_.top();
        openSet_.pop();

        if ((current->position - end_pt).norm() < step_size_)
        {
            gridPath_ = retrievePath(current);
            return ASTAR_RET::SUCCESS;
        }

        current->state = GridNode::CLOSEDSET;

        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dz = -1; dz <= 1; dz++)
                {
                    if (dx == 0 && dy == 0 && dz == 0)
                        continue;

                    Vector3d neighborPos = current->position + Vector3d(dx, dy, dz) * step_size_;

                    if (!grid_map_->isInMap(neighborPos) || grid_map_->getInflateOccupancy(neighborPos))
                        continue;

                    double tentative_gScore = current->gScore + (neighborPos - current->position).norm();

                    auto neighborPtr = new GridNode;
                    neighborPtr->position = neighborPos;
                    neighborPtr->rounds = rounds_;
                    neighborPtr->state = GridNode::OPENSET;
                    neighborPtr->cameFrom = current;
                    neighborPtr->gScore = tentative_gScore;
                    neighborPtr->fScore = tentative_gScore + getHeu(neighborPtr, new GridNode{.position = end_pt});

                    openSet_.push(neighborPtr);
                }

        ros::Time time_2 = ros::Time::now();
        if ((time_2 - time_1).toSec() > 0.2)
        {
            ROS_WARN("Failed in A star path searching !!! 0.2 seconds time limit exceeded.");
            return ASTAR_RET::SEARCH_ERR;
        }
    }

    return ASTAR_RET::SEARCH_ERR;
}

vector<Vector3d> AStar::getPath()
{
    vector<Vector3d> path;
    for (auto ptr : gridPath_)
        path.push_back(ptr->position);
    return path;
}
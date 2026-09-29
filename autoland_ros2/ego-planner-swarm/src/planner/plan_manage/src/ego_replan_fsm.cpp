#include <ego_planner/ego_replan_fsm.h>
#include <rclcpp/qos.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>

namespace ego_planner
{

  void EGOReplanFSM::init(rclcpp::Node::SharedPtr &node)
  {
    node_ = node;
    
    current_wp_ = 0;
    exec_state_ = FSM_EXEC_STATE::INIT;
    have_target_ = false;
    have_odom_ = false;
    have_recv_pre_agent_ = false;

    // Initialize adaptive replanning system
    last_replan_time_ = 0.0;
    adaptive_replan_interval_ = 2.0; // Start with 2-second interval
    environment_complexity_level_ = 1; // Start with sparse assumption
    use_straight_line_mode_ = false;
    last_complexity_check_ = rclcpp::Clock().now();

    // Configure QoS profile for MAVROS subscribers (BEST_EFFORT)
    rclcpp::QoS mavros_qos(5);
    mavros_qos.reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
    mavros_qos.durability(RMW_QOS_POLICY_DURABILITY_VOLATILE);
    mavros_qos.history(RMW_QOS_POLICY_HISTORY_KEEP_LAST);

    node_->declare_parameter("fsm/flight_type", -1);
    node_->declare_parameter("fsm/thresh_replan_time", -1.0);
    node_->declare_parameter("fsm/thresh_no_replan_meter", -1.0);
    node_->declare_parameter("fsm/planning_horizon", -1.0);
    node_->declare_parameter("fsm/planning_horizen_time", -1.0);
    node_->declare_parameter("fsm/emergency_time", 1.0);
    node_->declare_parameter("fsm/realworld_experiment", false);
    node_->declare_parameter("fsm/fail_safe", true);

    node_->get_parameter("fsm/flight_type", target_type_);
    node_->get_parameter("fsm/thresh_replan_time", replan_thresh_);
    node_->get_parameter("fsm/thresh_no_replan_meter", no_replan_thresh_);
    node_->get_parameter("fsm/planning_horizon", planning_horizen_);
    node_->get_parameter("fsm/planning_horizen_time", planning_horizen_time_);
    node_->get_parameter("fsm/emergency_time", emergency_time_);
    node_->get_parameter("fsm/realworld_experiment", flag_realworld_experiment_);
    node_->get_parameter("fsm/fail_safe", enable_fail_safe_);

    have_trigger_ = !flag_realworld_experiment_;

    node_->declare_parameter("fsm/waypoint_num", -1);
    node_->get_parameter("fsm/waypoint_num", waypoint_num_);

    for (int i = 0; i < waypoint_num_; i++)
    {
      node_->declare_parameter("fsm/waypoint" + to_string(i) + "_x", -1.0);
      node_->declare_parameter("fsm/waypoint" + to_string(i) + "_y", -1.0);
      node_->declare_parameter("fsm/waypoint" + to_string(i) + "_z", -1.0);

      node_->get_parameter("fsm/waypoint" + to_string(i) + "_x", waypoints_[i][0]);
      node_->get_parameter("fsm/waypoint" + to_string(i) + "_y", waypoints_[i][1]);
      node_->get_parameter("fsm/waypoint" + to_string(i) + "_z", waypoints_[i][2]);
    }

    /* initialize main modules */
    visualization_.reset(new PlanningVisualization(node_));

    planner_manager_.reset(new EGOPlannerManager);

    planner_manager_->initPlanModules(node_, visualization_);

    planner_manager_->deliverTrajToOptimizer(); // store trajectories
    planner_manager_->setDroneIdtoOpt();

    /* callback*/
    exec_timer_ = node_->create_wall_timer(std::chrono::milliseconds(10),
                                           std::bind(&EGOReplanFSM::execFSMCallback, this));

    safety_timer_ = node_->create_wall_timer(std::chrono::milliseconds(50),
                                             std::bind(&EGOReplanFSM::checkCollisionCallback, this));

    // Add request processor timer for handling queued planning requests
    request_processor_timer_ = node_->create_wall_timer(std::chrono::milliseconds(20),
                                                        std::bind(&EGOReplanFSM::processRequestsCallback, this));

    odom_sub_ = node_->create_subscription<nav_msgs::msg::Odometry>(
        "odom_world",
        mavros_qos,
        [this](const std::shared_ptr<const nav_msgs::msg::Odometry> &msg)
        {
          this->odometryCallback(msg);
        });

    if (planner_manager_->pp_.drone_id >= 1)
    {
      string sub_topic_name = string("/drone_") + std::to_string(planner_manager_->pp_.drone_id - 1) + string("_planning/swarm_trajs");
      swarm_trajs_sub_ = node_->create_subscription<traj_utils::msg::MultiBsplines>(
          sub_topic_name,
          10,
          [this](const std::shared_ptr<const traj_utils::msg::MultiBsplines> &msg)
          {
            this->swarmTrajsCallback(msg);
          });
    }

    // ros2 中topic名字中不能出现负号，单机id是-1需要处理
    // string pub_topic_name = string("/drone_") + std::to_string(planner_manager_->pp_.drone_id) + string("_planning/swarm_trajs");
    string pub_topic_name;
    if (planner_manager_->pp_.drone_id <= -1)
    {
      RCLCPP_INFO(node_->get_logger(), "single drone:%d", planner_manager_->pp_.drone_id);
      pub_topic_name = string("/drone_") + "single" + string("_planning/swarm_trajs");
    }else
    {
      pub_topic_name = string("/drone_") + std::to_string(planner_manager_->pp_.drone_id) + string("_planning/swarm_trajs");
    }
    
    swarm_trajs_pub_ = node_->create_publisher<traj_utils::msg::MultiBsplines>(pub_topic_name, 10);

    broadcast_bspline_pub_ = node_->create_publisher<traj_utils::msg::Bspline>("planning/broadcast_bspline_from_planner", 10);
    broadcast_bspline_sub_ = node_->create_subscription<traj_utils::msg::Bspline>(
        "planning/broadcast_bspline_to_planner",
        100,
        [this](const std::shared_ptr<const traj_utils::msg::Bspline> &msg)
        {
          this->BroadcastBsplineCallback(msg);
        });

    bspline_pub_ = node_->create_publisher<traj_utils::msg::Bspline>("planning/bspline", 10);
    data_disp_pub_ = node_->create_publisher<traj_utils::msg::DataDisp>("planning/data_display", 100);

    if (target_type_ == TARGET_TYPE::MANUAL_TARGET)
    {
      waypoint_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
          "/planning/goal",
          1,
          [this](const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg)
          {
            this->waypointCallback(msg);
          });
    }
    else if (target_type_ == TARGET_TYPE::PRESET_TARGET)
    {
      trigger_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
          "/traj_start_trigger",
          1,
          [this](const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg)
          {
            this->triggerCallback(msg);
          });

      RCLCPP_INFO(node_->get_logger(), "Wait for 1 second.");
      int count = 0;
      while (rclcpp::ok() && count++ < 1000)
      {
        rclcpp::spin_some(node_);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      RCLCPP_WARN(node_->get_logger(), "Waiting for trigger from [n3ctrl] from RC");

      while (rclcpp::ok() && (!have_odom_ || !have_trigger_))
      {
        rclcpp::spin_some(node_);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      readGivenWps();
    }
    else
      cout << "Wrong target_type_ value! target_type_=" << target_type_ << endl;
  }

  void EGOReplanFSM::readGivenWps()
  {
    if (waypoint_num_ <= 0)
    {
      RCLCPP_ERROR(node_->get_logger(), "Wrong waypoint_num_ = %d", waypoint_num_);
      return;
    }

    wps_.resize(waypoint_num_);
    for (int i = 0; i < waypoint_num_; i++)
    {
      wps_[i](0) = waypoints_[i][0];
      wps_[i](1) = waypoints_[i][1];
      wps_[i](2) = waypoints_[i][2];
    }

    // 用 visualization_->displayGoalPoint() 方法对waypoint进行可视化
    for (size_t i = 0; i < (size_t)waypoint_num_; i++)
    {
      visualization_->displayGoalPoint(wps_[i], Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, i);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // plan first global waypoint using thread-safe method
    wp_id_ = 0;
    addPlanningRequest(wps_[wp_id_], false);
  }

  void EGOReplanFSM::planNextWaypoint(const Eigen::Vector3d next_wp)
  {
    bool success = false;
    success = planner_manager_->planGlobalTraj(odom_pos_, odom_vel_, Eigen::Vector3d::Zero(), next_wp, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());

    if (success)
    {
      end_pt_ = next_wp;

      constexpr double step_size_t = 0.1;
      int i_end = floor(planner_manager_->global_data_.global_duration_ / step_size_t);
      vector<Eigen::Vector3d> gloabl_traj(i_end);
      for (int i = 0; i < i_end; i++)
      {
        gloabl_traj[i] = planner_manager_->global_data_.global_traj_.evaluate(i * step_size_t);
      }

      end_vel_.setZero();
      have_target_ = true;
      have_new_target_ = true;

      /*** FSM状态转换 ***/
      if (exec_state_ == WAIT_TARGET)
        changeFSMExecState(GEN_NEW_TRAJ, "TRIG");
      else
      {
        while (exec_state_ != EXEC_TRAJ)
        {
          rclcpp::spin_some(node_);
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        changeFSMExecState(REPLAN_TRAJ, "TRIG");
      }

      visualization_->displayGlobalPathList(gloabl_traj, 0.1, 0);
    }
    else
    {
      RCLCPP_ERROR(node_->get_logger(), "Unable to generate global trajectory!");
    }
  }

  void EGOReplanFSM::triggerCallback(const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg)
  {
    have_trigger_ = true;
    cout << "Triggered!" << endl;
    init_pt_ = odom_pos_;
  }

  void EGOReplanFSM::waypointCallback(const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg)
  {
    if (msg->pose.position.z < -0.1)
      return;

    cout << "Triggered!" << endl;

    {
      std::lock_guard<std::mutex> lock(fsm_mutex_);
      init_pt_ = odom_pos_;
    }

    Eigen::Vector3d end_wp(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);

    // Use thread-safe request queuing instead of direct planning
    addPlanningRequest(end_wp, false);
  }

  void EGOReplanFSM::odometryCallback(const std::shared_ptr<const nav_msgs::msg::Odometry> &msg)
  {
    odom_pos_(0) = msg->pose.pose.position.x;
    odom_pos_(1) = msg->pose.pose.position.y;
    odom_pos_(2) = msg->pose.pose.position.z;

    // Since PoseStamped doesn't have velocity, we'll keep the previous velocity
    // or set it to zero if this is the first message
    if (!have_odom_)
    {
      odom_vel_.setZero();
    }

    odom_orient_.w() = msg->pose.pose.orientation.w;
    odom_orient_.x() = msg->pose.pose.orientation.x;
    odom_orient_.y() = msg->pose.pose.orientation.y;
    odom_orient_.z() = msg->pose.pose.orientation.z;

    have_odom_ = true;
  }

  void EGOReplanFSM::BroadcastBsplineCallback(const std::shared_ptr<const traj_utils::msg::Bspline> &msg)
  {
    size_t id = msg->drone_id;
    if ((int)id == planner_manager_->pp_.drone_id)
      return;

    rclcpp::Clock clock(RCL_SYSTEM_TIME);  // 确保使用当前节点的时间源
    auto msg_time = rclcpp::Time(msg->start_time, clock.get_clock_type());
    
    if (abs((rclcpp::Clock().now() - msg_time).seconds()) > 0.25)
    {
      RCLCPP_ERROR(node_->get_logger(), "Time difference is too large! Local - Remote Agent %d = %fs",
                   msg->drone_id, (rclcpp::Clock().now() - msg_time).seconds());
      return;
    }

    // 路径缓冲区初始化
    if (planner_manager_->swarm_trajs_buf_.size() <= id)
    {
      for (size_t i = planner_manager_->swarm_trajs_buf_.size(); i <= id; i++)
      {
        OneTrajDataOfSwarm blank;
        blank.drone_id = -1;
        planner_manager_->swarm_trajs_buf_.push_back(blank);
      }
    }

    /* Test distance to the agent */
    Eigen::Vector3d cp0(msg->pos_pts[0].x, msg->pos_pts[0].y, msg->pos_pts[0].z);
    Eigen::Vector3d cp1(msg->pos_pts[1].x, msg->pos_pts[1].y, msg->pos_pts[1].z);
    Eigen::Vector3d cp2(msg->pos_pts[2].x, msg->pos_pts[2].y, msg->pos_pts[2].z);
    Eigen::Vector3d swarm_start_pt = (cp0 + 4 * cp1 + cp2) / 6;
    
    Eigen::Vector3d current_odom_pos;
    {
      std::lock_guard<std::mutex> lock(fsm_mutex_);
      current_odom_pos = odom_pos_;
    }
    
    if ((swarm_start_pt - current_odom_pos).norm() > planning_horizen_ * 4.0f / 3.0f)
    {
      planner_manager_->swarm_trajs_buf_[id].drone_id = -1;
      return; // if the current drone is too far to the received agent.
    }

    /* Store data */
    Eigen::MatrixXd pos_pts(3, msg->pos_pts.size());
    Eigen::VectorXd knots(msg->knots.size());
    for (size_t j = 0; j < msg->knots.size(); ++j)
    {
      knots(j) = msg->knots[j];
    }
    for (size_t j = 0; j < msg->pos_pts.size(); ++j)
    {
      pos_pts(0, j) = msg->pos_pts[j].x;
      pos_pts(1, j) = msg->pos_pts[j].y;
      pos_pts(2, j) = msg->pos_pts[j].z;
    }

    planner_manager_->swarm_trajs_buf_[id].drone_id = id;

    // 计算路径持续时间
    if (msg->order % 2)
    {
      double cutback = (double)msg->order / 2 + 1.5;
      planner_manager_->swarm_trajs_buf_[id].duration_ = msg->knots[msg->knots.size() - ceil(cutback)];
    }
    else
    {
      double cutback = (double)msg->order / 2 + 1.5;
      planner_manager_->swarm_trajs_buf_[id].duration_ = (msg->knots[msg->knots.size() - floor(cutback)] + msg->knots[msg->knots.size() - ceil(cutback)]) / 2;
    }

    // 生成bspline并存储
    UniformBspline pos_traj(pos_pts, msg->order, msg->knots[1] - msg->knots[0]);
    pos_traj.setKnot(knots);
    planner_manager_->swarm_trajs_buf_[id].position_traj_ = pos_traj;

    planner_manager_->swarm_trajs_buf_[id].start_pos_ = planner_manager_->swarm_trajs_buf_[id].position_traj_.evaluateDeBoorT(0);

    planner_manager_->swarm_trajs_buf_[id].start_time_ = msg->start_time;

    /* Check Collision */
    if (planner_manager_->checkCollision(id))
    {
      safeChangeFSMExecState(REPLAN_TRAJ, "TRAJ_CHECK");
    }
  }

  void EGOReplanFSM::swarmTrajsCallback(const std::shared_ptr<const traj_utils::msg::MultiBsplines> &msg)
  {

    multi_bspline_msgs_buf_.traj.clear();
    multi_bspline_msgs_buf_ = *msg;

    if (!have_odom_)
    {
      RCLCPP_ERROR(node_->get_logger(), "swarmTrajsCallback(): no odom!, return.");
      return;
    }

    if ((int)msg->traj.size() != msg->drone_id_from + 1) // drone_id must start from 0
    {
      RCLCPP_ERROR(node_->get_logger(), "Wrong trajectory size!msg->traj.size()=%d, msg->drone_id_from+1=%d", (int)msg->traj.size(), msg->drone_id_from + 1);
      return;
    }

    if (msg->traj[0].order != 3) // only support B-spline order equals 3.
    {
      RCLCPP_ERROR(node_->get_logger(), "Only support B-spline order equals 3.");
      return;
    }

    // Step 1. receive the trajectories
    planner_manager_->swarm_trajs_buf_.clear();
    planner_manager_->swarm_trajs_buf_.resize(msg->traj.size());

    // 处理每条路径
    for (size_t i = 0; i < msg->traj.size(); i++)
    {

      Eigen::Vector3d cp0(msg->traj[i].pos_pts[0].x, msg->traj[i].pos_pts[0].y, msg->traj[i].pos_pts[0].z);
      Eigen::Vector3d cp1(msg->traj[i].pos_pts[1].x, msg->traj[i].pos_pts[1].y, msg->traj[i].pos_pts[1].z);
      Eigen::Vector3d cp2(msg->traj[i].pos_pts[2].x, msg->traj[i].pos_pts[2].y, msg->traj[i].pos_pts[2].z);
      Eigen::Vector3d swarm_start_pt = (cp0 + 4 * cp1 + cp2) / 6;
      if ((swarm_start_pt - odom_pos_).norm() > planning_horizen_ * 4.0f / 3.0f)
      {
        planner_manager_->swarm_trajs_buf_[i].drone_id = -1;
        continue;
      }

      // 存储路径控制点和节点
      Eigen::MatrixXd pos_pts(3, msg->traj[i].pos_pts.size());
      Eigen::VectorXd knots(msg->traj[i].knots.size());
      for (size_t j = 0; j < msg->traj[i].knots.size(); ++j)
      {
        knots(j) = msg->traj[i].knots[j];
      }
      for (size_t j = 0; j < msg->traj[i].pos_pts.size(); ++j)
      {
        pos_pts(0, j) = msg->traj[i].pos_pts[j].x;
        pos_pts(1, j) = msg->traj[i].pos_pts[j].y;
        pos_pts(2, j) = msg->traj[i].pos_pts[j].z;
      }

      planner_manager_->swarm_trajs_buf_[i].drone_id = i;

      // 计算路径持续时间
      if (msg->traj[i].order % 2)
      {
        double cutback = (double)msg->traj[i].order / 2 + 1.5;
        planner_manager_->swarm_trajs_buf_[i].duration_ = msg->traj[i].knots[msg->traj[i].knots.size() - ceil(cutback)];
      }
      else
      {
        double cutback = (double)msg->traj[i].order / 2 + 1.5;
        planner_manager_->swarm_trajs_buf_[i].duration_ = (msg->traj[i].knots[msg->traj[i].knots.size() - floor(cutback)] + msg->traj[i].knots[msg->traj[i].knots.size() - ceil(cutback)]) / 2;
      }

      // planner_manager_->swarm_trajs_buf_[i].position_traj_ =
      UniformBspline pos_traj(pos_pts, msg->traj[i].order, msg->traj[i].knots[1] - msg->traj[i].knots[0]);
      pos_traj.setKnot(knots);
      planner_manager_->swarm_trajs_buf_[i].position_traj_ = pos_traj;

      planner_manager_->swarm_trajs_buf_[i].start_pos_ = planner_manager_->swarm_trajs_buf_[i].position_traj_.evaluateDeBoorT(0);

      planner_manager_->swarm_trajs_buf_[i].start_time_ = msg->traj[i].start_time;
    }

    have_recv_pre_agent_ = true;
  }

  void EGOReplanFSM::changeFSMExecState(FSM_EXEC_STATE new_state, string pos_call)
  {

    if (new_state == exec_state_)
      continously_called_times_++;
    else
      continously_called_times_ = 1;

    static string state_str[8] = {"INIT", "WAIT_TARGET", "GEN_NEW_TRAJ", "REPLAN_TRAJ", "EXEC_TRAJ", "EMERGENCY_STOP", "SEQUENTIAL_START"};
    int pre_s = int(exec_state_);
    exec_state_ = new_state;
    cout << "[" + pos_call + "]: from " + state_str[pre_s] + " to " + state_str[int(new_state)] << endl;
  }

  std::pair<int, EGOReplanFSM::FSM_EXEC_STATE> EGOReplanFSM::timesOfConsecutiveStateCalls()
  {
    return std::pair<int, FSM_EXEC_STATE>(continously_called_times_, exec_state_);
  }

  void EGOReplanFSM::printFSMExecState()
  {
    static string state_str[8] = {"INIT", "WAIT_TARGET", "GEN_NEW_TRAJ", "REPLAN_TRAJ", "EXEC_TRAJ", "EMERGENCY_STOP", "SEQUENTIAL_START"};

    cout << "[FSM]: state: " + state_str[int(exec_state_)] << endl;
  }

  void EGOReplanFSM::execFSMCallback()
  {
    exec_timer_->cancel(); // To avoid blockage

    static int fsm_num = 0;
    fsm_num++;
    if (fsm_num == 100)
    {
      printFSMExecState();
      if (!have_odom_)
        cout << "no odom." << endl;
      if (!have_target_)
        cout << "wait for goal or trigger." << endl;
      fsm_num = 0;
    }

    // Use thread-safe state access
    auto current_state = safeGetFSMExecState();

    switch (current_state)
    {
    case INIT:
    {
      if (!have_odom_)
      {
        goto force_return;
      }
      safeChangeFSMExecState(WAIT_TARGET, "FSM");
      break;
    }

    case WAIT_TARGET:
    {
      if (!have_target_ || !have_trigger_)
        goto force_return;
      else
      {
        safeChangeFSMExecState(SEQUENTIAL_START, "FSM");
      }
      break;
    }

    case SEQUENTIAL_START: // for swarm
    {
      if (planner_manager_->pp_.drone_id <= 0 || (planner_manager_->pp_.drone_id >= 1 && have_recv_pre_agent_))
      {
        if (have_odom_ && have_target_ && have_trigger_)
        {
          bool success = planFromGlobalTraj(10); // zx-todo
          if (success)
          {
            safeChangeFSMExecState(EXEC_TRAJ, "FSM");

            publishSwarmTrajs(true);
          }
          else
          {
            RCLCPP_ERROR(node_->get_logger(), "Failed to generate the first trajectory!!!");
            safeChangeFSMExecState(SEQUENTIAL_START, "FSM");
          }
        }
        else
        {
          RCLCPP_ERROR(node_->get_logger(), "No odom or no target! have_odom_=%d, have_target_=%d", have_odom_, have_target_);
        }
      }

      break;
    }

    case GEN_NEW_TRAJ:
    {

      bool success = planFromGlobalTraj(10); // zx-todo
      if (success)
      {
        safeChangeFSMExecState(EXEC_TRAJ, "FSM");
        flag_escape_emergency_ = true;
        publishSwarmTrajs(false);
      }
      else
      {
        safeChangeFSMExecState(GEN_NEW_TRAJ, "FSM");
      }
      break;
    }

    case REPLAN_TRAJ:
    {

      if (planFromCurrentTraj(1))
      {
        safeChangeFSMExecState(EXEC_TRAJ, "FSM");
        publishSwarmTrajs(false);
      }
      else
      {
        safeChangeFSMExecState(REPLAN_TRAJ, "FSM");
      }

      break;
    }

    case EXEC_TRAJ:
    {
      /* determine if need to replan */
      LocalTrajData *info = &planner_manager_->local_data_;
      rclcpp::Time time_now = rclcpp::Clock().now();
      double t_cur = (time_now - info->start_time_).seconds();
      t_cur = std::min(info->duration_, t_cur);

      Eigen::Vector3d pos = info->position_traj_.evaluateDeBoorT(t_cur);
      
      // Check if drone is very close to the final goal
      double dist_to_goal = (end_pt_ - pos).norm();
      double dist_to_goal_from_odom = (end_pt_ - odom_pos_).norm();
      
      /* Handle waypoint transitions */
      if ((target_type_ == TARGET_TYPE::PRESET_TARGET) &&
          (wp_id_ < waypoint_num_ - 1) &&
          dist_to_goal < no_replan_thresh_)
      {
        wp_id_++;
        // Use thread-safe request instead of direct planning
        addPlanningRequest(wps_[wp_id_], false);
      }
      /* Handle goal reached - improved detection */
      else if (dist_to_goal_from_odom < 0.5 || // Very close to goal from odometry
               (dist_to_goal < 0.3) || // Close to goal from trajectory
               ((local_target_pt_ - end_pt_).norm() < 1e-3 && t_cur > info->duration_ - 1e-2)) // Original condition
      {
        RCLCPP_INFO(node_->get_logger(), "Goal reached! Distance to goal: %.2fm", dist_to_goal_from_odom);
        
        {
          std::lock_guard<std::mutex> lock(fsm_mutex_);
          have_target_ = false;
          have_trigger_ = false;
          use_straight_line_mode_ = false; // Reset straight-line mode
        }

        if (target_type_ == TARGET_TYPE::PRESET_TARGET)
        {
          wp_id_ = 0;
          addPlanningRequest(wps_[wp_id_], false);
        }

        safeChangeFSMExecState(WAIT_TARGET, "FSM");
        goto force_return;
      }
      /* Handle near goal but need to continue */
      else if ((local_target_pt_ - end_pt_).norm() < 1e-3 && // close to the global target
               dist_to_goal > no_replan_thresh_ && shouldReplan())
      {
        safeChangeFSMExecState(REPLAN_TRAJ, "FSM");
      }
      /* Use new adaptive replanning logic */
      else if (shouldReplan())
      {
        safeChangeFSMExecState(REPLAN_TRAJ, "FSM");
      }

      break;
    }

    case EMERGENCY_STOP:
    {

      if (flag_escape_emergency_) // Avoiding repeated calls
      {
        callEmergencyStop(odom_pos_);
      }
      else
      {
        if (enable_fail_safe_ && odom_vel_.norm() < 0.1)
          safeChangeFSMExecState(GEN_NEW_TRAJ, "FSM");
      }

      flag_escape_emergency_ = false;
      break;
    }
    }

    data_disp_.header.stamp = rclcpp::Clock().now();
    data_disp_pub_->publish(data_disp_);

  force_return:;
    // exec_timer_.start();
    if (exec_timer_ && exec_timer_->is_canceled())
    {
      // 取消状态下无需重新创建，可以复用现有计时器
      exec_timer_->reset();
    }
  }

  bool EGOReplanFSM::planFromGlobalTraj(const int trial_times /*=1*/) // zx-todo
  {
    start_pt_ = odom_pos_;
    start_vel_ = odom_vel_;
    start_acc_.setZero();

    bool flag_random_poly_init;
    if (timesOfConsecutiveStateCalls().first == 1)
      flag_random_poly_init = false;
    else
      flag_random_poly_init = true;

    for (int i = 0; i < trial_times; i++)
    {
      if (callReboundReplan(true, flag_random_poly_init))
      {
        return true;
      }
    }
    return false;
  }

  bool EGOReplanFSM::planFromCurrentTraj(const int trial_times /*=1*/)
  {

    LocalTrajData *info = &planner_manager_->local_data_;
    // ros::Time time_now = ros::Time::now();
    auto time_now = rclcpp::Clock().now();
    // double t_cur = (time_now - info->start_time_).toSec();
    double t_cur = (time_now - info->start_time_).seconds();
    // std::cout << "t_cur: " << t_cur << std::endl;

    start_pt_ = info->position_traj_.evaluateDeBoorT(t_cur);
    start_vel_ = info->velocity_traj_.evaluateDeBoorT(t_cur);
    start_acc_ = info->acceleration_traj_.evaluateDeBoorT(t_cur);
    // start_pt_ = odom_pos_;
    // start_vel_ = odom_vel_;
    // start_acc_.setZero();

    bool success = callReboundReplan(false, false);
    // bool success = callReboundReplan(true, false);

    if (!success)
    {
      success = callReboundReplan(true, false);
      // success = callReboundReplan(false, false);
      if (!success)
      {
        for (int i = 0; i < trial_times; i++)
        {
          success = callReboundReplan(true, true);
          if (success)
            break;
        }
        if (!success)
        {
          return false;
        }
      }
    }

    return true;
  }

  void EGOReplanFSM::checkCollisionCallback()
  {
    LocalTrajData *info = &planner_manager_->local_data_;
    auto map = planner_manager_->grid_map_;
    
    auto current_state = safeGetFSMExecState();
    if (current_state == WAIT_TARGET || info->start_time_.seconds() < 1e-5)
      return;

    /* ---------- check lost of depth ---------- */
    if (map->getOdomDepthTimeout())
    {
      RCLCPP_ERROR(node_->get_logger(), "Depth Lost! EMERGENCY_STOP");

      enable_fail_safe_ = false;
      safeChangeFSMExecState(EMERGENCY_STOP, "SAFETY");
    }

    /* ---------- check trajectory ---------- */
    constexpr double time_step = 0.01;
    double t_cur = (rclcpp::Clock().now() - info->start_time_).seconds();

    Eigen::Vector3d p_cur = info->position_traj_.evaluateDeBoorT(t_cur);
    const double CLEARANCE = 1.0 * planner_manager_->getSwarmClearance();
    double t_cur_global = rclcpp::Clock().now().seconds();

    double t_2_3 = info->duration_ * 2 / 3;
    for (double t = t_cur; t < info->duration_; t += time_step)
    {
      if (t_cur < t_2_3 && t >= t_2_3) // If t_cur < t_2_3, only the first 2/3 partition of the trajectory is considered valid and will get checked.
        break;

      bool occ = false;
      occ |= map->getInflateOccupancy(info->position_traj_.evaluateDeBoorT(t));

      for (size_t id = 0; id < planner_manager_->swarm_trajs_buf_.size(); id++)
      {
        if ((planner_manager_->swarm_trajs_buf_.at(id).drone_id != (int)id) || (planner_manager_->swarm_trajs_buf_.at(id).drone_id == planner_manager_->pp_.drone_id))
        {
          continue;
        }

        double t_X = t_cur_global - planner_manager_->swarm_trajs_buf_.at(id).start_time_.seconds();
        Eigen::Vector3d swarm_pridicted = planner_manager_->swarm_trajs_buf_.at(id).position_traj_.evaluateDeBoorT(t_X);
        double dist = (p_cur - swarm_pridicted).norm();

        if (dist < CLEARANCE)
        {
          occ = true;
          break;
        }
      }

      if (occ)
      {
        if (planFromCurrentTraj()) // Make a chance
        {
          safeChangeFSMExecState(EXEC_TRAJ, "SAFETY");
          publishSwarmTrajs(false);
          return;
        }
        else
        {
          if (t - t_cur < emergency_time_) // 0.8s of emergency time
          {
            RCLCPP_WARN(node_->get_logger(), "Suddenly discovered obstacles. emergency stop! time=%f", t - t_cur);

            safeChangeFSMExecState(EMERGENCY_STOP, "SAFETY");
          }
          else
          {
            RCLCPP_WARN(node_->get_logger(), "current traj in collision, replan.");
            safeChangeFSMExecState(REPLAN_TRAJ, "SAFETY");
          }
          return;
        }
        break;
      }
    }
  }

  bool EGOReplanFSM::callReboundReplan(bool flag_use_poly_init, bool flag_randomPolyTraj)
  {

    getLocalTarget();

    bool plan_and_refine_success =
        planner_manager_->reboundReplan(start_pt_, start_vel_, start_acc_, local_target_pt_, local_target_vel_, (have_new_target_ || flag_use_poly_init), flag_randomPolyTraj);
    have_new_target_ = false;

    cout << "refine_success=" << plan_and_refine_success << endl;

    if (plan_and_refine_success)
    {

      auto info = &planner_manager_->local_data_;

      traj_utils::msg::Bspline bspline;
      bspline.order = 3;
      bspline.start_time = info->start_time_;
      bspline.traj_id = info->traj_id_;

      Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
      bspline.pos_pts.reserve(pos_pts.cols());
      for (int i = 0; i < pos_pts.cols(); ++i)
      {
        geometry_msgs::msg::Point pt;
        pt.x = pos_pts(0, i);
        pt.y = pos_pts(1, i);
        pt.z = pos_pts(2, i);
        bspline.pos_pts.push_back(pt);
      }

      Eigen::VectorXd knots = info->position_traj_.getKnot();

      bspline.knots.reserve(knots.rows());
      for (int i = 0; i < knots.rows(); ++i)
      {
        bspline.knots.push_back(knots(i));
      }

      /* 1. publish traj to traj_server */
      bspline_pub_->publish(bspline);

      /* 2. publish traj to the next drone of swarm */

      /* 3. publish traj for visualization */
      visualization_->displayOptimalList(info->position_traj_.get_control_points(), 0);
    }

    return plan_and_refine_success;
  }

  void EGOReplanFSM::publishSwarmTrajs(bool startup_pub)
  {
    auto info = &planner_manager_->local_data_;

    traj_utils::msg::Bspline bspline;
    bspline.order = 3;
    bspline.start_time = info->start_time_;
    bspline.drone_id = planner_manager_->pp_.drone_id;
    bspline.traj_id = info->traj_id_;

    Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
    bspline.pos_pts.reserve(pos_pts.cols());
    for (int i = 0; i < pos_pts.cols(); ++i)
    {
      geometry_msgs::msg::Point pt;
      pt.x = pos_pts(0, i);
      pt.y = pos_pts(1, i);
      pt.z = pos_pts(2, i);
      bspline.pos_pts.push_back(pt);
    }

    Eigen::VectorXd knots = info->position_traj_.getKnot();

    bspline.knots.reserve(knots.rows());
    for (int i = 0; i < knots.rows(); ++i)
    {
      bspline.knots.push_back(knots(i));
    }

    if (startup_pub)
    {
      multi_bspline_msgs_buf_.drone_id_from = planner_manager_->pp_.drone_id; // zx-todo
      if ((int)multi_bspline_msgs_buf_.traj.size() == planner_manager_->pp_.drone_id + 1)
      {
        multi_bspline_msgs_buf_.traj.back() = bspline;
      }
      else if ((int)multi_bspline_msgs_buf_.traj.size() == planner_manager_->pp_.drone_id)
      {
        multi_bspline_msgs_buf_.traj.push_back(bspline);
      }
      else
      {
        RCLCPP_ERROR(node_->get_logger(), "Wrong traj nums and drone_id pair!!! traj.size()=%d, drone_id=%d", (int)multi_bspline_msgs_buf_.traj.size(), planner_manager_->pp_.drone_id);
        // return plan_and_refine_success;
      }
      // swarm_trajs_pub_.publish(multi_bspline_msgs_buf_);
      swarm_trajs_pub_->publish(multi_bspline_msgs_buf_);
    }

    broadcast_bspline_pub_->publish(bspline);
  }

  bool EGOReplanFSM::callEmergencyStop(Eigen::Vector3d stop_pos)
  {

    planner_manager_->EmergencyStop(stop_pos);

    auto info = &planner_manager_->local_data_;

    /* publish traj */
    traj_utils::msg::Bspline bspline;
    bspline.order = 3;
    bspline.start_time = info->start_time_;
    bspline.traj_id = info->traj_id_;

    Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
    bspline.pos_pts.reserve(pos_pts.cols());
    for (int i = 0; i < pos_pts.cols(); ++i)
    {
      geometry_msgs::msg::Point pt;
      pt.x = pos_pts(0, i);
      pt.y = pos_pts(1, i);
      pt.z = pos_pts(2, i);
      bspline.pos_pts.push_back(pt);
    }

    Eigen::VectorXd knots = info->position_traj_.getKnot();
    bspline.knots.reserve(knots.rows());
    for (int i = 0; i < knots.rows(); ++i)
    {
      bspline.knots.push_back(knots(i));
    }

    bspline_pub_->publish(bspline);

    return true;
  }

  void EGOReplanFSM::getLocalTarget()
  {
    double t;

    double t_step = planning_horizen_ / 20 / planner_manager_->pp_.max_vel_;
    double dist_min = 9999, dist_min_t = 0.0;
    for (t = planner_manager_->global_data_.last_progress_time_; t < planner_manager_->global_data_.global_duration_; t += t_step)
    {
      Eigen::Vector3d pos_t = planner_manager_->global_data_.getPosition(t);
      double dist = (pos_t - start_pt_).norm();

      if (t < planner_manager_->global_data_.last_progress_time_ + 1e-5 && dist > planning_horizen_)
      {
        // Important cornor case!
        for (; t < planner_manager_->global_data_.global_duration_; t += t_step)
        {
          Eigen::Vector3d pos_t_temp = planner_manager_->global_data_.getPosition(t);
          double dist_temp = (pos_t_temp - start_pt_).norm();
          if (dist_temp < planning_horizen_)
          {
            pos_t = pos_t_temp;
            dist = (pos_t - start_pt_).norm();
            cout << "Escape cornor case \"getLocalTarget\"" << endl;
            break;
          }
        }
      }

      if (dist < dist_min)
      {
        dist_min = dist;
        dist_min_t = t;
      }

      if (dist >= planning_horizen_)
      {
        local_target_pt_ = pos_t;
        planner_manager_->global_data_.last_progress_time_ = dist_min_t;
        break;
      }
    }
    if (t > planner_manager_->global_data_.global_duration_) // Last global point
    {
      local_target_pt_ = end_pt_;
      planner_manager_->global_data_.last_progress_time_ = planner_manager_->global_data_.global_duration_;
    }

    if ((end_pt_ - local_target_pt_).norm() < (planner_manager_->pp_.max_vel_ * planner_manager_->pp_.max_vel_) / (2 * planner_manager_->pp_.max_acc_))
    {
      local_target_vel_ = Eigen::Vector3d::Zero();
    }
    else
    {
      local_target_vel_ = planner_manager_->global_data_.getVelocity(t);
    }
  }

  // Thread-safe state management functions
  void EGOReplanFSM::safeChangeFSMExecState(FSM_EXEC_STATE new_state, string pos_call)
  {
    std::lock_guard<std::mutex> lock(fsm_mutex_);
    changeFSMExecState(new_state, pos_call);
  }

  EGOReplanFSM::FSM_EXEC_STATE EGOReplanFSM::safeGetFSMExecState()
  {
    std::lock_guard<std::mutex> lock(fsm_mutex_);
    return exec_state_;
  }

  // Planning request management
  void EGOReplanFSM::addPlanningRequest(const Eigen::Vector3d& target, bool is_emergency)
  {
    std::lock_guard<std::mutex> lock(planning_mutex_);
    
    // If it's an emergency request, clear the queue and add immediately
    if (is_emergency) {
      while (!planning_request_queue_.empty()) {
        planning_request_queue_.pop();
      }
      should_cancel_current_planning_.store(true);
    }
    
    // Add the new request
    planning_request_queue_.emplace(target, rclcpp::Clock().now(), is_emergency);
    
    RCLCPP_INFO(node_->get_logger(), "Added planning request. Queue size: %zu, Emergency: %s", 
                planning_request_queue_.size(), is_emergency ? "true" : "false");
  }

  void EGOReplanFSM::clearOldRequests()
  {
    std::lock_guard<std::mutex> lock(planning_mutex_);
    auto current_time = rclcpp::Clock().now();
    const double max_request_age = 5.0; // 5 seconds
    
    while (!planning_request_queue_.empty()) {
      auto& front_request = planning_request_queue_.front();
      if ((current_time - front_request.request_time).seconds() > max_request_age) {
        RCLCPP_WARN(node_->get_logger(), "Removing old planning request");
        planning_request_queue_.pop();
      } else {
        break; // Queue is ordered by time, so we can stop here
      }
    }
  }

  bool EGOReplanFSM::processPendingRequests()
  {
    std::lock_guard<std::mutex> lock(planning_mutex_);
    
    if (planning_request_queue_.empty()) {
      return false;
    }
    
    // Check if we can process a request (not currently planning or in appropriate state)
    if (is_planning_active_.load()) {
      return false;
    }
    
    auto current_state = safeGetFSMExecState();
    if (current_state != WAIT_TARGET && current_state != EXEC_TRAJ) {
      return false;
    }
    
    // Process the next request
    auto request = planning_request_queue_.front();
    planning_request_queue_.pop();
    
    RCLCPP_INFO(node_->get_logger(), "Processing planning request to [%.2f, %.2f, %.2f]", 
                request.target_pos.x(), request.target_pos.y(), request.target_pos.z());
    
    // Mark as planning active
    is_planning_active_.store(true);
    should_cancel_current_planning_.store(false);
    
    // Process the request (unlock mutex before calling planNextWaypointSafe)
    lock.~lock_guard();
    bool success = planNextWaypointSafe(request.target_pos);
    is_planning_active_.store(false);
    
    return success;
  }

  void EGOReplanFSM::processRequestsCallback()
  {
    clearOldRequests();
    processPendingRequests();
  }

  // Thread-safe planning function
  bool EGOReplanFSM::planNextWaypointSafe(const Eigen::Vector3d next_wp)
  {
    // Check if we should cancel current operation
    if (should_cancel_current_planning_.load()) {
      RCLCPP_WARN(node_->get_logger(), "Planning request cancelled");
      return false;
    }
    
    bool success = false;
    success = planner_manager_->planGlobalTraj(odom_pos_, odom_vel_, Eigen::Vector3d::Zero(), next_wp, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());

    if (success && !should_cancel_current_planning_.load())
    {
      {
        std::lock_guard<std::mutex> lock(fsm_mutex_);
        end_pt_ = next_wp;
        end_vel_.setZero();
        have_target_ = true;
        have_new_target_ = true;
      }

      constexpr double step_size_t = 0.1;
      int i_end = floor(planner_manager_->global_data_.global_duration_ / step_size_t);
      vector<Eigen::Vector3d> gloabl_traj(i_end);
      for (int i = 0; i < i_end; i++)
      {
        gloabl_traj[i] = planner_manager_->global_data_.global_traj_.evaluate(i * step_size_t);
      }

      /*** FSM状态转换 - Thread safe version ***/
      auto current_state = safeGetFSMExecState();
      if (current_state == WAIT_TARGET)
        safeChangeFSMExecState(GEN_NEW_TRAJ, "TRIG");
      else if (current_state == EXEC_TRAJ)
        safeChangeFSMExecState(REPLAN_TRAJ, "TRIG");
      // Remove the dangerous blocking while loop

      visualization_->displayGlobalPathList(gloabl_traj, 0.1, 0);
      
      RCLCPP_INFO(node_->get_logger(), "Successfully planned trajectory to [%.2f, %.2f, %.2f]", 
                  next_wp.x(), next_wp.y(), next_wp.z());
    }
    else
    {
      RCLCPP_ERROR(node_->get_logger(), "Unable to generate global trajectory!");
    }
    
    return success;
  }

} // namespace ego_planner

// Adaptive Replanning System Implementation
namespace ego_planner
{

bool EGOReplanFSM::isDirectPathClear(const Eigen::Vector3d& start, const Eigen::Vector3d& goal)
{
  auto map = planner_manager_->grid_map_;
  if (!map) return false;
  
  double resolution = map->getResolution();
  Eigen::Vector3d direction = goal - start;
  double distance = direction.norm();
  
  if (distance < 1e-6) return true;
  
  direction.normalize();
  
  // Sample points along the direct path
  int num_samples = static_cast<int>(distance / resolution) + 1;
  for (int i = 0; i <= num_samples; i++) {
    double ratio = static_cast<double>(i) / num_samples;
    Eigen::Vector3d sample_pt = start + direction * (distance * ratio);
    
    if (map->getInflateOccupancy(sample_pt)) {
      return false;
    }
  }
  
  return true;
}

double EGOReplanFSM::getPathComplexityScore()
{
  auto map = planner_manager_->grid_map_;
  if (!map) return 0.0;
  
  // Analyze environment in a sphere around current position
  double analysis_radius = planning_horizen_ * 0.8;
  double resolution = map->getResolution();
  
  int total_samples = 0;
  int obstacle_samples = 0;
  
  // Sample points in a sphere around current position
  for (double x = -analysis_radius; x <= analysis_radius; x += resolution * 2) {
    for (double y = -analysis_radius; y <= analysis_radius; y += resolution * 2) {
      for (double z = -analysis_radius/2; z <= analysis_radius/2; z += resolution * 2) {
        
        Eigen::Vector3d offset(x, y, z);
        if (offset.norm() > analysis_radius) continue;
        
        Eigen::Vector3d sample_pt = odom_pos_ + offset;
        total_samples++;
        
        if (map->getInflateOccupancy(sample_pt)) {
          obstacle_samples++;
        }
      }
    }
  }
  
  if (total_samples == 0) return 0.0;
  
  return static_cast<double>(obstacle_samples) / total_samples;
}

void EGOReplanFSM::assessEnvironmentComplexity()
{
  double complexity_score = getPathComplexityScore();
  
  // Update complexity level based on obstacle density
  if (complexity_score < 0.05) {
    environment_complexity_level_ = 0; // Clear
  } else if (complexity_score < 0.15) {
    environment_complexity_level_ = 1; // Sparse
  } else if (complexity_score < 0.35) {
    environment_complexity_level_ = 2; // Dense
  } else {
    environment_complexity_level_ = 3; // Very dense
  }
  
  last_complexity_check_ = rclcpp::Clock().now();
  
  RCLCPP_DEBUG(node_->get_logger(), "Environment complexity: level %d (score: %.3f)", 
               environment_complexity_level_, complexity_score);
}

void EGOReplanFSM::updateAdaptiveReplanInterval()
{
  // Adjust replanning frequency based on environment complexity
  switch (environment_complexity_level_) {
    case 0: // Clear environment
      adaptive_replan_interval_ = 5.0; // Every 5 seconds
      break;
    case 1: // Sparse obstacles
      adaptive_replan_interval_ = 3.0; // Every 3 seconds
      break;
    case 2: // Dense obstacles
      adaptive_replan_interval_ = 1.5; // Every 1.5 seconds
      break;
    case 3: // Very dense
      adaptive_replan_interval_ = 0.8; // Every 0.8 seconds
      break;
    default:
      adaptive_replan_interval_ = 2.0; // Default
  }
  
  // Additional factors
  double vel_factor = std::min(odom_vel_.norm() / planner_manager_->pp_.max_vel_, 1.0);
  adaptive_replan_interval_ *= (0.5 + 0.5 * (1.0 - vel_factor)); // Faster = more frequent
  
  // Clamp values
  adaptive_replan_interval_ = std::max(0.5, std::min(adaptive_replan_interval_, 6.0));
}

bool EGOReplanFSM::needsPredictiveReplanning()
{
  LocalTrajData *info = &planner_manager_->local_data_;
  auto map = planner_manager_->grid_map_;
  
  if (!map || info->start_time_.seconds() < 1e-5) return false;
  
  double t_cur = (rclcpp::Clock().now() - info->start_time_).seconds();
  double prediction_horizon = std::min(3.0, info->duration_ - t_cur); // Look 3 seconds ahead
  
  if (prediction_horizon <= 0.5) return false;
  
  // Check for obstacles in predicted path
  constexpr double time_step = 0.1;
  int obstacle_count = 0;
  int total_checks = 0;
  
  for (double t = t_cur; t < t_cur + prediction_horizon; t += time_step) {
    if (t >= info->duration_) break;
    
    Eigen::Vector3d predicted_pos = info->position_traj_.evaluateDeBoorT(t);
    total_checks++;
    
    if (map->getInflateOccupancy(predicted_pos)) {
      obstacle_count++;
    }
  }
  
  // If more than 10% of predicted path has obstacles, replan
  return total_checks > 0 && (static_cast<double>(obstacle_count) / total_checks) > 0.1;
}

bool EGOReplanFSM::shouldReplan()
{
  double current_time = rclcpp::Clock().now().seconds();
  
  // Get current trajectory info
  LocalTrajData *info = &planner_manager_->local_data_;
  bool trajectory_ending = false;
  
  if (info->start_time_.seconds() > 1e-5) {
    double t_cur = (rclcpp::Clock().now() - info->start_time_).seconds();
    double remaining_time = info->duration_ - t_cur;
    trajectory_ending = remaining_time < 1.0; // Less than 1 second remaining
  }
  
  // 1. Check if we're in straight-line mode
  if (use_straight_line_mode_) {
    // Always check if we need to replan when trajectory is ending
    if (trajectory_ending) {
      if (isDirectPathClear(odom_pos_, end_pt_)) {
        RCLCPP_INFO(node_->get_logger(), "Straight-line trajectory ending, extending path to goal");
        return true; // Extend trajectory toward goal
      } else {
        // Direct path blocked, exit straight-line mode and replan
        use_straight_line_mode_ = false;
        RCLCPP_INFO(node_->get_logger(), "Direct path blocked, exiting straight-line mode");
        return true;
      }
    }
    
    // Check if direct path is still clear (not near trajectory end)
    if (isDirectPathClear(odom_pos_, end_pt_)) {
      return false; // Direct path still clear, no immediate replan needed
    } else {
      // Direct path blocked, exit straight-line mode and replan
      use_straight_line_mode_ = false;
      RCLCPP_INFO(node_->get_logger(), "Direct path blocked, exiting straight-line mode");
      return true;
    }
  }
  
  // 2. Periodically assess environment complexity
  if ((rclcpp::Clock().now() - last_complexity_check_).seconds() > 2.0) {
    assessEnvironmentComplexity();
    updateAdaptiveReplanInterval();
  }
  
  // 3. Check if direct path to goal is available (enter straight-line mode)
  if (environment_complexity_level_ <= 1 && // Only in clear/sparse environments
      (end_pt_ - odom_pos_).norm() > 2.0 && // Goal is reasonably far
      isDirectPathClear(odom_pos_, end_pt_)) {
    
    use_straight_line_mode_ = true;
    RCLCPP_INFO(node_->get_logger(), "Entering straight-line mode to goal");
    return true; // Replan once to set straight path
  }
  
  // 4. Predictive replanning - look ahead for potential collisions
  if (needsPredictiveReplanning()) {
    RCLCPP_INFO(node_->get_logger(), "Predictive replanning triggered");
    return true;
  }
  
  // 5. Trajectory ending check (for non-straight-line mode)
  if (trajectory_ending) {
    RCLCPP_INFO(node_->get_logger(), "Trajectory ending, replanning to continue");
    return true;
  }
  
  // 6. Adaptive time-based replanning
  if (current_time - last_replan_time_ > adaptive_replan_interval_) {
    last_replan_time_ = current_time;
    RCLCPP_DEBUG(node_->get_logger(), "Adaptive time-based replan (interval: %.1fs, complexity: %d)", 
                 adaptive_replan_interval_, environment_complexity_level_);
    return true;
  }
  
  return false;
}

} // namespace ego_planner

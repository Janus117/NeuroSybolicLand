#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <cv_bridge/cv_bridge.h>
#include <thread>
#include <mutex>
#include <atomic>

#include "vehicles/multirotor/api/MultirotorRpcLibClient.hpp"
#include "common/common_utils/StrictMode.hpp"
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
STRICT_MODE_OFF
#ifndef RPCLIB_MSGPACK
#define RPCLIB_MSGPACK clmdep_msgpack
#endif // !RPCLIB_MSGPACK
#include "rpc/rpc_error.h"
STRICT_MODE_ON

class MultiCameraImagePublisher : public rclcpp::Node
{
public:
    MultiCameraImagePublisher() : Node("multi_camera_image_publisher"), running_(true)
    {
        // Declare parameters
        this->declare_parameter("host_ip", "localhost");
        this->declare_parameter("forward_camera_name", "forward_custom");
        this->declare_parameter("downward_camera_name", "downward_custom");
        this->declare_parameter("vehicle_name", "Copter");
        this->declare_parameter("update_frequency", 30.0);
        this->declare_parameter("image_width", 640);
        this->declare_parameter("image_height", 480);
        this->declare_parameter("is_enu", false);
        
        // Get parameters
        host_ip_ = this->get_parameter("host_ip").as_string();
        forward_camera_name_ = this->get_parameter("forward_camera_name").as_string();
        downward_camera_name_ = this->get_parameter("downward_camera_name").as_string();
        vehicle_name_ = this->get_parameter("vehicle_name").as_string();
        publish_frequency_ = this->get_parameter("update_frequency").as_double();
        image_width_ = this->get_parameter("image_width").as_int();
        image_height_ = this->get_parameter("image_height").as_int();
        is_enu_ = this->get_parameter("is_enu").as_bool();

        tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
        
        // Create publishers for all 4 streams
        forward_rgb_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/airsim_node/Copter/forward_custom/Scene", 10);
        forward_depth_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/airsim_node/Copter/forward_custom/DepthPlanar", 10);
        downward_rgb_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/airsim_node/Copter/downward_custom/Scene", 10);
        downward_depth_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/airsim_node/Copter/downward_custom/DepthPlanar", 10);
        
        forward_camera_info_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>("/airsim_node/Copter/forward_custom/CameraInfo", 10);
        downward_camera_info_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>("/airsim_node/Copter/downward_custom/CameraInfo", 10);
        
        // Generate camera info for both cameras
        forward_camera_info_msg_ = generateCameraInfo(forward_camera_name_ + "_optical");
        downward_camera_info_msg_ = generateCameraInfo(downward_camera_name_ + "_optical");
        
        // Initialize FPS tracking
        initializeFPSTracking();
        
        // Initialize and start worker threads
        initializeClients();
        startWorkerThreads();
        
        // Create timer for periodic logging
        auto log_timer_period = std::chrono::milliseconds(5000);  // Log every 5 seconds
        log_timer_ = this->create_wall_timer(log_timer_period, std::bind(&MultiCameraImagePublisher::logFPSPeriodically, this));
        
        RCLCPP_INFO(this->get_logger(), "MultiCameraImagePublisher initialized with multi-threaded approach");
        RCLCPP_INFO(this->get_logger(), "Publishing RGB and depth images from cameras '%s' and '%s' at %.1f Hz target", 
                   forward_camera_name_.c_str(), downward_camera_name_.c_str(), publish_frequency_);
    }
    
    ~MultiCameraImagePublisher()
    {
        // Stop all threads
        running_ = false;
        
        // Wait for all threads to finish
        for (auto& thread : worker_threads_) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

    void publish_camera_transforms(const msr::airlib::ImageCaptureBase::ImageResponse& img_response, const std::string& camera_name)
    {
        // The parent frame for the camera is the vehicle name.
        std::string parent_frame = vehicle_name_;

        // Create the transform for the camera body frame
        geometry_msgs::msg::TransformStamped cam_tf_body_msg;
        cam_tf_body_msg.header.stamp = rclcpp::Time(img_response.time_stamp);
        cam_tf_body_msg.header.frame_id = parent_frame;
        cam_tf_body_msg.child_frame_id = camera_name + "_body";
        cam_tf_body_msg.transform = get_transform_msg_from_airsim(img_response.camera_position, img_response.camera_orientation);

        if (is_enu_) {
            convert_tf_msg_to_enu(cam_tf_body_msg);
        }

        // Create the transform for the camera optical frame
        geometry_msgs::msg::TransformStamped cam_tf_optical_msg;
        cam_tf_optical_msg.header.stamp = cam_tf_body_msg.header.stamp;
        cam_tf_optical_msg.header.frame_id = parent_frame;
        cam_tf_optical_msg.child_frame_id = camera_name + "_optical";
        cam_tf_optical_msg.transform = get_camera_optical_tf_from_body_tf(cam_tf_body_msg.transform);

        // Broadcast both transforms
        tf_broadcaster_->sendTransform(cam_tf_body_msg);
        tf_broadcaster_->sendTransform(cam_tf_optical_msg);
    }

private:
    void initializeClients()
    {
        try {
            // Create 4 separate clients for each stream
            forward_rgb_client_ = std::make_unique<msr::airlib::MultirotorRpcLibClient>(host_ip_);
            forward_depth_client_ = std::make_unique<msr::airlib::MultirotorRpcLibClient>(host_ip_);
            downward_rgb_client_ = std::make_unique<msr::airlib::MultirotorRpcLibClient>(host_ip_);
            downward_depth_client_ = std::make_unique<msr::airlib::MultirotorRpcLibClient>(host_ip_);
            
            // Confirm connections
            forward_rgb_client_->confirmConnection();
            forward_depth_client_->confirmConnection();
            downward_rgb_client_->confirmConnection();
            downward_depth_client_->confirmConnection();
            
            RCLCPP_INFO(this->get_logger(), "Connected 4 AirSim clients to %s", host_ip_.c_str());
        }
        catch (rpc::rpc_error& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to connect to AirSim: %s", e.get_error().as<std::string>().c_str());
            rclcpp::shutdown();
            return;
        }
    }
    
    void startWorkerThreads()
    {
        // Calculate period in milliseconds
        int period_ms = static_cast<int>(1000.0 / publish_frequency_);
        
        // Start 4 worker threads, each handling one image stream
        worker_threads_.emplace_back(&MultiCameraImagePublisher::forwardRGBWorker, this, period_ms);
        worker_threads_.emplace_back(&MultiCameraImagePublisher::forwardDepthWorker, this, period_ms);
        worker_threads_.emplace_back(&MultiCameraImagePublisher::downwardRGBWorker, this, period_ms);
        worker_threads_.emplace_back(&MultiCameraImagePublisher::downwardDepthWorker, this, period_ms);
        
        RCLCPP_INFO(this->get_logger(), "Started 4 worker threads with %d ms period", period_ms);
    }
    
    void forwardRGBWorker(int period_ms)
    {
        msr::airlib::ImageCaptureBase::ImageRequest request(
            forward_camera_name_, 
            msr::airlib::ImageCaptureBase::ImageType::Scene, 
            false,  // pixels_as_float
            false   // compress
        );
        
        while (running_ && rclcpp::ok()) {
            auto start_time = std::chrono::steady_clock::now();
            
            try {
                const std::vector<msr::airlib::ImageCaptureBase::ImageResponse>& responses = 
                    forward_rgb_client_->simGetImages({request}, vehicle_name_);
                
                if (!responses.empty() && !responses[0].image_data_uint8.empty()) {
                    const auto& response = responses[0];
                    auto rgb_msg = createRGBImageMsg(response, forward_camera_name_ + "_optical");
                    rgb_msg->header.stamp = rclcpp::Time(response.time_stamp);
                    
                    forward_rgb_pub_->publish(*rgb_msg);
                    
                    publish_camera_transforms(response, forward_camera_name_);
                    
                    updateFPS("forward_rgb");
                }
            }
            catch (rpc::rpc_error& e) {
                RCLCPP_WARN(this->get_logger(), "Forward RGB API error: %s", e.get_error().as<std::string>().c_str());
            }
            
            // Sleep to maintain target frequency
            auto end_time = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            auto sleep_duration = std::chrono::milliseconds(period_ms) - elapsed;
            if (sleep_duration > std::chrono::milliseconds(0)) {
                std::this_thread::sleep_for(sleep_duration);
            }
        }
    }
    
    void forwardDepthWorker(int period_ms)
    {
        msr::airlib::ImageCaptureBase::ImageRequest request(
            forward_camera_name_, 
            msr::airlib::ImageCaptureBase::ImageType::DepthPlanar, 
            true,   // pixels_as_float
            false   // compress
        );
        
        while (running_ && rclcpp::ok()) {
            auto start_time = std::chrono::steady_clock::now();
            
            try {
                const std::vector<msr::airlib::ImageCaptureBase::ImageResponse>& responses = 
                    forward_depth_client_->simGetImages({request}, vehicle_name_);
                
                if (!responses.empty() && responses[0].pixels_as_float && !responses[0].image_data_float.empty()) {
                    const auto& response = responses[0];
                    auto depth_msg = createDepthImageMsg(response, forward_camera_name_ + "_optical");
                    depth_msg->header.stamp = rclcpp::Time(response.time_stamp);

                    // Update camera info
                    auto camera_info = forward_camera_info_msg_;
                    camera_info.header.stamp = depth_msg->header.stamp;
                    forward_camera_info_pub_->publish(camera_info);
                    forward_depth_pub_->publish(*depth_msg);

                    publish_camera_transforms(response, forward_camera_name_);

                    updateFPS("forward_depth");
                }
            }
            catch (rpc::rpc_error& e) {
                RCLCPP_WARN(this->get_logger(), "Forward Depth API error: %s", e.get_error().as<std::string>().c_str());
            }
            
            // Sleep to maintain target frequency
            auto end_time = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            auto sleep_duration = std::chrono::milliseconds(period_ms) - elapsed;
            if (sleep_duration > std::chrono::milliseconds(0)) {
                std::this_thread::sleep_for(sleep_duration);
            }
        }
    }
    
    void downwardRGBWorker(int period_ms)
    {
        msr::airlib::ImageCaptureBase::ImageRequest request(
            downward_camera_name_, 
            msr::airlib::ImageCaptureBase::ImageType::Scene, 
            false,  // pixels_as_float
            false   // compress
        );
        
        while (running_ && rclcpp::ok()) {
            auto start_time = std::chrono::steady_clock::now();
            
            try {
                const std::vector<msr::airlib::ImageCaptureBase::ImageResponse>& responses = 
                    downward_rgb_client_->simGetImages({request}, vehicle_name_);
                
                if (!responses.empty() && !responses[0].image_data_uint8.empty()) {
                    const auto& response = responses[0];
                    auto rgb_msg = createRGBImageMsg(response, downward_camera_name_ + "_optical");
                    rgb_msg->header.stamp = rclcpp::Time(response.time_stamp);
                    
                    downward_rgb_pub_->publish(*rgb_msg);
                    
                    // Update camera info
                    auto camera_info = downward_camera_info_msg_;
                    camera_info.header.stamp = rgb_msg->header.stamp;
                    downward_camera_info_pub_->publish(camera_info);
                    
                    publish_camera_transforms(response, downward_camera_name_);
                    
                    updateFPS("downward_rgb");
                }
            }
            catch (rpc::rpc_error& e) {
                RCLCPP_WARN(this->get_logger(), "Downward RGB API error: %s", e.get_error().as<std::string>().c_str());
            }
            
            // Sleep to maintain target frequency
            auto end_time = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            auto sleep_duration = std::chrono::milliseconds(period_ms) - elapsed;
            if (sleep_duration > std::chrono::milliseconds(0)) {
                std::this_thread::sleep_for(sleep_duration);
            }
        }
    }
    
    void downwardDepthWorker(int period_ms)
    {
        msr::airlib::ImageCaptureBase::ImageRequest request(
            downward_camera_name_, 
            msr::airlib::ImageCaptureBase::ImageType::DepthPlanar, 
            true,   // pixels_as_float
            false   // compress
        );
        
        while (running_ && rclcpp::ok()) {
            auto start_time = std::chrono::steady_clock::now();
            
            try {
                const std::vector<msr::airlib::ImageCaptureBase::ImageResponse>& responses = 
                    downward_depth_client_->simGetImages({request}, vehicle_name_);
                
                if (!responses.empty() && responses[0].pixels_as_float && !responses[0].image_data_float.empty()) {
                    const auto& response = responses[0];
                    auto depth_msg = createDepthImageMsg(response, downward_camera_name_ + "_optical");
                    depth_msg->header.stamp = rclcpp::Time(response.time_stamp);
                    
                    downward_depth_pub_->publish(*depth_msg);
                    
                    publish_camera_transforms(response, downward_camera_name_);

                    updateFPS("downward_depth");
                }
            }
            catch (rpc::rpc_error& e) {
                RCLCPP_WARN(this->get_logger(), "Downward Depth API error: %s", e.get_error().as<std::string>().c_str());
            }
            
            // Sleep to maintain target frequency
            auto end_time = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            auto sleep_duration = std::chrono::milliseconds(period_ms) - elapsed;
            if (sleep_duration > std::chrono::milliseconds(0)) {
                std::this_thread::sleep_for(sleep_duration);
            }
        }
    }
    
    std::shared_ptr<sensor_msgs::msg::Image> createRGBImageMsg(const msr::airlib::ImageCaptureBase::ImageResponse& img_response, const std::string& frame_id)
    {
        auto rgb_msg = std::make_shared<sensor_msgs::msg::Image>();
        
        rgb_msg->header.frame_id = frame_id;
        rgb_msg->width = img_response.width;
        rgb_msg->height = img_response.height;
        rgb_msg->encoding = "bgr8";  // AirSim returns BGR format
        rgb_msg->is_bigendian = false;
        rgb_msg->step = img_response.width * 3;  // 3 channels for RGB
        
        // Copy uint8 data to message
        rgb_msg->data = img_response.image_data_uint8;
        
        return rgb_msg;
    }
    
    std::shared_ptr<sensor_msgs::msg::Image> createDepthImageMsg(const msr::airlib::ImageCaptureBase::ImageResponse& img_response, const std::string& frame_id)
    {
        auto depth_msg = std::make_shared<sensor_msgs::msg::Image>();
        
        depth_msg->header.frame_id = frame_id;
        depth_msg->width = img_response.width;
        depth_msg->height = img_response.height;
        depth_msg->encoding = "32FC1";  // 32-bit float, single channel
        depth_msg->is_bigendian = false;
        depth_msg->step = img_response.width * sizeof(float);
        
        // Copy float data to message
        depth_msg->data.resize(img_response.image_data_float.size() * sizeof(float));
        std::memcpy(depth_msg->data.data(), img_response.image_data_float.data(), depth_msg->data.size());
        
        return depth_msg;
    }
    
    sensor_msgs::msg::CameraInfo generateCameraInfo(const std::string& frame_id)
    {
        sensor_msgs::msg::CameraInfo cam_info;
        
        cam_info.header.frame_id = frame_id;
        cam_info.width = image_width_;
        cam_info.height = image_height_;
        
        // Calculate focal length assuming 90 degree FOV (default in AirSim)
        double fov_rad = M_PI / 2.0;  // 90 degrees
        double f_x = (image_width_ / 2.0) / std::tan(fov_rad / 2.0);
        double f_y = f_x;  // Assume square pixels
        
        // Camera intrinsic matrix K
        cam_info.k = {
            f_x, 0.0, image_width_ / 2.0,
            0.0, f_y, image_height_ / 2.0,
            0.0, 0.0, 1.0
        };
        
        // Projection matrix P
        cam_info.p = {
            f_x, 0.0, image_width_ / 2.0, 0.0,
            0.0, f_y, image_height_ / 2.0, 0.0,
            0.0, 0.0, 1.0, 0.0
        };
        
        // Distortion model (assuming no distortion)
        cam_info.distortion_model = "plumb_bob";
        cam_info.d = {0.0, 0.0, 0.0, 0.0, 0.0};
        
        return cam_info;
    }
    
    void initializeFPSTracking()
    {
        auto now = std::chrono::steady_clock::now();
        fps_data_.emplace("forward_rgb", FPSData(now, 0));
        fps_data_.emplace("forward_depth", FPSData(now, 0));
        fps_data_.emplace("downward_rgb", FPSData(now, 0));
        fps_data_.emplace("downward_depth", FPSData(now, 0));
    }
    
    void updateFPS(const std::string& stream_name)
    {
        std::lock_guard<std::mutex> lock(fps_mutex_);
        fps_data_[stream_name].frame_count++;
    }
    
    void logFPSPeriodically()
    {
        std::lock_guard<std::mutex> lock(fps_mutex_);
        static auto last_log_time = std::chrono::steady_clock::now();
        auto now = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::seconds>(now - last_log_time);
        
        if (duration.count() >= 5) {  // Log every 5 seconds
            RCLCPP_INFO(this->get_logger(), "=== Multi-threaded FPS Report ===");
            
            double total_fps = 0.0;
            for (auto& [stream_name, data] : fps_data_) {
                double fps = data.frame_count / duration.count();
                total_fps += fps;
                RCLCPP_INFO(this->get_logger(), "%s: %.2f FPS", stream_name.c_str(), fps);
                data.frame_count.store(0);  // Reset counter using atomic store
            }
            
            RCLCPP_INFO(this->get_logger(), "Total combined FPS: %.2f", total_fps);
            RCLCPP_INFO(this->get_logger(), "=================================");
            
            last_log_time = now;
        }
    }
    
    // FPS tracking structure
    struct FPSData {
        std::chrono::steady_clock::time_point last_time;
        std::atomic<int> frame_count;
        
        // Add explicit constructors to handle atomic initialization
        FPSData() : frame_count(0) {}
        FPSData(std::chrono::steady_clock::time_point time, int count) 
            : last_time(time), frame_count(count) {}
        
        // Delete copy constructor and assignment operator since atomic is not copyable
        FPSData(const FPSData&) = delete;
        FPSData& operator=(const FPSData&) = delete;
        
        // Add move constructor
        FPSData(FPSData&& other) noexcept 
            : last_time(std::move(other.last_time)), frame_count(other.frame_count.load()) {}
    };
    
    // Member variables
    std::unique_ptr<msr::airlib::MultirotorRpcLibClient> forward_rgb_client_;
    std::unique_ptr<msr::airlib::MultirotorRpcLibClient> forward_depth_client_;
    std::unique_ptr<msr::airlib::MultirotorRpcLibClient> downward_rgb_client_;
    std::unique_ptr<msr::airlib::MultirotorRpcLibClient> downward_depth_client_;
    
    // Publishers for all 4 streams
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr forward_rgb_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr forward_depth_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr downward_rgb_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr downward_depth_pub_;
    
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr forward_camera_info_pub_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr downward_camera_info_pub_;
    
    rclcpp::TimerBase::SharedPtr log_timer_;
    
    sensor_msgs::msg::CameraInfo forward_camera_info_msg_;
    sensor_msgs::msg::CameraInfo downward_camera_info_msg_;
    
    // Multi-threading support
    std::vector<std::thread> worker_threads_;
    std::atomic<bool> running_;
    std::mutex fps_mutex_;
    
    // FPS tracking
    std::map<std::string, FPSData> fps_data_;
    
    // Parameters
    std::string host_ip_;
    std::string forward_camera_name_;
    std::string downward_camera_name_;
    std::string vehicle_name_;
    double publish_frequency_;
    int image_width_;
    int image_height_;
    bool is_enu_;
    
    std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

    geometry_msgs::msg::Transform get_transform_msg_from_airsim(const msr::airlib::Vector3r& position, const msr::airlib::Quaternionr& quaternion)
    {
        geometry_msgs::msg::Transform transform;
        transform.translation.x = position.x();
        transform.translation.y = position.y();
        transform.translation.z = position.z();
        transform.rotation.x = quaternion.x();
        transform.rotation.y = quaternion.y();
        transform.rotation.z = quaternion.z();
        transform.rotation.w = quaternion.w();
        return transform;
    }

    void convert_tf_msg_to_enu(geometry_msgs::msg::TransformStamped& tf_msg)
    {
        std::swap(tf_msg.transform.translation.x, tf_msg.transform.translation.y);
        tf_msg.transform.translation.z = -tf_msg.transform.translation.z;
        
        std::swap(tf_msg.transform.rotation.x, tf_msg.transform.rotation.y);
        tf_msg.transform.rotation.z = -tf_msg.transform.rotation.z;
    }

    geometry_msgs::msg::Transform get_camera_optical_tf_from_body_tf(const geometry_msgs::msg::Transform& body_tf)
    {
        geometry_msgs::msg::Transform optical_tf = body_tf;
        auto opticalQ = msr::airlib::Quaternionr(optical_tf.rotation.w, optical_tf.rotation.x, optical_tf.rotation.y, optical_tf.rotation.z);
        
        if (is_enu_) {
            opticalQ *= msr::airlib::Quaternionr(0.7071068, -0.7071068, 0, 0);
        } else {
            opticalQ *= msr::airlib::Quaternionr(0.5, 0.5, 0.5, 0.5);
        }
        
        optical_tf.rotation.w = opticalQ.w();
        optical_tf.rotation.x = opticalQ.x();
        optical_tf.rotation.y = opticalQ.y();
        optical_tf.rotation.z = opticalQ.z();
        
        return optical_tf;
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    
    auto node = std::make_shared<MultiCameraImagePublisher>();
    
    try {
        rclcpp::spin(node);
    }
    catch (const std::exception& e) {
        RCLCPP_ERROR(rclcpp::get_logger("multi_camera_image_publisher"), "Exception in main: %s", e.what());
    }
    
    rclcpp::shutdown();
    return 0;
}
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <portaudio.h>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <limits>

struct ThresholdEntry {
    double mean_rms{};
    double tolerance{}; // accepted +/- range
};

static double rms(const float* x, size_t n) {
    long double sum = 0.0;
    for (size_t i = 0; i < n; i++) sum += (long double)x[i] * (long double)x[i];
    return std::sqrt((double)(sum / std::max<size_t>(1, n)));
}

static std::unordered_map<std::string, ThresholdEntry> load_thresholds(const std::string& csv_path) {
    std::unordered_map<std::string, ThresholdEntry> out;
    std::ifstream f(csv_path);
    if (!f) return out;

    std::string line;
    std::getline(f, line); // header
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string symptom, mean_s, tol_s;

        std::getline(ss, symptom, ',');
        std::getline(ss, mean_s, ',');
        std::getline(ss, tol_s, ',');

        if (symptom.empty()) continue;

        ThresholdEntry e;
        e.mean_rms = std::stod(mean_s);
        e.tolerance = std::stod(tol_s);
        out[symptom] = e;
    }
    return out;
}

class KeywordDetector : public rclcpp::Node {
public:
    KeywordDetector() : Node("keyword_detector") {
        declare_parameter<std::string>("thresholds_csv", "/home/ubuntu/tb4_audio_ws/thresholds.csv");
        declare_parameter<std::string>("publish_topic", "/detected_symptom");
        declare_parameter<int>("device_index", -1); // -1 = default device
        declare_parameter<int>("sample_rate", 16000);
        declare_parameter<int>("frames_per_buffer", 512);
        declare_parameter<double>("record_seconds", 1.2);
        declare_parameter<double>("min_voice_gate", 0.005); // filters silence/noise

        thresholds_ = load_thresholds(get_parameter("thresholds_csv").as_string());
        if (thresholds_.empty()) {
            RCLCPP_WARN(get_logger(), "No thresholds loaded. Check thresholds_csv path.");
        }
        else {
            RCLCPP_INFO(get_logger(), "Loaded %zu threshold entries.", thresholds_.size());
        }

        auto topic = get_parameter("publish_topic").as_string();
        pub_ = create_publisher<std_msgs::msg::String>(topic, 10);

        init_audio();

        // Run detection periodically
        timer_ = create_wall_timer(std::chrono::milliseconds(400),
            std::bind(&KeywordDetector::detect_once, this));
    }

    ~KeywordDetector() override {
        if (stream_) {
            Pa_StopStream(stream_);
            Pa_CloseStream(stream_);
        }
        Pa_Terminate();
    }

private:
    void init_audio() {
        PaError err = Pa_Initialize();
        if (err != paNoError) throw std::runtime_error("Pa_Initialize failed");

        int dev_idx = get_parameter("device_index").as_int();
        int sr = get_parameter("sample_rate").as_int();
        frames_per_buffer_ = get_parameter("frames_per_buffer").as_int();

        PaStreamParameters input{};
        input.channelCount = 1;
        input.sampleFormat = paFloat32;
        input.device = (dev_idx >= 0) ? dev_idx : Pa_GetDefaultInputDevice();

        if (input.device == paNoDevice) {
            throw std::runtime_error("No input audio device found. Plug in a USB mic.");
        }

        input.suggestedLatency = Pa_GetDeviceInfo(input.device)->defaultLowInputLatency;
        input.hostApiSpecificStreamInfo = nullptr;

        err = Pa_OpenStream(&stream_, &input, nullptr, sr, frames_per_buffer_, paClipOff, nullptr, nullptr);
        if (err != paNoError) throw std::runtime_error("Pa_OpenStream failed");

        err = Pa_StartStream(stream_);
        if (err != paNoError) throw std::runtime_error("Pa_StartStream failed");

        RCLCPP_INFO(get_logger(), "Audio input started. device=%d sample_rate=%d", input.device, sr);
    }

    void detect_once() {
        if (thresholds_.empty() || !stream_) return;

        const int sr = get_parameter("sample_rate").as_int();
        const double record_seconds = get_parameter("record_seconds").as_double();
        const double gate = get_parameter("min_voice_gate").as_double();
        const int total_frames = (int)std::round(record_seconds * sr);

        std::vector<float> buf(frames_per_buffer_);
        std::vector<double> rms_values;
        rms_values.reserve((total_frames / frames_per_buffer_) + 2);

        int frames_read = 0;
        while (frames_read < total_frames) {
            PaError err = Pa_ReadStream(stream_, buf.data(), frames_per_buffer_);
            if (err != paNoError) {
                RCLCPP_WARN(get_logger(), "Pa_ReadStream error: %s", Pa_GetErrorText(err));
                return;
            }
            rms_values.push_back(rms(buf.data(), buf.size()));
            frames_read += frames_per_buffer_;
        }

        // Average RMS
        double avg = 0.0;
        for (double v : rms_values) avg += v;
        avg /= std::max<size_t>(1, rms_values.size());

        // Simple silence/noise gate or if avg too low, ignore and ask user to repeat
        if (avg < gate) {
            RCLCPP_INFO(get_logger(), "Audio too quiet (avgRMS=%.4f). Ask user to repeat.", avg);
            return;
        }

        // To find best match by distance within tolerance
        std::string best_symptom;
        double best_dist = std::numeric_limits<double>::infinity();

        for (const auto& kv : thresholds_) {
            const std::string& symptom = kv.first;
            const auto& entry = kv.second;
            const double dist = std::fabs(avg - entry.mean_rms);

            if (dist <= entry.tolerance && dist < best_dist) {
                best_dist = dist;
                best_symptom = symptom;
            }
        }

        if (!best_symptom.empty()) {
            std_msgs::msg::String msg;
            msg.data = best_symptom;
            pub_->publish(msg);
            RCLCPP_INFO(get_logger(), "Detected='%s' avgRMS=%.4f", best_symptom.c_str(), avg);
            RCLCPP_INFO(get_logger(), "Published symptom: %s", msg.data.c_str());
        }
        else {
            RCLCPP_INFO(get_logger(), "No match (avgRMS=%.4f). Ask user to repeat.", avg);
        }
    }

    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_;
    rclcpp::TimerBase::SharedPtr timer_;
    std::unordered_map<std::string, ThresholdEntry> thresholds_;

    PaStream* stream_ = nullptr;
    int frames_per_buffer_ = 512;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<KeywordDetector>());
    rclcpp::shutdown();
    return 0;
}

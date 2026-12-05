// SPDX-License-Identifier: BSD-3-Clause
// Ayris bridge over WebRTC AudioProcessing; see LICENSE in this directory.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>

#ifndef WEBRTC_APM_DEBUG_DUMP
#define WEBRTC_APM_DEBUG_DUMP 0
#endif

#include "webrtc/api/audio/audio_processing.h"
#include "webrtc/api/array_view.h"
#include "webrtc/api/scoped_refptr.h"
#include "webrtc/modules/audio_processing/aec3/echo_canceller3.h"

#if defined(_WIN32)
#define AYRIS_EXPORT extern "C" __declspec(dllexport)
#else
#define AYRIS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int kFrames = 160;
constexpr int kMaxRenderChannels = 4;

class LinearEchoFactory final : public webrtc::EchoControlFactory {
public:
    std::unique_ptr<webrtc::EchoControl> Create(int sample_rate_hz,
                                               int render_channels,
                                               int capture_channels) override {
        webrtc::EchoCanceller3Config config;
        config.filter.export_linear_aec_output = true;
        auto multi = webrtc::EchoCanceller3::CreateDefaultMultichannelConfig();
        multi.filter.export_linear_aec_output = true;
        return std::make_unique<webrtc::EchoCanceller3>(
            config, multi, sample_rate_hz, render_channels, capture_channels);
    }
};

struct Aec {
    int channels;
    int delay_ms;
    bool linear;
    rtc::scoped_refptr<webrtc::AudioProcessing> apm;
    std::array<std::array<float, kFrames>, kMaxRenderChannels> reverse{};
    std::array<std::array<float, kFrames>, kMaxRenderChannels> reverse_output{};
    std::array<float, kFrames> capture{};
    std::array<float, kFrames> full_output{};
    std::array<std::array<float, kFrames>, 1> linear_output{};

    bool initialize() {
        webrtc::AudioProcessing::Config config;
        config.pipeline.multi_channel_render = true;
        config.echo_canceller.enabled = true;
        config.echo_canceller.mobile_mode = false;
        config.echo_canceller.export_linear_aec_output = true;
        config.echo_canceller.enforce_high_pass_filtering = false;
        config.high_pass_filter.enabled = false;
        config.noise_suppression.enabled = false;
        config.gain_controller1.enabled = false;
        config.gain_controller2.enabled = false;
        config.transient_suppression.enabled = false;
        apm = webrtc::AudioProcessingBuilder()
            .SetConfig(config)
            .SetEchoControlFactory(std::make_unique<LinearEchoFactory>())
            .Create();
        return apm && apm->set_stream_delay_ms(delay_ms) == 0;
    }

    int process(const int16_t* microphone, const int16_t* reference, int16_t* output) {
        std::array<const float*, kMaxRenderChannels> reverse_in{};
        std::array<float*, kMaxRenderChannels> reverse_out{};
        for (int channel = 0; channel < channels; ++channel) {
            for (int i = 0; i < kFrames; ++i) {
                reverse[channel][i] = reference[i * channels + channel] / 32768.0f;
            }
            reverse_in[channel] = reverse[channel].data();
            reverse_out[channel] = reverse_output[channel].data();
        }
        const webrtc::StreamConfig render_config(16000, channels);
        int error = apm->ProcessReverseStream(reverse_in.data(), render_config,
                                             render_config, reverse_out.data());
        if (error) return error;
        for (int i = 0; i < kFrames; ++i) capture[i] = microphone[i] / 32768.0f;
        const float* capture_in[] = {capture.data()};
        float* capture_out[] = {full_output.data()};
        const webrtc::StreamConfig capture_config(16000, 1);
        error = apm->set_stream_delay_ms(delay_ms);
        if (error) return error;
        error = apm->ProcessStream(capture_in, capture_config, capture_config, capture_out);
        if (error) return error;
        const float* result = full_output.data();
        if (linear) {
            if (!apm->GetLinearAecOutput(rtc::ArrayView<std::array<float, kFrames>>(linear_output))) {
                return -1001;
            }
            result = linear_output[0].data();
        }
        for (int i = 0; i < kFrames; ++i) {
            if (!std::isfinite(result[i])) return -1002;
            output[i] = static_cast<int16_t>(std::clamp(std::lrint(result[i] * 32768.0f),
                                                       -32768L, 32767L));
        }
        return 0;
    }
};
}

AYRIS_EXPORT int ayris_aec3_abi_version() { return 1; }

AYRIS_EXPORT void* ayris_aec3_create(int channels, int delay_ms, int linear) noexcept {
    if (channels < 1 || channels > kMaxRenderChannels || delay_ms < 0 || delay_ms > 500 ||
        (linear != 0 && linear != 1)) return nullptr;
    try {
        auto instance = std::make_unique<Aec>();
        instance->channels = channels;
        instance->delay_ms = delay_ms;
        instance->linear = linear != 0;
        if (!instance->initialize()) return nullptr;
        return instance.release();
    } catch (...) { return nullptr; }
}

AYRIS_EXPORT int ayris_aec3_process(void* state, const int16_t* capture, int capture_frames,
                                  const int16_t* render, int render_frames,
                                  int16_t* output) noexcept {
    if (!state || !capture || !render || !output || capture_frames != kFrames ||
        render_frames != kFrames) return -1003;
    try { return static_cast<Aec*>(state)->process(capture, render, output); }
    catch (...) { return -1004; }
}

AYRIS_EXPORT int ayris_aec3_reset(void* state) noexcept {
    if (!state) return -1003;
    try { return static_cast<Aec*>(state)->initialize() ? 0 : -1004; }
    catch (...) { return -1004; }
}

AYRIS_EXPORT void ayris_aec3_destroy(void* state) noexcept {
    try { delete static_cast<Aec*>(state); } catch (...) {}
}

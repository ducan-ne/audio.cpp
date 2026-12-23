#pragma once

#include "engine/framework/runtime/session.h"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace minitts::app {

struct AppRequest {
    std::string id;
    engine::runtime::TaskRequest request;
};

struct AppRequestResult {
    std::string id;
    engine::runtime::TaskResult result;
    double wall_ms = 0.0;
};

struct AudioChapter {
    std::string id;
    int64_t start_sample = 0;
    int64_t end_sample = 0;
};

struct AppBatchRequest {
    std::vector<AppRequest> requests;
};

struct AppBatchResult {
    std::vector<AppRequestResult> results;
    std::optional<engine::runtime::AudioBuffer> merged_audio;
    std::vector<AudioChapter> chapters;
    double prepare_ms = 0.0;
    double session_wall_ms = 0.0;
};

enum class AudioMergeMode {
    None,
    Concat,
};

AudioMergeMode parse_audio_merge_mode(const std::string & value);

AppBatchResult run_offline_batch(
    engine::runtime::IVoiceTaskSession & session,
    engine::runtime::IOfflineVoiceTaskSession & offline,
    AppBatchRequest & batch,
    AudioMergeMode audio_merge_mode,
    const std::function<void(size_t, const AppRequestResult &)> & on_result = {});

struct NativeBatchLimits {
    size_t requests = 1;
    // Recordings times the longest one, in seconds: what a batch's memory grows with. 0: no limit.
    double audio_seconds = 0.0;
};

// Runs the requests in the model's native batches, those of similar audio length
// together (a batch is padded to its longest recording).
// on_result is called as recordings finish, not in request order; the returned
// results are in request order. An item's wall_ms runs from the start of its batch.
AppBatchResult run_native_batch(
    engine::runtime::IVoiceTaskSession & session,
    AppBatchRequest & batch,
    const NativeBatchLimits & limits,
    AudioMergeMode audio_merge_mode,
    const std::function<void(size_t, const AppRequestResult &)> & on_result = {});

}  // namespace minitts::app

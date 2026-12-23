#include "execution.h"
#include "engine/framework/runtime/options.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>

namespace minitts::app {
namespace {

engine::runtime::AudioBuffer concat_audio_outputs(
    const std::vector<AppRequestResult> & results,
    std::vector<AudioChapter> & chapters) {
    engine::runtime::AudioBuffer merged;
    for (const auto & item : results) {
        if (!item.result.audio_output.has_value()) {
            continue;
        }
        const auto & audio = *item.result.audio_output;
        if (merged.sample_rate == 0) {
            merged.sample_rate = audio.sample_rate;
            merged.channels = audio.channels;
        }
        if (audio.sample_rate != merged.sample_rate || audio.channels != merged.channels) {
            throw std::runtime_error("cannot merge batch audio outputs with different sample rates or channel counts");
        }
        const int64_t start = static_cast<int64_t>(merged.samples.size() / static_cast<size_t>(merged.channels));
        merged.samples.insert(merged.samples.end(), audio.samples.begin(), audio.samples.end());
        const int64_t end = static_cast<int64_t>(merged.samples.size() / static_cast<size_t>(merged.channels));
        chapters.push_back(AudioChapter{item.id, start, end});
    }
    if (merged.sample_rate == 0) {
        throw std::runtime_error("batch audio merge requested but no request produced a primary audio output");
    }
    return merged;
}

}  // namespace

AudioMergeMode parse_audio_merge_mode(const std::string & value) {
    if (value == "none") {
        return AudioMergeMode::None;
    }
    if (value == "concat") {
        return AudioMergeMode::Concat;
    }
    throw std::runtime_error("--batch-merge-audio must be none or concat");
}

AppBatchResult run_offline_batch(
    engine::runtime::IVoiceTaskSession & session,
    engine::runtime::IOfflineVoiceTaskSession & offline,
    AppBatchRequest & batch,
    AudioMergeMode audio_merge_mode,
    const std::function<void(size_t, const AppRequestResult &)> & on_result) {
    if (batch.requests.empty()) {
        throw std::runtime_error("offline batch requires at least one request");
    }
    using Clock = std::chrono::steady_clock;
    const auto to_ms = [](Clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    const auto session_start = Clock::now();

    bool prepare_per_item = engine::runtime::resolve_random_seed(batch.requests.front().request.options);
    const auto prepare_start = Clock::now();
    session.prepare(engine::runtime::build_preparation_request(batch.requests.front().request));
    AppBatchResult out;
    out.prepare_ms = to_ms(Clock::now() - prepare_start);
    out.results.reserve(batch.requests.size());
    for (auto & item : batch.requests) {
        const auto run_start = Clock::now();
        if (&item != &batch.requests.front()) {
            prepare_per_item = engine::runtime::resolve_random_seed(item.request.options) || prepare_per_item;
            if (prepare_per_item) {
                session.prepare(engine::runtime::build_preparation_request(item.request));
            }
        }
        auto result = offline.run(item.request);
        const double wall_ms = to_ms(Clock::now() - run_start);
        out.results.push_back(AppRequestResult{
            item.id,
            std::move(result),
            wall_ms,
        });
        if (on_result) {
            on_result(out.results.size() - 1, out.results.back());
        }
    }
    out.session_wall_ms = to_ms(Clock::now() - session_start);
    if (audio_merge_mode == AudioMergeMode::Concat) {
        out.merged_audio = concat_audio_outputs(out.results, out.chapters);
    }
    return out;
}

AppBatchResult run_native_batch(
    engine::runtime::IVoiceTaskSession & session,
    AppBatchRequest & batch,
    const NativeBatchLimits & limits,
    AudioMergeMode audio_merge_mode,
    const std::function<void(size_t, const AppRequestResult &)> & on_result) {
    if (batch.requests.empty()) {
        throw std::runtime_error("offline batch requires at least one request");
    }
    auto * batched = dynamic_cast<engine::runtime::IBatchedOfflineVoiceTaskSession *>(&session);
    if (batched == nullptr) {
        throw std::runtime_error("--native-batch is not supported by " + session.family());
    }
    using Clock = std::chrono::steady_clock;
    const auto to_ms = [](Clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    const auto session_start = Clock::now();
    const auto seconds = [&](size_t index) {
        const auto & audio = batch.requests[index].request.audio_input;
        return audio.has_value() && audio->sample_rate > 0 && audio->channels > 0
            ? static_cast<double>(audio->samples.size()) / audio->channels / audio->sample_rate
            : 0.0;
    };
    std::vector<size_t> order(batch.requests.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return seconds(a) < seconds(b); });

    AppBatchResult out;
    out.results.resize(batch.requests.size());
    for (size_t begin = 0, end = 0; begin < order.size(); begin = end) {
        // Sorted, so the recording added last is the longest.
        end = begin + 1;
        while (end < order.size() && end - begin < limits.requests &&
               (limits.audio_seconds <= 0.0 || (end - begin + 1) * seconds(order[end]) <= limits.audio_seconds)) {
            ++end;
        }
        std::vector<engine::runtime::TaskRequest> requests;
        requests.reserve(end - begin);
        for (size_t i = begin; i < end; ++i) {
            auto & request = batch.requests[order[i]].request;
            engine::runtime::resolve_random_seed(request.options);
            requests.push_back(request);
        }
        const auto prepare_start = Clock::now();
        session.prepare(engine::runtime::build_preparation_request(requests.front()));
        out.prepare_ms += to_ms(Clock::now() - prepare_start);
        const auto run_start = Clock::now();
        batched->run_batch(requests, [&](size_t row, engine::runtime::TaskResult result) {
            const size_t index = order[begin + row];
            out.results[index] = AppRequestResult{
                batch.requests[index].id,
                std::move(result),
                to_ms(Clock::now() - run_start),
            };
            if (on_result) {
                on_result(index, out.results[index]);
            }
        });
    }
    out.session_wall_ms = to_ms(Clock::now() - session_start);
    if (audio_merge_mode == AudioMergeMode::Concat) {
        out.merged_audio = concat_audio_outputs(out.results, out.chapters);
    }
    return out;
}

}  // namespace minitts::app

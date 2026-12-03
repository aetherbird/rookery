#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace rookery {

struct SamplingParams {
    float    temperature        = 0.6f;
    float    top_p              = 0.95f;
    int      top_k              = 20;
    uint64_t seed               = 42;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    int      penalty_last_n     = 256; // <= 0 means full generated history
};

class Sampler {
public:
    explicit Sampler(const SamplingParams & p) : params_(p), rng_(p.seed) {}

    bool has_penalties() const {
        return params_.presence_penalty != 0.0f ||
               params_.frequency_penalty != 0.0f ||
               params_.repetition_penalty != 1.0f;
    }

    bool is_greedy() const {
        return !has_penalties() && (params_.temperature <= 0.0f || params_.top_k == 1);
    }

    void reset_history() {
        history_.clear();
        counts_.clear();
    }

    void observe_token(int32_t tok) {
        if (!has_penalties()) return;
        history_.push_back(tok);
        counts_[tok] += 1;
        if (params_.penalty_last_n > 0 && static_cast<int>(history_.size()) > params_.penalty_last_n) {
            const int32_t old_tok = history_.front();
            history_.pop_front();
            auto it = counts_.find(old_tok);
            if (it != counts_.end()) {
                if (--it->second <= 0) counts_.erase(it);
            }
        }
    }

    struct SparseDist {
        std::vector<int32_t> ids;
        std::vector<float>   probs; // sums to 1.0
        float prob_of(int32_t tok) const {
            for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == tok) return probs[i];
            return 0.0f;
        }
    };

    SparseDist filtered_distribution(const float * logits, int V) const {
        const float * src = logits;
        if (has_penalties() && !counts_.empty()) {
            work_logits_.resize(static_cast<size_t>(V));
            std::memcpy(work_logits_.data(), logits, static_cast<size_t>(V) * sizeof(float));
            const float rep = params_.repetition_penalty;
            const float fp  = params_.frequency_penalty;
            const float pp  = params_.presence_penalty;
            for (const auto & kv : counts_) {
                const int32_t tid = kv.first;
                if (tid < 0 || tid >= V) continue;
                float l = work_logits_[tid];
                if (rep != 1.0f) {
                    l = (l > 0.0f) ? (l / rep) : (l * rep);
                }
                if (fp != 0.0f) l -= fp * static_cast<float>(kv.second);
                if (pp != 0.0f) l -= pp;
                work_logits_[tid] = l;
            }
            src = work_logits_.data();
        }

        SparseDist sd;
        if (params_.temperature <= 0.0f || params_.top_k == 1) {
            int32_t best = static_cast<int32_t>(std::max_element(src, src + V) - src);
            sd.ids   = {best};
            sd.probs = {1.0f};
            return sd;
        }

        const int K = (params_.top_k > 0 && params_.top_k < V) ? params_.top_k : std::min(V, 64);
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(K);
        float min_v = -1e30f;
        int   min_i = 0;
        for (int i = 0; i < V; ++i) {
            const float v = src[i];
            if (static_cast<int>(top.size()) < K) {
                top.emplace_back(v, i);
                if (static_cast<int>(top.size()) == K) {
                    min_v = top[0].first; min_i = 0;
                    for (int j = 1; j < K; ++j) {
                        if (top[j].first < min_v) { min_v = top[j].first; min_i = j; }
                    }
                }
            } else if (v > min_v) {
                top[min_i] = {v, i};
                min_v = top[0].first; min_i = 0;
                for (int j = 1; j < K; ++j) {
                    if (top[j].first < min_v) { min_v = top[j].first; min_i = j; }
                }
            }
        }
        std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) { return a.first > b.first; });

        const float inv_t = 1.0f / params_.temperature;
        const float max_l = top[0].first;
        std::vector<float> probs(K);
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            probs[i] = std::exp((top[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (float & p : probs) p /= sum;

        int cutoff = K;
        if (params_.top_p > 0.0f && params_.top_p < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < K; ++i) {
                cum += probs[i];
                if (cum >= params_.top_p) { cutoff = i + 1; break; }
            }
        }
        float renorm = 0.0f;
        for (int i = 0; i < cutoff; ++i) renorm += probs[i];
        const float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
        sd.ids.resize(cutoff);
        sd.probs.resize(cutoff);
        for (int i = 0; i < cutoff; ++i) {
            sd.ids[i]   = top[i].second;
            sd.probs[i] = probs[i] * inv_r;
        }
        return sd;
    }

    int32_t sample_dist(const SparseDist & sd) {
        if (sd.ids.size() <= 1) return sd.ids.empty() ? 0 : sd.ids[0];
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        const float r = u(rng_);
        float acc = 0.0f;
        for (size_t i = 0; i < sd.ids.size(); ++i) {
            acc += sd.probs[i];
            if (r <= acc) return sd.ids[i];
        }
        return sd.ids.back();
    }

    // Exact lossless Leviathan et al. speculative verification:
    // Returns true if `draft_tok` is accepted; otherwise returns false and writes resampled token to `corrected_tok`!
    bool verify_speculative(int32_t draft_tok,
                            const SparseDist & target_p,
                            const SparseDist & draft_q,
                            int32_t & corrected_tok) {
        const float p = target_p.prob_of(draft_tok);
        const float q = draft_q.prob_of(draft_tok);
        if (q > 0.0f && p >= q) return true;
        if (q > 0.0f && p > 0.0f) {
            std::uniform_real_distribution<float> u(0.0f, 1.0f);
            if (u(rng_) <= (p / q)) return true;
        }
        // Reject: sample from norm(max(0, target_p - draft_q))
        SparseDist residual;
        float rsum = 0.0f;
        for (size_t i = 0; i < target_p.ids.size(); ++i) {
            float diff = target_p.probs[i] - draft_q.prob_of(target_p.ids[i]);
            if (diff > 0.0f) {
                residual.ids.push_back(target_p.ids[i]);
                residual.probs.push_back(diff);
                rsum += diff;
            }
        }
        if (rsum > 0.0f) {
            const float inv = 1.0f / rsum;
            for (float & v : residual.probs) v *= inv;
            corrected_tok = sample_dist(residual);
        } else {
            corrected_tok = sample_dist(target_p);
        }
        return false;
    }

    int32_t sample(const std::vector<float> & logits) {
        return sample_dist(filtered_distribution(logits.data(), static_cast<int>(logits.size())));
    }

private:
    SamplingParams                       params_;
    std::mt19937_64                      rng_;
    std::deque<int32_t>                  history_;
    std::unordered_map<int32_t, int>     counts_;
    mutable std::vector<float>           work_logits_;
};

} // namespace rookery

// tests/models/qwen4exp/shipped_profiles_test.cpp - shipped expert-profile lookup for both built qwen4exp geometries.
#include "models/qwen4exp/cli/options.hpp"
#include "basalt/core/model_file.hpp"

#include <cstdio>
#include <filesystem>
#include <string>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::core::Json;
    using basalt::core::parse_json;
    using basalt::models::qwen4exp::cli::profile_key;
    using basalt::models::qwen4exp::cli::shipped_profiles;

    Json a3b;
    std::string err;
    const std::string raw =
        R"({"gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":41,"qwen4exp.expert_count":256,"qwen4exp.nextn_predict_layers":1}})";
    const bool parsed = parse_json(raw.data(), raw.size(), a3b, err);
    check(parsed, "parse 40x256 pack metadata with embedded nextn layer");
    const std::string key_a3b = profile_key(a3b);
    check(key_a3b == "qwen4exp-40x256", "profile_key strips nextn layer to qwen4exp-40x256");

    const auto profs_a3b = shipped_profiles(key_a3b);
    check(profs_a3b.size() == 1 && profs_a3b[0] == "qwen4exp-40x256.prof", "shipped_profiles resolves qwen4exp-40x256.prof");
    check(std::filesystem::exists(std::filesystem::path("data/profiles") / profs_a3b[0]),
          "data/profiles/qwen4exp-40x256.prof exists in repository");

    const auto profs_flash = shipped_profiles("qwen4exp-48x512");
    check(profs_flash.size() == 1 && profs_flash[0] == "qwen4exp-48x512.prof", "shipped_profiles preserves qwen4exp-48x512.prof");
    check(shipped_profiles("qwen4exp-12x64").empty(), "unknown geometry returns no shipped profile");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}

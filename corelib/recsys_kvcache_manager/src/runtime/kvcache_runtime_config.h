#pragma once

#include <ATen/ATen.h>

#include <filesystem>
#include <string>
#include <unordered_map>

namespace kvcache_manager {

using ConfigMap = std::unordered_map<std::string, std::string>;

ConfigMap load_yaml_config(const std::filesystem::path& path);
std::filesystem::path find_config_path();
std::string get_required_config_string(const ConfigMap& config, const std::string& name);
int get_config_int(const ConfigMap& config, const std::string& name);
// Optional values: a missing or empty key yields the default. Malformed values
// raise an error that names the key.
int64_t get_config_int_or(const ConfigMap& config, const std::string& name, int64_t fallback);
double get_config_double_or(const ConfigMap& config, const std::string& name, double fallback);
// Accepts 1/0, true/false, yes/no and on/off (case-insensitive).
bool get_config_bool_or(const ConfigMap& config, const std::string& name, bool fallback);
std::string get_config_string_or(const ConfigMap& config, const std::string& name,
                                 const std::string& fallback);
at::ScalarType get_config_dtype(const ConfigMap& config);

} // namespace kvcache_manager
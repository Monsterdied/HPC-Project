/**
 * @file Logger.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include <memory>
#include "spdlog/async.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include "spdlog/spdlog.h"

class Logger {

private:
    std::shared_ptr<spdlog::logger> _logger;

public:
    Logger() {
        if (spdlog::get("HPC_LAB_LOGGER") != nullptr) {
            _logger = spdlog::get("HPC_LAB_LOGGER");
        } else {
            _logger = spdlog::stdout_color_mt<spdlog::synchronous_factory>("HPC_LAB_LOGGER");
            _logger->set_level(spdlog::level::trace);
        }
    }

    [[nodiscard]] std::shared_ptr<spdlog::logger> getLogger() const { return _logger; }
};

const static inline Logger DEFAULT_LOGGER{};

#define LOG_TRACE(msg, ...) SPDLOG_LOGGER_TRACE(DEFAULT_LOGGER.getLogger(), msg, ##__VA_ARGS__)
#define LOG_DEBUG(msg, ...) SPDLOG_LOGGER_DEBUG(DEFAULT_LOGGER.getLogger(), msg, ##__VA_ARGS__)
#define LOG_INFO(msg, ...) SPDLOG_LOGGER_INFO(DEFAULT_LOGGER.getLogger(), msg, ##__VA_ARGS__)
#define LOG_WARN(msg, ...) SPDLOG_LOGGER_WARN(DEFAULT_LOGGER.getLogger(), msg, ##__VA_ARGS__)
#define LOG_ERROR(msg, ...) SPDLOG_LOGGER_ERROR(DEFAULT_LOGGER.getLogger(), msg, ##__VA_ARGS__)
#define LOG_CRITICAL(msg, ...) SPDLOG_LOGGER_CRITICAL(DEFAULT_LOGGER.getLogger(), msg, ##__VA_ARGS__)
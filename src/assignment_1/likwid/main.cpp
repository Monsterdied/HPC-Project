/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 14.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <chrono>
#include <random>
#include <vector>
#include "common/Logger.h"
// #include <likwid-marker.h>
#include <likwid.h>

/**
 * @class RigidBody
 * @brief Represents a rigid body in 3D space with coordinates x, y, and z.
 */
class RigidBody {
    /** Random generator that exists throughout the simulation */
    static std::mt19937 gen;

public:
    /** X Coordinate */
    double x;
    /** Y Coordinate */
    double y;
    /** Z Coordinate */
    double z;

    /**
     * @brief Constructs a RigidBody with randomized coordinates between 0 and 1.
     */
    RigidBody() {
        std::uniform_real_distribution<double> distribution{0.0, 1.0};
        x = distribution(gen);
        y = distribution(gen);
        z = distribution(gen);
    }

    /**
     * @brief Moves the rigid body by specified deltas in the x, y, and z directions.
     * @param dx Delta x.
     * @param dy Delta y.
     * @param dz Delta z.
     */
    void move(const double dx, const double dy, const double dz) {
        x += dx;
        y += dy;
        z += dz;
    }
};

// The static member has to be defined outside the class.
std::mt19937 RigidBody::gen(std::random_device{}());

/**
 * @brief Applies gravity to a vector of RigidBody objects over a time step.
 * @param dt Time step duration.
 * @param bodies Vector of RigidBody objects.
 */
void gravity(const double dt, std::vector<RigidBody> &bodies) {
    LIKWID_MARKER_START("Gravity");
    for (auto &b : bodies) {
        b.move(0.0, 0.0, 0.5 * 9.81 * dt * dt);
    }
    LIKWID_MARKER_STOP("Gravity");
}

int main(int argc, char *argv[]) {
    // Input parsing and processing
    if (argc != 3) {
        LOG_ERROR("Usage: {} <NumParticles> <numIterations>", argv[0]);
        return 1;
    }

    LIKWID_MARKER_INIT;
    LIKWID_MARKER_THREADINIT;
    LIKWID_MARKER_REGISTER("Gravity");

    size_t numParticles, numIterations;
    try {
        numParticles = std::stoull(argv[1]);
        numIterations = std::stoull(argv[2]);
    } catch (const std::exception &e) {
        LOG_ERROR("Error parsing input: {}", e.what());
        return 2;
    }
    LOG_INFO("Number of Particles : {}", numParticles);
    LOG_INFO("Number of Iterations: {}", numIterations);

    // Initialize the simulation
    std::vector<RigidBody> bodies(numParticles);

    // Run the simulation with time measurements
    constexpr double dt = 0.001;
    const auto start = std::chrono::high_resolution_clock::now();
    for (int iteration = 0; iteration < numIterations; ++iteration) {
        gravity(dt, bodies);
    }
    const auto end = std::chrono::high_resolution_clock::now();
    const auto elapsedSeconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();

    // Output
    LOG_INFO("Simulation time: {} s", elapsedSeconds);
    LOG_INFO("Bandwidth      : {} MB/s", numIterations * numParticles * sizeof(double) * 1e-6 / elapsedSeconds);

    LIKWID_MARKER_CLOSE;

    return 0;
}

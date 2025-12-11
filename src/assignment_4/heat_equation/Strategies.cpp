/**
 * @file Strategies.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "Strategies.h"

namespace hpc::heat {

    Strategy::Strategy(const unsigned int cells, const std::array<double, 2> &domainSize,
                       const std::array<double, 2> &domainOffset, const double diffusivity, const double tEnd,
                       const double plotDt, const bool printVtk)
        : _numberOfCellsPerDirection{cells, cells},
          _cellSize{domainSize[0] / _numberOfCellsPerDirection[0], domainSize[1] / _numberOfCellsPerDirection[1]},
          _domainOffset{domainOffset},
          _diffusivity{diffusivity},
          _tEnd{tEnd},
          _deltaT{_cellSize[0] * _cellSize[0] * _cellSize[1] * _cellSize[1] /
                  (2.0 * _diffusivity * (_cellSize[0] + _cellSize[1]))},
          _prevValues((2 + _numberOfCellsPerDirection[0]) * (_numberOfCellsPerDirection[1] + 2), 0.0),
          _curValues(_numberOfCellsPerDirection[0] * _numberOfCellsPerDirection[1], 0.0),
          _plotDt{plotDt},
          _printVtk{printVtk},
          _plotNumber{0} {}

    double Strategy::run() {
        const auto start = std::chrono::high_resolution_clock::now();
        double lastPlotTimeStamp{0.0};
        LOG_DEBUG("Starting the Heat Simulation...");
        for (double t = 0; t < _tEnd; t += _deltaT) {
            this->loop();
            this->plot(t, lastPlotTimeStamp);
        }
        LOG_DEBUG("Heat Simulation Finished.");
        const auto end = std::chrono::high_resolution_clock::now();
        const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        this->finalize();
        return elapsed_seconds.count();
    }

    TemperatureData Strategy::getTemperatureData() const { return computeStatistics(_curValues); }

    void Strategy::initialize() {
        // Initialize initial conditions
        apply_initial_conditions(_curValues, _numberOfCellsPerDirection, _cellSize, _domainOffset);
        if (_printVtk) {
            writeToVTKFile(_curValues, _numberOfCellsPerDirection, _cellSize, _domainOffset, "solution_0");
        }
    }

    void Strategy::plot(const double t, double &lastPlotTimeStamp) {
        if (_printVtk && t >= lastPlotTimeStamp + _plotDt) {
            writeToVTKFile(_curValues, _numberOfCellsPerDirection, _cellSize, _domainOffset,
                           "solution_" + std::to_string(++_plotNumber));
            lastPlotTimeStamp = t;
        }
    }

    void Strategy::finalize() {
        if (_printVtk) {
            writeToVTKFile(_curValues, _numberOfCellsPerDirection, _cellSize, _domainOffset,
                           "solution_" + std::to_string(++_plotNumber));
        }
    }

    void OpenMPStrategy::loop() {
        // Copy current values to previous values with halo
        copyValues(_curValues, _prevValues, _numberOfCellsPerDirection);
        // Apply boundary conditions to the halo
        apply_boundary_conditions_to_halo(_prevValues, _numberOfCellsPerDirection);
        // Apply the stencil
        performFVStencil(_curValues, _prevValues, _numberOfCellsPerDirection, _cellSize, _diffusivity, _deltaT);
    }

    NaivSYCLStrategy::NaivSYCLStrategy(const unsigned int cells, const std::array<double, 2> &domainSize,
                       const std::array<double, 2> &domainOffset, const double diffusivity, const double tEnd,
                       const double plotDt, const bool printVtk)
        : SYCLStrategy(cells, domainSize, domainOffset, diffusivity, tEnd, plotDt, printVtk),
          _prevValues_device{sycl::malloc_device<double>((2 + _numberOfCellsPerDirection[0]) * (_numberOfCellsPerDirection[1] + 2), _queue)},
          _curValues_device{sycl::malloc_device<double>(_numberOfCellsPerDirection[0] * _numberOfCellsPerDirection[1], _queue)}
        {}
    NaivSYCLStrategy::~NaivSYCLStrategy(){
        sycl::free(_prevValues_device, _queue);
        sycl::free(_curValues_device, _queue);
    }

    void NaivSYCLStrategy::loop() {
        // Copy current values to previous values with halo
        copyValues(_curValues, _prevValues, _numberOfCellsPerDirection);
        // Apply boundary conditions to the halo
        apply_boundary_conditions_to_halo(_prevValues, _numberOfCellsPerDirection);
        //Copy data to device
        _queue.copy(_prevValues.data(), _prevValues_device, _prevValues.size());
        // Apply the stencil
        naiveSYCLPerformFVStencil(_queue, _curValues_device, _prevValues_device, _numberOfCellsPerDirection, _cellSize, _diffusivity, _deltaT);
        //Copy data from device
        _queue.copy(_curValues_device, _curValues.data(), _curValues.size());
    }

    //=====  DOUBLE PRECISION CLASS =============

    double OptimizedSYCLStrategy::run() {
        const auto start = std::chrono::high_resolution_clock::now();
        double lastPlotTimeStamp{0.0};
        LOG_DEBUG("Starting the Heat Simulation...");
        // LOG_INFO("Running optimized run func");
        this->loop();
        // for (double t = 0; t < _tEnd; t += _deltaT) {
        //     this->loop();
        //     this->plot(t, lastPlotTimeStamp);
        // }
        LOG_DEBUG("Heat Simulation Finished.");
        const auto end = std::chrono::high_resolution_clock::now();
        const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        this->finalize();
        return elapsed_seconds.count();
    }

    OptimizedSYCLStrategy::OptimizedSYCLStrategy(const unsigned int cells, const std::array<double, 2> &domainSize,
                       const std::array<double, 2> &domainOffset, const double diffusivity, const double tEnd,
                       const double plotDt, const bool printVtk)
        : SYCLStrategy(cells, domainSize, domainOffset, diffusivity, tEnd, plotDt, printVtk),
          _prevValues_device{(double*) sycl::aligned_alloc_device(128, _numberOfCellsPerDirection[0] * _numberOfCellsPerDirection[1] * sizeof(double), _queue)},
          _curValues_device{(double*)sycl::aligned_alloc_device(128, _numberOfCellsPerDirection[0] * _numberOfCellsPerDirection[1] * sizeof(double), _queue)}
        {}
    OptimizedSYCLStrategy::~OptimizedSYCLStrategy(){
        sycl::free(_prevValues_device, _queue);
        sycl::free(_curValues_device, _queue);
    }

    void OptimizedSYCLStrategy::loop() {
        _queue.copy(_curValues.data(), _curValues_device, _curValues.size());
        _queue.wait();
        for (double t = 0; t < _tEnd; t += _deltaT) {
            // Swap pingpong buffers
            std::swap(_curValues_device, _prevValues_device);
            opt_SYCL_fused_copy_boundary_and_fd(_queue, _curValues_device, _prevValues_device, _numberOfCellsPerDirection, _cellSize, _diffusivity, _deltaT);
        }
        _queue.copy(_curValues_device, _curValues.data(), _curValues.size());
        _queue.wait();
    }

    //=====  SINGLE PRECISION CLASS =============

    double OptimizedSYCLStrategyFloat::run() {
        const auto start = std::chrono::high_resolution_clock::now();
        double lastPlotTimeStamp{0.0};
        LOG_DEBUG("Starting the Heat Simulation...");
        // LOG_INFO("Running optimized run func");
        this->loop();
        LOG_DEBUG("Heat Simulation Finished.");
        const auto end = std::chrono::high_resolution_clock::now();
        const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        this->finalize();
        return elapsed_seconds.count();
    }

    void OptimizedSYCLStrategyFloat::initialize() {
        // Initialize initial conditions
        LOG_INFO("Running initializer of float optimized");
        apply_initial_conditions(_curValues_float, _numberOfCellsPerDirection, _cellSize, _domainOffset);
    }

    OptimizedSYCLStrategyFloat::OptimizedSYCLStrategyFloat(const unsigned int cells, const std::array<double, 2> &domainSize,
                       const std::array<double, 2> &domainOffset, const double diffusivity, const double tEnd,
                       const double plotDt, const bool printVtk)
        : SYCLStrategy(cells, domainSize, domainOffset, diffusivity, tEnd, plotDt, printVtk),
          _prevValues_device{(float*) sycl::aligned_alloc_device(128, _numberOfCellsPerDirection[0] * _numberOfCellsPerDirection[1] * sizeof(float), _queue)},
          _curValues_device{(float*)sycl::aligned_alloc_device(128, _numberOfCellsPerDirection[0] * _numberOfCellsPerDirection[1] * sizeof(float), _queue)},
          _curValues_float(_numberOfCellsPerDirection[0] * _numberOfCellsPerDirection[1], 0.0)
        {}
    OptimizedSYCLStrategyFloat::~OptimizedSYCLStrategyFloat(){
        sycl::free(_prevValues_device, _queue);
        sycl::free(_curValues_device, _queue);
    }

    void OptimizedSYCLStrategyFloat::loop() {
        _queue.copy(_curValues_float.data(), _curValues_device, _curValues_float.size());
        _queue.wait();
        std::array<float, 2> _cellSize_float = {(float) _cellSize[0], (float) _cellSize[1]};
        for (double t = 0; t < _tEnd; t += _deltaT) {
            // Swap pingpong buffers
            std::swap(_curValues_device, _prevValues_device);
            opt_SYCL_fused_copy_boundary_and_fd_float(_queue, _curValues_device, _prevValues_device, _numberOfCellsPerDirection, _cellSize_float, (float)_diffusivity, (float)_deltaT);
        }
        _queue.copy(_curValues_device, _curValues_float.data(), _curValues_float.size());
        _queue.wait();
    }
    TemperatureData OptimizedSYCLStrategyFloat::getTemperatureData() const { return computeStatistics(_curValues_float); }

    std::unique_ptr<Strategy> make_strategy(const MODE &mode, unsigned int cells,
                                            const std::array<double, 2> &domainSize,
                                            const std::array<double, 2> &domainOffset, double diffusivity, double tEnd,
                                            double plotDt, bool printVtk) {
        switch (mode) {
        case MODE::OpenMP:
            return std::make_unique<OpenMPStrategy>(cells, domainSize, domainOffset, diffusivity, tEnd, plotDt,
                                                    printVtk);
        case MODE::SYCL_Naive:
            return std::make_unique<NaivSYCLStrategy>(cells, domainSize, domainOffset, diffusivity, tEnd, plotDt,
                                                      printVtk);
        case MODE::SYCL_Optimized:
            return std::make_unique<OptimizedSYCLStrategy>(cells, domainSize, domainOffset, diffusivity, tEnd, plotDt,
                                                           printVtk);
        case MODE::SYCL_Optimized_float:
            return std::make_unique<OptimizedSYCLStrategyFloat>(cells, domainSize, domainOffset, diffusivity, tEnd, plotDt,
                                                           printVtk);
        }
        return nullptr;
    }

} // namespace hpc::heat

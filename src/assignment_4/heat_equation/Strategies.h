/**
 * @file Strategies.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include <array>
#include <memory>
#include <sstream>
#include "Definitions.h"
#include "SYCL/sycl.hpp"
#include "Scenario.h"
#include "Solver.h"
#include "Utility.h"

namespace hpc::heat {

    /**
     * @brief Abstract base class for implementing different heat simulation strategies.
     */
    class Strategy {

    protected:
        const std::array<unsigned int, 2> _numberOfCellsPerDirection; ///< Number of cells in each direction.
        const std::array<double, 2> _cellSize;                        ///< Size of each cell.
        const std::array<double, 2> _domainOffset;                    ///< Offset of the domain.
        const double _diffusivity;                                    ///< Diffusivity constant.
        const double _tEnd;                                           ///< End time for the simulation.
        const double _deltaT;                                         ///< Time step size.

        vector_type _prevValues; ///< Values of the previous time step.
        vector_type _curValues;  ///< Values of the current time step.

        const double _plotDt; ///< Interval for plotting.
        const bool _printVtk; ///< Flag to print VTK files.
        int _plotNumber;      ///< Number of plots generated.

    public:
        /**
         * @brief Constructs a Strategy object.
         *
         * @param cells Number of cells per direction.
         * @param domainSize Size of the domain.
         * @param domainOffset Offset of the domain.
         * @param diffusivity Diffusivity constant.
         * @param tEnd End time for the simulation.
         * @param plotDt Interval for plotting.
         * @param printVtk Flag to print VTK files.
         */
        Strategy(unsigned int cells, const std::array<double, 2> &domainSize, const std::array<double, 2> &domainOffset,
                 double diffusivity, double tEnd, double plotDt, bool printVtk);

        /** Virtual Default Destructor */
        virtual ~Strategy() = default;

        /**
         * @brief Runs the simulation.
         * @return the runtime in seconds
         */
        virtual double run();

        /**
         * @brief Initializes the simulation.
         */
        virtual void initialize();

        /**
         * Returns the temperature data
         * @return TemperatureData structure containing average, minimal, maximal values and mean deviation.
         */
        [[nodiscard]] virtual TemperatureData getTemperatureData() const;

    protected:
        /**
         * @brief The main simulation loop to be implemented by derived classes.
         */
        virtual void loop() = 0;

        /**
         * @brief Plots the current state of the simulation.
         *
         * @param t Current simulation time.
         * @param lastPlotTimeStamp Time stamp of the last plot.
         */
        virtual void plot(double t, double &lastPlotTimeStamp);

        /**
         * @brief Finalizes the simulation.
         */
        virtual void finalize();
    };

    /**
     * @brief Implementation of Strategy using OpenMP.
     */
    class OpenMPStrategy final : public Strategy {
    public:
        using Strategy::Strategy;

    protected:
        /**
         * @brief The main simulation loop for OpenMP strategy.
         */
        void loop() override;
    };

    /**
     * @brief Base class for SYCL-based strategies.
     */
    class SYCLStrategy : public Strategy {
    public:
        using Strategy::Strategy;

    protected:
        sycl::queue _queue{sycl::default_selector_v};
        // TODO: Maybe add a SYCL queue as member as it is required by both subclasses? Just some suggestion :)
    };

    /**
     * @brief Naive implementation of SYCL-based strategy.
     */
    class NaivSYCLStrategy final : public SYCLStrategy {
    public:
        using SYCLStrategy::SYCLStrategy;
        NaivSYCLStrategy(unsigned int cells, const std::array<double, 2> &domainSize, const std::array<double, 2> &domainOffset,
                 double diffusivity, double tEnd, double plotDt, bool printVtk);
        ~NaivSYCLStrategy();

    protected:
        /**
         * @brief The main simulation loop for naive SYCL strategy.
         */
        void loop() override;
        double *_prevValues_device, *_curValues_device;
    };

    /**
     * @brief Optimized implementation of SYCL-based strategy.
     */
    class OptimizedSYCLStrategy final : public SYCLStrategy {
    public:
        using SYCLStrategy::SYCLStrategy;
        OptimizedSYCLStrategy(unsigned int cells, const std::array<double, 2> &domainSize, const std::array<double, 2> &domainOffset,
                 double diffusivity, double tEnd, double plotDt, bool printVtk);
        ~OptimizedSYCLStrategy();

        double run() override;

    protected:
        /**
         * @brief The main simulation loop for optimized SYCL strategy.
         */
        void loop() override;
        double *_prevValues_device, *_curValues_device;
    };

    /**
     * @brief Optimized implementation of SYCL-based strategy using single precision floats.
     */
    class OptimizedSYCLStrategyFloat final : public SYCLStrategy {
    public:
        using SYCLStrategy::SYCLStrategy;
        void initialize() override;
        OptimizedSYCLStrategyFloat(unsigned int cells, const std::array<double, 2> &domainSize, const std::array<double, 2> &domainOffset,
                 double diffusivity, double tEnd, double plotDt, bool printVtk);
        ~OptimizedSYCLStrategyFloat();

        double run() override;
        [[nodiscard]] TemperatureData getTemperatureData() const override;

    protected:
        /**
         * @brief The main simulation loop for optimized SYCL strategy.
         */
        void loop() override;
        float *_prevValues_device, *_curValues_device;
        vector_type_float _curValues_float;
    };

    /**
     * @brief Factory function to create different strategies based on the mode.
     *
     * @param mode Strategy mode (OpenMP, SYCL_Naive, SYCL_Optimized).
     * @param cells Number of cells per direction.
     * @param domainSize Size of the domain.
     * @param domainOffset Offset of the domain.
     * @param diffusivity Diffusivity constant.
     * @param tEnd End time for the simulation.
     * @param plotDt Interval for plotting.
     * @param printVtk Flag to print VTK files.
     * @return std::unique_ptr<Strategy> Pointer to the created strategy.
     */
    std::unique_ptr<Strategy> make_strategy(const MODE &mode, unsigned int cells,
                                            const std::array<double, 2> &domainSize,
                                            const std::array<double, 2> &domainOffset, double diffusivity, double tEnd,
                                            double plotDt, bool printVtk);

} // namespace hpc::heat

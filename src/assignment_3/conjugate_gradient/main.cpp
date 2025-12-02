/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <exception>
#include <stdexcept>

#include "argparse/argparse.hpp"
#include "mpi.h"

#include "ConjugateGradient.h"
#include "MPIConjugateGradient.h"
#include "common/Logger.h"

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    argparse::ArgumentParser parser("conjugateGradient", "1.0", argparse::default_arguments::none);
    parser.add_argument("--meshwidth").help("Width of the mesh (e.g. 0.125)").scan<'g', double>();
    parser.add_argument("--maxIterations").help("Maximum number of iterations (e.g. 100)").scan<'i', size_t>();
    parser.add_argument("--epsilon").help("Convergence criteria (e.g. 1e-4)").scan<'g', double>();
    parser.add_argument("--ranks_y").help("Number of MPI ranks in Y direction (e.g. 2)").scan<'i', int>();
    parser.add_argument("--ranks_x").help("Number of MPI ranks in X direction (e.g. 2)").scan<'i', int>();
    parser.add_argument("-h", "--help").help("Shows help message and exits").flag();
    try {
        parser.parse_args(argc, argv);
        if (parser.get<bool>("help")) {
            throw std::runtime_error("");
        }
        const double meshWidth = parser.get<double>("meshwidth");
        const size_t maxIterations = parser.get<size_t>("maxIterations");
        const double epsilon = parser.get<double>("epsilon");
        const int ranks_y = parser.get<int>("ranks_y");
        const int ranks_x = parser.get<int>("ranks_x");

        double singleTime{0.0};
        if (rank == 0) {
            LOG_INFO("Selected Parameters:");
            LOG_INFO("Mesh width:     {}", meshWidth);
            LOG_INFO("Max iterations: {}", maxIterations);
            LOG_INFO("Epsilon:        {}", epsilon);

            LOG_INFO("################# ConjugateGradient ################");
            ConjugateGradient solver{meshWidth, maxIterations, epsilon};
            solver.initialize();
            singleTime = solver.run();
            LOG_INFO("################ MPI ConjugateGradient ##############");
        }

        MPIConjugateGradient solver{meshWidth, maxIterations, epsilon, ranks_y, ranks_x};
        const double mpiTime = solver.run();
        if (rank == 0) {
            LOG_INFO("################# Result ################");
            LOG_INFO("ConjugateGradient without MPI: {} seconds", singleTime);
            LOG_INFO("ConjugateGradient with MPI:    {} seconds", mpiTime);
        }
    } catch (const std::runtime_error &err) {
        if (rank == 0) {
            LOG_ERROR(err.what());
            std::cerr << parser;
        }
    }
    MPI_Finalize();
    return 0;
}

#include <benchmark/benchmark.h>
#include <Eigen/Dense>

#include <cstdint>
#include <cstddef>
#include <vector>
#include <exception>

#include "../core/vector.cuh"

// CUDA Events timer

class CudaTimer
{
private:

    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;

public:

    CudaTimer()
    {
        checkCuda(cudaEventCreate(&start_));

        try
        {
            checkCuda(cudaEventCreate(&stop_));
        }
        catch (...)
        {
            cudaEventDestroy(start_);
            throw;
        }
    }

    ~CudaTimer()
    {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    CudaTimer(const CudaTimer&) = delete;
    CudaTimer& operator=(const CudaTimer&) = delete;

    void start()
    {
        checkCuda(cudaEventRecord(start_));
    }

    double stop()
    {
        checkCuda(cudaEventRecord(stop_));
        checkCuda(cudaEventSynchronize(stop_));

        float milliseconds = 0.0f;

        checkCuda(cudaEventElapsedTime(
            &milliseconds,
            start_,
            stop_
        ));

        return milliseconds / 1000.0;
    }
};

// CPU reduction using Eigen

static void BM_CPU(benchmark::State& state)
{
    const std::size_t n =
        static_cast<std::size_t>(state.range(0));

    try
    {
        Eigen::VectorXf vector =
            Eigen::VectorXf::Ones(
                static_cast<Eigen::Index>(n)
            );

        for (auto _ : state)
        {
            benchmark::DoNotOptimize(vector.data());
            benchmark::ClobberMemory();

            const float result = vector.sum();

            benchmark::DoNotOptimize(result);
        }

        state.SetComplexityN(state.range(0));

        state.SetBytesProcessed(
            state.iterations() *
            static_cast<std::int64_t>(n) *
            sizeof(float)
        );
    }
    catch (const std::exception& error)
    {
        state.SkipWithError(error.what());
    }
}

// Common GPU benchmark

static void benchmarkGPU(
    benchmark::State& state,
    bool broadcasting
)
{
    const std::size_t n =
        static_cast<std::size_t>(state.range(0));

    try
    {
        // Check available GPU memory

        std::size_t freeMemory = 0;
        std::size_t totalMemory = 0;

        checkCuda(cudaMemGetInfo(
            &freeMemory,
            &totalMemory
        ));

        const std::size_t requiredMemory =
            n * sizeof(float) + sizeof(float);

        if (requiredMemory > freeMemory)
        {
            state.SkipWithError(
                "Not enough GPU memory"
            );

            return;
        }

        // Allocate device memory

        Vector<float> vector(n);
        Vector<float> result(1);

        // Initialize input outside measurement

        {
            std::vector<float> host(n, 1.0f);

            vector.copyFromHost(host);
        }

        const Vector<float>& input = vector;

        CudaTimer timer;

        // Warm-up

        checkCuda(cudaMemset(
            result.data(),
            0,
            sizeof(float)
        ));

        if (broadcasting)
        {
            launch_vecred_br(
                input.view(),
                result.data()
            );
        }
        else
        {
            launch_vecred_nobr(
                input.view(),
                result.data()
            );
        }

        checkCuda(cudaDeviceSynchronize());

        // Performance measurement

        for (auto _ : state)
        {
            // Reset result outside measured interval

            checkCuda(cudaMemset(
                result.data(),
                0,
                sizeof(float)
            ));

            timer.start();

            if (broadcasting)
            {
                launch_vecred_br(
                    input.view(),
                    result.data()
                );
            }
            else
            {
                launch_vecred_nobr(
                    input.view(),
                    result.data()
                );
            }

            const double seconds = timer.stop();

            state.SetIterationTime(seconds);
        }

        state.SetComplexityN(state.range(0));

        state.SetBytesProcessed(
            state.iterations() *
            static_cast<std::int64_t>(n) *
            sizeof(float)
        );
    }
    catch (const std::exception& error)
    {
        state.SkipWithError(error.what());
    }
}

// GPU reduction without broadcasting

static void BM_GPU_NoBR(benchmark::State& state)
{
    benchmarkGPU(state, false);
}

// GPU reduction with broadcasting

static void BM_GPU_BR(benchmark::State& state)
{
    benchmarkGPU(state, true);
}

// Benchmark sizes

static void VectorSizes(
    benchmark::internal::Benchmark* benchmark
)
{
    for (int k = 0; k <= 28; ++k)
    {
        const std::int64_t n =
            std::int64_t{8} << k;

        benchmark->Arg(n);
    }
}

// Register CPU benchmark

BENCHMARK(BM_CPU)
    ->Apply(VectorSizes)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond)
    ->Complexity(benchmark::oN);

// Register GPU NoBR benchmark

BENCHMARK(BM_GPU_NoBR)
    ->Apply(VectorSizes)
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond)
    ->Complexity(benchmark::oN);

// Register GPU BR benchmark

BENCHMARK(BM_GPU_BR)
    ->Apply(VectorSizes)
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond)
    ->Complexity(benchmark::oN);

// Entry point

BENCHMARK_MAIN();
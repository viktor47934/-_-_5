#include <gtest/gtest.h>
#include <Eigen/Dense>

#include <vector>
#include <random>
#include <cstddef>

#include "../core/vector.cuh"

// Comparison tolerance

constexpr float EPS = 1e-4f;

// Generate input vector

std::vector<float> generateVector(std::size_t n)
{
    std::mt19937 generator(42);

    std::uniform_real_distribution<float>
        distribution(-1.0f, 1.0f);

    std::vector<float> values(n);

    for (auto& value : values)
    {
        value = distribution(generator);
    }

    return values;
}

// Reference reduction using Eigen

float eigenSum(const std::vector<float>& values)
{
    Eigen::Map<const Eigen::VectorXf> vector(
        values.data(),
        static_cast<Eigen::Index>(values.size())
    );

    return vector.sum();
}

// Vector memory test

TEST(VectorTest, CopyHostDevice)
{
    const std::vector<float> input = {
        1.0f, 2.0f, 3.0f, 4.0f
    };

    Vector<float> vector(input.size());

    vector.copyFromHost(input);

    EXPECT_EQ(vector.size(), input.size());
    EXPECT_EQ(vector.copyToHost(), input);
}

// Reduction of known values

TEST(ReductionTest, KnownValues)
{
    const std::vector<float> input = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f
    };

    Vector<float> vector(input.size());

    vector.copyFromHost(input);

    EXPECT_NEAR(vecred_nobr(vector), 36.0f, EPS);
    EXPECT_NEAR(vecred_br(vector), 36.0f, EPS);
}

// Reduction of zero values

TEST(ReductionTest, ZeroValues)
{
    const std::vector<float> input(1037, 0.0f);

    Vector<float> vector(input.size());

    vector.copyFromHost(input);

    EXPECT_NEAR(vecred_nobr(vector), 0.0f, EPS);
    EXPECT_NEAR(vecred_br(vector), 0.0f, EPS);
}

// Reduction of negative values

TEST(ReductionTest, NegativeValues)
{
    const std::vector<float> input = {
        -1.0f, -2.0f, -3.0f, -4.0f
    };

    Vector<float> vector(input.size());

    vector.copyFromHost(input);

    EXPECT_NEAR(vecred_nobr(vector), -10.0f, EPS);
    EXPECT_NEAR(vecred_br(vector), -10.0f, EPS);
}

// Parameterized tests

class VectorReductionTest
    : public testing::TestWithParam<int>
{
};

// Reduction without broadcasting

TEST_P(VectorReductionTest, NoBRMatchesEigen)
{
    const std::size_t n = GetParam();

    const auto input = generateVector(n);

    const float expected = eigenSum(input);

    Vector<float> vector(n);

    vector.copyFromHost(input);

    const float actual = vecred_nobr(vector);

    EXPECT_NEAR(actual, expected, EPS);
}

// Reduction with broadcasting

TEST_P(VectorReductionTest, BRMatchesEigen)
{
    const std::size_t n = GetParam();

    const auto input = generateVector(n);

    const float expected = eigenSum(input);

    Vector<float> vector(n);

    vector.copyFromHost(input);

    const float actual = vecred_br(vector);

    EXPECT_NEAR(actual, expected, EPS);
}

// Test vector sizes

INSTANTIATE_TEST_SUITE_P(
    Sizes,
    VectorReductionTest,
    testing::Values(
        1,
        2,
        3,
        127,
        129,
        512,
        541,
        1037
    )
);

// Entry point

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);

    return RUN_ALL_TESTS();
}
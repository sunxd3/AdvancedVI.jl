struct RepGradSamplingTestDensity end

function LogDensityProblems.capabilities(::Type{RepGradSamplingTestDensity})
    return LogDensityProblems.LogDensityOrder{0}()
end
LogDensityProblems.dimension(::RepGradSamplingTestDensity) = 1
function LogDensityProblems.logdensity(::RepGradSamplingTestDensity, x)
    iszero(only(x)) && throw(DomainError(only(x), "the center is singular"))
    return -sum(abs2, x) / 2
end

@testset "RepGradELBO reuses draws across forward passes" begin
    ad = AD_str == "Mooncake" ? AutoMooncakeForward() : AutoForwardDiff(; chunksize=1)
    q = MeanFieldGaussian([0.0], Diagonal([0.6]))
    prob = RepGradSamplingTestDensity()
    alg = KLMinRepGradProxDescent(ad; n_samples=10)
    rng, reference_rng = Xoshiro(468), Xoshiro(468)
    previous_q = Ref(q)

    function check_step(; gradient, state, kwargs...)
        u = rand(reference_rng, Normal(), 1, 10)
        old_q = previous_q[]
        z = old_q.location .+ diag(old_q.scale) .* u
        expected_gradient = [mean(z), mean(z .* u)]
        expected_elbo = entropy(old_q) - mean(abs2, z) / 2

        @test gradient ≈ expected_gradient atol = 1e-12 rtol = 0
        @test rand(copy(rng), UInt64) == rand(copy(reference_rng), UInt64)
        previous_q[] = state.q
        return (; expected_elbo)
    end

    _, info, _ = optimize(rng, alg, 2, prob, q; callback=check_step, show_progress=false)
    @test length(info) == 2
    for step in info
        @test step.elbo ≈ step.expected_elbo atol = 1e-12 rtol = 0
    end
    @test rand(rng, UInt64) == rand(reference_rng, UInt64)
end

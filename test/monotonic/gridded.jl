using Test
using Interpolations
using ForwardDiff
using Random

@testset "Monotonic, gridded (N dimensions)" begin
    rng = MersenneTwister(42)
    # Uneven knots, as in a rectilinear grid
    x = [0.0, 0.2, 0.5, 0.6, 0.9, 1.0]
    y = [-1.0, 0.0, 0.3, 1.5, 2.0]
    z = [1.0, 2.0, 4.0, 4.5]
    increasing = [exp(xi) + 2yi + yi^3 for xi in x, yi in y]   # increasing in both dimensions
    wiggly = [sin(5xi) * cos(3yi) for xi in x, yi in y]          # neither

    # (type, can it overshoot?)
    itypes = [(LinearMonotonicInterpolation(), false),
        (FiniteDifferenceMonotonicInterpolation(), true),
        (CardinalMonotonicInterpolation(0.5), true),
        (CardinalMonotonicInterpolation(1.0), false),
        (AkimaMonotonicInterpolation(), true),
        (FritschCarlsonMonotonicInterpolation(), true),
        (FritschButlandMonotonicInterpolation(), false),
        (SteffenMonotonicInterpolation(), false)]

    for (it, overshoot) in itypes, A in (increasing, wiggly)
        itp = interpolate((x, y), A, it)
        @test itp isa Interpolations.MonotonicGriddedInterpolation
        @test size(itp) == size(A)
        @test bounds(itp) == ((0.0, 1.0), (-1.0, 2.0))
        # Values at the nodes
        @test all(itp(x[i], y[j]) ≈ A[i, j] for i in eachindex(x), j in eachindex(y))
        # On grid lines it is the 1-D interpolant of the data on the line
        for _ in 1:20
            xr, yr = rand(rng) * (x[end] - x[1]) + x[1], rand(rng) * (y[end] - y[1]) + y[1]
            j, i = rand(rng, eachindex(y)), rand(rng, eachindex(x))
            @test itp(xr, y[j]) ≈ interpolate(x, A[:, j], it)(xr)
            @test itp(x[i], yr) ≈ interpolate(y, A[i, :], it)(yr)
        end
        overshoot && continue
        if A === increasing
            # Monotonic data give an interpolant that is monotonic along every line parallel to an axis
            for _ in 1:20
                xr, yr = rand(rng) * (x[end] - x[1]) + x[1], rand(rng) * (y[end] - y[1]) + y[1]
                along_x = [itp(t, yr) for t in range(x[1], x[end], length = 200)]
                along_y = [itp(xr, t) for t in range(y[1], y[end], length = 200)]
                @test all(diff(along_x) .>= -1e-12)
                @test all(diff(along_y) .>= -1e-12)
            end
        end
        # No overshoot: within each grid cell, values lie between those at the cell's corners
        for i in 1:length(x)-1, j in 1:length(y)-1
            corners = A[i:i+1, j:j+1]
            lo, hi = extrema(corners)
            for _ in 1:10
                v = itp(x[i] + rand(rng) * (x[i+1] - x[i]), y[j] + rand(rng) * (y[j+1] - y[j]))
                @test lo - 1e-12 <= v <= hi + 1e-12
            end
        end
    end

    # With LinearMonotonicInterpolation it is multilinear interpolation
    lin = interpolate((x, y), wiggly, LinearMonotonicInterpolation())
    bilin = interpolate((x, y), wiggly, Gridded(Linear()))
    @test all(lin(xr, yr) ≈ bilin(xr, yr) for xr in range(0, 1, length = 17), yr in range(-1, 2, length = 13))

    # Three dimensions
    B = [xi + yi^2 + log(zi) for xi in x, yi in y, zi in z]
    itp3 = interpolate((x, y, z), B, FritschButlandMonotonicInterpolation())
    @test size(itp3) == size(B)
    @test all(itp3(x[i], y[j], z[k]) ≈ B[i, j, k] for i in eachindex(x), j in eachindex(y), k in eachindex(z))
    @test itp3(0.35, y[3], z[2]) ≈ interpolate(x, B[:, 3, 2], FritschButlandMonotonicInterpolation())(0.35)
    @test itp3(x[4], y[2], 3.0) ≈ interpolate(z, B[4, 2, :], FritschButlandMonotonicInterpolation())(3.0)

    # One dimension: the 1-D monotonic interpolation
    @test interpolate((x,), increasing[:, 1], SteffenMonotonicInterpolation()) ==
          interpolate(x, increasing[:, 1], SteffenMonotonicInterpolation())

    # Bounds, errors and extrapolation
    itp = interpolate((x, y), increasing, FritschButlandMonotonicInterpolation())
    @test_throws BoundsError itp(1.1, 0.0)
    @test_throws BoundsError itp(0.5, -1.5)
    @test_throws DimensionMismatch interpolate((x, y[1:4]), increasing, FritschButlandMonotonicInterpolation())
    @test_throws ArgumentError interpolate(([0.0], y), increasing[1:1, :], FritschButlandMonotonicInterpolation())
    @test extrapolate(itp, Flat())(1.5, 0.3) ≈ itp(1.0, 0.3)
    @test_throws BoundsError extrapolate(itp, Throw())(1.5, 0.3)

    # Gradient (exact, by automatic differentiation): against central differences, and for Line extrapolation
    h = 1e-6
    for (xr, yr) in ((0.37, 0.8), (0.55, -0.4), (0.95, 1.7))
        g = Interpolations.gradient(itp, xr, yr)
        @test g[1] ≈ (itp(xr + h, yr) - itp(xr - h, yr)) / 2h rtol = 1e-5
        @test g[2] ≈ (itp(xr, yr + h) - itp(xr, yr - h)) / 2h rtol = 1e-5
    end
    @test extrapolate(itp, Line())(1.1, 0.3) ≈ itp(1.0, 0.3) + 0.1 * Interpolations.gradient(itp, 1.0, 0.3)[1]

    # Printing
    @test occursin("FritschButlandMonotonicInterpolation", summary(itp))
end

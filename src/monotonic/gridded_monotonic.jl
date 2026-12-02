"""
    MonotonicGriddedInterpolation

Monotonic interpolation of an `N`-dimensional array on a rectilinear grid (knot vectors with even or uneven
spacing), constructed by `interpolate(knots::NTuple{N,AbstractVector}, A, it::MonotonicInterpolationType)`.

It is the tensor product of the 1-D monotonic interpolation `it`: a value is interpolated along dimension 1
at every grid line, then along dimension 2 through those values, and so on. Along every grid line the result
is the 1-D monotonic interpolant of the data on that line, so it does not overshoot along any dimension
where `it` does not (for example `FritschButlandMonotonicInterpolation`, the interpolant of MATLAB's and
SciPy's `pchip`). This is the same construction as SciPy's `RegularGridInterpolator(method="pchip")`.

The 1-D interpolants along dimension 1 are computed once, when the interpolation is constructed. Those along
the other dimensions depend on the point, and are computed at each evaluation.
"""
struct MonotonicGriddedInterpolation{T,N,TEl,TInterpolationType<:MonotonicInterpolationType,
    TKnots<:NTuple{N,AbstractVector{<:Number}},TA<:AbstractArray{TEl,N},TAlong<:AbstractArray} <:
       AbstractInterpolation{T,N,DimSpec{TInterpolationType}}

    it::TInterpolationType
    knots::TKnots
    A::TA
    along_first::TAlong # 1-D interpolants along dimension 1, one for each index of dimensions 2:N
end

function Base.:(==)(o1::MonotonicGriddedInterpolation, o2::MonotonicGriddedInterpolation)
    o1.it == o2.it && o1.knots == o2.knots && o1.A == o2.A
end

size(itp::MonotonicGriddedInterpolation) = map(length, itp.knots)
axes(itp::MonotonicGriddedInterpolation) = map(k -> axes(k, 1), itp.knots)
itpflag(itp::MonotonicGriddedInterpolation) = itp.it
coefficients(itp::MonotonicGriddedInterpolation) = itp.A
lbounds(itp::MonotonicGriddedInterpolation) = map(first, itp.knots)
ubounds(itp::MonotonicGriddedInterpolation) = map(last, itp.knots)

"""
    interpolate(knots::NTuple{N,AbstractVector}, A::AbstractArray{T,N}, it::MonotonicInterpolationType)

Monotonic interpolation of `A` on the rectilinear grid `knots` (one increasing knot vector per dimension), as a
[`MonotonicGriddedInterpolation`](@ref). With `N == 1` this is `interpolate(knots[1], A, it)`.

```jldoctest
julia> x, y = [0.0, 0.5, 2.0], [0.0, 1.0, 1.5, 4.0];

julia> A = [xi + yi^2 for xi in x, yi in y];

julia> itp = interpolate((x, y), A, FritschButlandMonotonicInterpolation());

julia> itp(0.5, 1.5) == A[2, 3]
true
```
"""
function interpolate(
        knots::NTuple{N,AbstractVector{<:Number}}, A::AbstractArray{TEl,N}, it::MonotonicInterpolationType
    ) where {N,TEl}

    for d in 1:N
        axes(knots[d], 1) == axes(A, d) ||
            throw(DimensionMismatch("knot vector $d must have the same axes as dimension $d of the array"))
        length(knots[d]) ≥ 2 || throw(ArgumentError("knot vector $d must have at least two knots"))
    end
    tails = CartesianIndices(Base.tail(axes(A)))
    along_first = map(I -> interpolate(knots[1], A[:, Tuple(I)...], it), tails)
    T = eltype(first(along_first))
    MonotonicGriddedInterpolation{T,N,TEl,typeof(it),typeof(knots),typeof(A),typeof(along_first)}(
        it, knots, A, along_first)
end

interpolate(knots::Tuple{AbstractVector{<:Number}}, A::AbstractArray{TEl,1}, it::MonotonicInterpolationType) where {TEl} =
    interpolate(knots[1], A, it)

function (itp::MonotonicGriddedInterpolation{T,N})(x::Vararg{Number,N}) where {T,N}
    @boundscheck (checkbounds(Bool, itp, just_dual_value.(x)...) || Base.throw_boundserror(itp, x))
    values = map(interpolant -> interpolant(x[1]), itp.along_first)
    return monotonic_along_remaining(itp.it, Base.tail(itp.knots), values, Base.tail(x))
end

# Interpolate `values` (whose dimensions are those of `knots`) along its first dimension at x[1], then the next.
function monotonic_along_remaining(it, knots::Tuple, values::AbstractVector, x::Tuple)
    return interpolate(knots[1], values, it)(x[1])
end
function monotonic_along_remaining(it, knots::Tuple, values::AbstractArray, x::Tuple)
    tails = CartesianIndices(Base.tail(axes(values)))
    reduced = map(I -> interpolate(knots[1], values[:, Tuple(I)...], it)(x[1]), tails)
    return monotonic_along_remaining(it, Base.tail(knots), reduced, Base.tail(x))
end

# The derivative along a dimension passes through the slopes of the 1-D interpolants along the later dimensions,
# which depend (nonlinearly, for most monotonic types) on the interpolated values. It is computed exactly by
# automatic differentiation, in the ForwardDiff extension.
gradient(itp::MonotonicGriddedInterpolation{T,N}, x::Vararg{Number,N}) where {T,N} =
    monotonic_gridded_gradient(itp, x)
monotonic_gridded_gradient(itp, x) =
    error("gradient of a MonotonicGriddedInterpolation (also needed by extrapolate outside the grid) " *
          "requires ForwardDiff: run `using ForwardDiff`")

module FastNormForwardDiffExt

import FastNorm, ForwardDiff
using ForwardDiff: Dual, Partials, value, partials

# Analytic partials for `norm1!!` and `mean0norm1!!` on vectors of `ForwardDiff.Dual`.
# With values vᵢ, partials dᵢ, mean m (zero for `norm1!!`) and normalization factor n, the output is
# x̂ᵢ = (vᵢ - m) n, with partials ∂x̂ᵢ = n (cᵢ - x̂ᵢ (x̂ · c)), where cᵢ = dᵢ - d̄ for `mean0norm1!!` and
# cᵢ = dᵢ for `norm1!!`. Since x̂ · c = n (Σ vᵢ dᵢ - m Σ dᵢ), one pass over the input gives every
# coefficient, and a second pass writes the output. When the norm is floored the partials are zero.

@inline function _coefficients(vec::AbstractVector{Dual{Tag, T, K}}, minsqnorm::Real, ::Val{center}) where {Tag, T, K, center}
    x = zero(T)
    xx = zero(T)
    dsum = zero(Partials{K, T})
    vdsum = zero(Partials{K, T})
    # No @simd: on Julia 1.13.4 (LLVM 20) it crashes LLVM ("Cannot select") for Float32 duals with K = 1,
    # on CPUs with complex-number instructions (all Apple M chips): the ComplexDeinterleaving pass rewrites
    # the float reductions as integer ones (llvm/llvm-project#182605, JuliaLang/julia#61092; fixed in
    # LLVM 21). Restore @simd (about 2-10 % faster) once the oldest supported Julia ships LLVM 21 or later.
    @inbounds for i in eachindex(vec)
        v = value(vec[i])
        d = partials(vec[i])
        x += v
        xx += v * v
        dsum += d
        vdsum += v * d
    end
    # The floors are those of `vecmeannorm` (for `mean0norm1!!`) and `norm1!!` on floats
    if center
        N = length(vec)
        m = x / N
        sqn = xx - m * x
        sqfloor = max(T(minsqnorm), N * eps(T) * xx)
        dmean = dsum / N
    else
        m = zero(T)
        sqn = xx
        sqfloor = T(minsqnorm)
        dmean = dsum
    end
    n = @fastmath T(1) / sqrt(max(sqn, sqfloor))
    s = (vdsum - m * dsum) * n
    return (m, n, dmean, s, !(sqn > sqfloor))
end

@inline function _normalized(di::Dual{Tag, T, K}, (m, n, dmean, s, floored), ::Val{center}) where {Tag, T, K, center}
    xh = (value(di) - m) * n
    c = center ? partials(di) - dmean : partials(di)
    return Dual{Tag}(xh, floored ? zero(Partials{K, T}) : (c - xh * s) * n)
end

function _normalize!!(vec::V, minsqnorm::Real, center::Val) where {V<:AbstractVector{<:Dual}}
    coeffs = _coefficients(vec, minsqnorm, center)
    if FastNorm._ismutable(V)
        @inbounds @simd for i in eachindex(vec)
            vec[i] = _normalized(vec[i], coeffs, center)
        end
        return vec
    end
    return map(di -> _normalized(di, coeffs, center), vec)
end

FastNorm.norm1!!(vec::AbstractVector{<:Dual}, minsqnorm::Real) = _normalize!!(vec, minsqnorm, Val(false))
@inline FastNorm.norm1!!(vec::AbstractVector{Dual{Tag, T, K}}; minsqnorm::Real=floatmin(T)) where {Tag, T, K} = _normalize!!(vec, minsqnorm, Val(false))

FastNorm.mean0norm1!!(vec::AbstractVector{<:Dual}, minsqnorm::Real) = _normalize!!(vec, minsqnorm, Val(true))
@inline FastNorm.mean0norm1!!(vec::AbstractVector{Dual{Tag, T, K}}; minsqnorm::Real=floatmin(T)) where {Tag, T, K} = _normalize!!(vec, minsqnorm, Val(true))

end # module FastNormForwardDiffExt

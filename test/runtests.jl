using Aqua, FastNorm, ForwardDiff, LinearAlgebra, StaticArrays, Test
using ForwardDiff: Dual, Partials, value, partials

@testset "FastNorm.jl" begin

    @testset "Aqua" begin
        Aqua.test_all(FastNorm)
    end

    @testset "sqnorm" begin
        # Scalars
        @test sqnorm(-3.0) == 9.0
        @test sqnorm(-3.0f0) == 9.0f0
        @test sqnorm(4) == 16
        @test sqnorm(0.0) == 0.0
        @test sqnorm(0.0f0) == 0.0f0

        # Complex: |x|^2, not x*x
        @test sqnorm(1im) == 1
        @test sqnorm(3.0 + 4.0im) == 25.0
        @test sqnorm([1.0im, 3.0 + 4.0im]) == 26.0
        @test fast_norm([3.0 + 4.0im]) == 5.0
        @test sqnorm(SVector(3.0 + 4.0im, 1.0im)) == 26.0

        # Matrices and higher-dimensional arrays
        M = randn(7, 9)
        @test sqnorm(M) ≈ sum(abs2, M)
        @test sqnorm(view(M, 2:5, 3:8)) ≈ sum(abs2, view(M, 2:5, 3:8))
        @test sqnorm(randn(Float32, 3, 4, 5)) isa Float32
        @test fast_norm(M) ≈ norm(M)
        @test sqnorm(randn(ComplexF64, 4, 4)) isa Float64
        @test sqnorm(reshape(1:12, 3, 4)) == sum(abs2, 1:12)

        # More array cases: empty, integer, non-dense N-d, Float32 type preserved, 1-D dense
        @test sqnorm(zeros(0, 3)) == 0.0
        @test sqnorm([1 2; 3 4]) == 30
        A3 = randn(Float32, 4, 5, 6)
        @test sqnorm(A3) ≈ sum(abs2, A3)
        @test sqnorm(view(A3, 2:3, :, 1:2:5)) ≈ sum(abs2, view(A3, 2:3, :, 1:2:5))
        @test sqnorm(view(A3, 2:3, :, 1:2:5)) isa Float32
        v1 = randn(37)
        @test sqnorm(v1) ≈ sum(abs2, v1)
        @test sqnorm(reshape(v1, 37, 1)) ≈ sum(abs2, v1)
        @test fast_norm(A3) ≈ norm(vec(A3))

        # Float64 Vectors
        a64 = randn(1001)
        @test sqnorm(a64) ≈ dot(a64, a64)
        @test sqnorm(view(a64, 1:500)) ≈ dot(view(a64, 1:500), view(a64, 1:500))
        @test sqnorm(Float64[]) == 0.0
        @test sqnorm(SVector(3.0, 4.0)) == 25.0

        # Float32 Vectors
        a32 = randn(Float32, 1001)
        @test sqnorm(a32) ≈ dot(a32, a32)
        @test sqnorm(view(a32, 1:500)) ≈ dot(view(a32, 1:500), view(a32, 1:500))
        @test sqnorm(Float32[]) == 0.0f0
        @test sqnorm(SVector(3.0f0, 4.0f0)) == 25.0f0

        # A dense Vector allocates nothing (an `invoke` here allocated its signature's type on each call on Julia 1.14)
        allocs_sqnorm(x) = (sqnorm(x); @allocated sqnorm(x))
        @test allocs_sqnorm(a64) == 0
        @test allocs_sqnorm(a32) == 0
    end

    @testset "fast_norm" begin
        # Float64
        a64 = randn(1001)
        @test fast_norm(a64) ≈ norm(a64)
        @test fast_norm(view(a64, 1:500)) ≈ norm(view(a64, 1:500))
        @test fast_norm(Float64[]) == 0.0
        @test fast_norm(SVector(3.0, 4.0)) == 5.0

        # Float32
        a32 = randn(Float32, 1001)
        @test fast_norm(a32) ≈ norm(a32)
        @test fast_norm(view(a32, 1:500)) ≈ norm(view(a32, 1:500))
        @test fast_norm(Float32[]) == 0.0f0
        @test fast_norm(SVector(3.0f0, 4.0f0)) == 5.0f0
    end

    @testset "norm1!!" begin
        for T in (Float64, Float32)
            tol = T == Float64 ? 1e-11 : 1e-4

            # Mutable dense vectors (lengths 16, 1024)
            for n in (16, 1024)
                A = randn(T, n)
                expected = A ./ norm(A)

                # In-place verification
                A_copy = copy(A)
                res = norm1!!(A_copy)
                @test res === A_copy  # Mutated in-place
                @test isapprox(res, expected, atol=tol, rtol=tol)
                @test isapprox(norm(res), one(T), atol=tol)
            end

            # SubArray (view into mutable array)
            parent_arr = randn(T, 64)
            v_view = view(parent_arr, 1:32)
            expected_view = v_view ./ norm(v_view)
            norm1!!(v_view)
            @test isapprox(v_view, expected_view, atol=tol, rtol=tol)
            @test isapprox(norm(v_view), one(T), atol=tol)

            # Static vectors (immutable SVector)
            s_data = randn(T, 16)
            B = SVector{16, T}(s_data)
            expected_s = SVector{16, T}(s_data ./ norm(s_data))
            B_norm = norm1!!(B)
            @test B_norm isa SVector{16, T}
            @test isapprox(B_norm, expected_s, atol=tol, rtol=tol)
            @test isapprox(norm(B_norm), one(T), atol=tol)

            # Zero vector: tests default floatmin(T) clamping prevents NaN/Inf
            z = zeros(T, 16)
            z_norm = norm1!!(copy(z))
            @test all(z_norm .== zero(T))
            @test !any(isnan, z_norm)

            # Custom minsqnorm keyword and positional arguments
            c = randn(T, 16)
            c_kw = norm1!!(copy(c); minsqnorm=1e-6)
            c_pos = norm1!!(copy(c), 1e-6)
            @test isapprox(c_kw, c_pos, atol=tol)
            @test isapprox(norm(c_kw), one(T), atol=tol)

            # Immutable AbstractVector (non-StaticVector)
            r = T(1):T(1):T(16)
            expected_r = r ./ norm(r)
            res_r = norm1!!(r)
            @test isapprox(res_r, expected_r, atol=tol, rtol=tol)
            @test isapprox(norm(res_r), one(T), atol=tol)
            res_r_kw = norm1!!(r; minsqnorm=1e-6)
            res_r_pos = norm1!!(r, 1e-6)
            @test isapprox(res_r_kw, res_r_pos, atol=tol)

            lr = LinRange(T(1), T(10), 16)
            expected_lr = lr ./ norm(lr)
            res_lr = norm1!!(lr)
            @test isapprox(res_lr, expected_lr, atol=tol, rtol=tol)
            @test isapprox(norm(res_lr), one(T), atol=tol)

            # SubArray of immutable vector
            v_imm = view(r, 1:8)
            expected_v_imm = v_imm ./ norm(v_imm)
            res_v_imm = norm1!!(v_imm)
            @test isapprox(res_v_imm, expected_v_imm, atol=tol, rtol=tol)
            @test isapprox(norm(res_v_imm), one(T), atol=tol)

            v_lr = view(lr, 1:8)
            expected_v_lr = v_lr ./ norm(v_lr)
            res_v_lr = norm1!!(v_lr)
            @test isapprox(res_v_lr, expected_v_lr, atol=tol, rtol=tol)
            @test isapprox(norm(res_v_lr), one(T), atol=tol)

            # Zero immutable vector
            z_imm = LinRange(zero(T), zero(T), 16)
            z_imm_norm = norm1!!(z_imm)
            @test all(z_imm_norm .== zero(T))
            @test !any(isnan, z_imm_norm)
        end
    end

    @testset "vecmeannorm" begin
        # Helper to compute reference (mean, norm)
        function ref_vecmeannorm(vec::AbstractVector{T}, minsqnorm=floatmin(T)) where T
            m = sum(vec) / length(vec)
            sq_diff = sum((v - m)^2 for v in vec)
            n = T(1) / sqrt(max(sq_diff, T(minsqnorm)))
            return (m, n)
        end

        for T in (Float64, Float32)
            tol = T == Float64 ? 1e-11 : 1e-4

            # Various sizes
            for n in (16, 128, 1024)
                v = randn(T, n)
                m, inv_norm = vecmeannorm(v)
                ref_m, ref_inv_norm = ref_vecmeannorm(v)
                @test m isa T
                @test inv_norm isa T
                @test isapprox(m, ref_m, atol=tol, rtol=tol)
                @test isapprox(inv_norm, ref_inv_norm, atol=tol, rtol=tol)

                # SubArray view
                v_sub = view(v, 1:(n ÷ 2))
                m_sub, inv_norm_sub = vecmeannorm(v_sub)
                ref_m_sub, ref_inv_norm_sub = ref_vecmeannorm(v_sub)
                @test isapprox(m_sub, ref_m_sub, atol=tol, rtol=tol)
                @test isapprox(inv_norm_sub, ref_inv_norm_sub, atol=tol, rtol=tol)
            end

            # StaticArrays
            s = SVector{16, T}(randn(T, 16))
            m_s, inv_norm_s = vecmeannorm(s)
            ref_m_s, ref_inv_norm_s = ref_vecmeannorm(s)
            @test m_s isa T
            @test inv_norm_s isa T
            @test isapprox(m_s, ref_m_s, atol=tol, rtol=tol)
            @test isapprox(inv_norm_s, ref_inv_norm_s, atol=tol, rtol=tol)

            # Constant vector: tests minsqnorm clamping prevents NaN/Inf
            c = fill(T(5.0), 32)
            # Default minsqnorm = floatmin(T)
            m_c_def, inv_norm_c_def = vecmeannorm(c)
            @test m_c_def ≈ T(5.0)
            @test !isnan(inv_norm_c_def) && !isinf(inv_norm_c_def)

            # Custom positional minsqnorm (above the relative rounding-noise floor)
            m_c, inv_norm_c = vecmeannorm(c, T(1e-2))
            @test m_c ≈ T(5.0)
            @test inv_norm_c ≈ T(1) / sqrt(T(1e-2))
            @test !isnan(inv_norm_c) && !isinf(inv_norm_c)

            # minsqnorm as keyword argument
            m_kw, inv_norm_kw = vecmeannorm(c; minsqnorm=1e-1)
            @test inv_norm_kw ≈ T(1) / sqrt(T(1e-1))
        end
    end

    @testset "low-contrast inputs" begin
        for T in (Float64, Float32)
            for (val, n) in ((T(0.1), 1000), (T(123.456), 100))
                c = fill(val, n)
                @test maximum(abs, mean0norm1!!(copy(c))) < sqrt(eps(T))
                @test all(isfinite, mean0norm1!!(c))
                @test maximum(abs, mean0norm1!!(SVector{16, T}(fill(val, 16)))) < sqrt(eps(T))
            end
            # Near-constant: result must not blow up (norm stays O(1), not ~1e150)
            v = T(200) .+ T(1e-3) .* randn(T, 256)
            @test norm(mean0norm1!!(copy(v))) <= T(1.01)
            # Well-conditioned input still normalized exactly
            w = T(5) .+ randn(T, 256)
            @test isapprox(norm(mean0norm1!!(copy(w))), one(T), atol=sqrt(eps(T)))
        end
    end

    @testset "mean0norm1!!" begin
        # Reference normalization (2-pass)
        function ref_normalize(vec)
            centered = vec .- (sum(vec) / length(vec))
            return centered ./ sqrt(dot(centered, centered))
        end

        for T in (Float64, Float32)
            tol = T == Float64 ? 1e-11 : 1e-4

            # Mutable dense vectors (lengths 16, 1024)
            for n in (16, 1024)
                A = randn(T, n)
                expected = ref_normalize(A)

                # In-place verification
                A_copy = copy(A)
                res = mean0norm1!!(A_copy)
                @test res === A_copy  # Mutated in-place
                @test isapprox(res, expected, atol=tol, rtol=tol)
                @test isapprox(sum(res), zero(T), atol=n * eps(T) * 100)
                @test isapprox(norm(res), one(T), atol=tol)
            end

            # SubArray (view into mutable array)
            parent_arr = randn(T, 64)
            v_view = view(parent_arr, 1:32)
            expected_view = ref_normalize(v_view)
            mean0norm1!!(v_view)
            @test isapprox(v_view, expected_view, atol=tol, rtol=tol)

            # Static vectors (immutable SVector)
            s_data = randn(T, 16)
            B = SVector{16, T}(s_data)
            expected_s = SVector{16, T}(ref_normalize(s_data))
            B_norm = mean0norm1!!(B)
            @test B_norm isa SVector{16, T}
            @test isapprox(B_norm, expected_s, atol=tol, rtol=tol)
            @test isapprox(sum(B_norm), zero(T), atol=16 * eps(T) * 100)
            @test isapprox(norm(B_norm), one(T), atol=tol)

            # Constant vector with default minsqnorm = floatmin(T)
            c = fill(T(7.0), 16)
            c_norm_def = mean0norm1!!(copy(c))
            @test all(isapprox.(c_norm_def, zero(T), atol=tol))
            @test !any(isnan, c_norm_def)

            # Constant vector with custom keyword minsqnorm
            c_norm = mean0norm1!!(copy(c); minsqnorm=1e-8)
            @test all(isapprox.(c_norm, zero(T), atol=tol))
            @test !any(isnan, c_norm)

            # Positional minsqnorm
            c_norm_pos = mean0norm1!!(copy(c), 1e-8)
            @test all(isapprox.(c_norm_pos, zero(T), atol=tol))

            # Immutable AbstractVector (non-StaticVector)
            r = T(1):T(1):T(16)
            expected_r = ref_normalize(r)
            res_r = mean0norm1!!(r)
            @test isapprox(res_r, expected_r, atol=tol, rtol=tol)
            @test isapprox(sum(res_r), zero(T), atol=16 * eps(T) * 100)
            @test isapprox(norm(res_r), one(T), atol=tol)

            lr = LinRange(T(1), T(10), 16)
            expected_lr = ref_normalize(lr)
            res_lr = mean0norm1!!(lr)
            @test isapprox(res_lr, expected_lr, atol=tol, rtol=tol)
            @test isapprox(sum(res_lr), zero(T), atol=16 * eps(T) * 100)
            @test isapprox(norm(res_lr), one(T), atol=tol)

            # SubArray of immutable vector
            v_imm = view(r, 1:8)
            expected_v_imm = ref_normalize(v_imm)
            res_v_imm = mean0norm1!!(v_imm)
            @test isapprox(res_v_imm, expected_v_imm, atol=tol, rtol=tol)
            @test isapprox(sum(res_v_imm), zero(T), atol=8 * eps(T) * 100)
            @test isapprox(norm(res_v_imm), one(T), atol=tol)

            v_lr = view(lr, 1:8)
            expected_v_lr = ref_normalize(v_lr)
            res_v_lr = mean0norm1!!(v_lr)
            @test isapprox(res_v_lr, expected_v_lr, atol=tol, rtol=tol)
            @test isapprox(sum(res_v_lr), zero(T), atol=8 * eps(T) * 100)
            @test isapprox(norm(res_v_lr), one(T), atol=tol)

            # Constant immutable vector
            c_imm = LinRange(T(7.0), T(7.0), 16)
            c_imm_norm = mean0norm1!!(c_imm)
            @test all(isapprox.(c_imm_norm, zero(T), atol=tol))
            @test !any(isnan, c_imm_norm)

            c_imm_kw = mean0norm1!!(c_imm; minsqnorm=1e-8)
            @test all(isapprox.(c_imm_kw, zero(T), atol=tol))
            c_imm_pos = mean0norm1!!(c_imm, 1e-8)
            @test all(isapprox.(c_imm_pos, zero(T), atol=tol))
        end
    end

    @testset "mutation through wrapper types" begin
        for T in (Float64, Float32)
            base = randn(T, 16)
            expected = base ./ norm(base)
            c = base .- sum(base) / 16
            expected_m = c ./ norm(c)

            # Immutable wrappers around mutable memory must be normalized in place
            for wrap in (v -> reshape(v, 2, 8) |> x -> reshape(x, 16),
                         v -> SizedVector{16}(v),
                         v -> view(reshape(v, 16), 1:16),
                         v -> reshape(view(v, 1:16), 16))
                a = copy(base); w = wrap(a)
                @test FastNorm._ismutable(typeof(w))
                norm1!!(w)
                @test isapprox(a, expected, atol=1e-5)
                a = copy(base); w = wrap(a)
                mean0norm1!!(w)
                @test isapprox(a, expected_m, atol=1e-5)
            end

            # 1-D PermutedDimsArray writes through to its parent
            a = copy(base); w = PermutedDimsArray(a, (1,))
            @test FastNorm._ismutable(typeof(w))
            norm1!!(w)
            @test isapprox(a, expected, atol=1e-5)

            # Immutable-parent wrappers: input untouched, new normalized array returned
            sv = SVector{16, T}(base)
            vw = view(sv, 1:16)
            r1 = norm1!!(vw)
            @test r1 !== vw && isapprox(r1, expected, atol=1e-5)
            @test vw == sv
            r2 = mean0norm1!!(vw)
            @test isapprox(r2, expected_m, atol=1e-5)
            @test vw == sv

            # Wrappers around immutable parents are still treated as immutable
            r = T(1):T(1):T(16)
            @test !FastNorm._ismutable(typeof(reshape(r, 16)))
            @test !FastNorm._ismutable(typeof(view(r, 1:4)))
        end
    end

    @testset "empty input" begin
        for T in (Float64, Float32)
            @test vecmeannorm(T[]) === (zero(T), one(T))
            @test vecmeannorm(SVector{0, T}()) === (zero(T), one(T))
            @test isempty(mean0norm1!!(T[]))
            @test isempty(norm1!!(T[]))
            @test isempty(mean0norm1!!(SVector{0, T}()))
        end
    end

    @testset "vecmeannorm noise floor" begin
        for T in (Float64, Float32)
            for (val, n) in ((T(0.1), 1000), (T(123.456), 100), (T(7), 16))
                for c in (fill(val, n), SVector{16, T}(fill(val, 16)))
                    len = length(c)
                    floor_inv = 1 / sqrt(len * eps(T) * sum(abs2, c))
                    m, inv_norm = vecmeannorm(c)
                    @test m ≈ val
                    @test isfinite(inv_norm)
                    # never exceeds the noise-floor bound, so normalized output stays tiny
                    @test 0 < inv_norm <= floor_inv * T(1.001)
                end
            end
            # Well above the floor, the result matches a two-pass reference
            w = T(5) .+ randn(T, 512)
            ref = 1 / sqrt(sum(abs2, w .- sum(w) / length(w)))
            @test vecmeannorm(w)[2] ≈ ref rtol = 100 * sqrt(eps(T))
            # A user minsqnorm above the floor still wins
            @test vecmeannorm(fill(T(3), 64), T(0.25))[2] ≈ T(2)
            # Mean is still accurate for low-contrast data
            @test vecmeannorm(T(200) .+ T(1e-3) .* randn(T, 256))[1] ≈ T(200) rtol = 1e-4
        end
    end

    @testset "overflow / underflow behaviour (documented safe range)" begin
        big = [1e200, 2e200, 3e200]
        @test sqnorm(big) == Inf
        @test all(iszero, norm1!!(copy(big)))
        @test vecmeannorm(big)[2] == 0.0
        @test all(iszero, mean0norm1!!(copy(big)))
        @test all(iszero, norm1!!(SVector{3}(big)))
        @test sqnorm(Float32[1e20, 1e20]) == Inf32

        tiny = [1e-200, 2e-200]
        @test sqnorm(tiny) == 0.0
        # sqnorm underflows, is clamped to minsqnorm, and the output is ~0 rather than unit norm
        @test norm(norm1!!(copy(tiny))) < 1e-40

        # Inside the documented range everything is accurate
        edge = [1e150, 2e150, 3e150]
        @test norm(norm1!!(copy(edge))) ≈ 1.0
        @test norm(mean0norm1!!(copy(edge))) ≈ 1.0
        edge32 = Float32[1e18, 2e18, 3e18]
        @test norm(norm1!!(copy(edge32))) ≈ 1.0f0
    end

    @testset "ForwardDiff dual inputs" begin
        # Plain references, differentiated by ForwardDiff's own arithmetic: the Jacobian oracle
        ref_mean0norm1(v) = (w = v .- sum(v) / length(v); w .* (1 / sqrt(sum(abs2, w))))
        ref_norm1(v) = v .* (1 / sqrt(sum(abs2, v)))
        allocs(f, x, m) = (f(x, m); @allocated f(x, m))
        # Containers to test, each built from a Vector (of floats or duals) of length N
        wrap_static(N) = (v -> SVector{N}(v), v -> MVector{N}(v))
        wrap_dynamic = (v -> copy(v), v -> view([zero(eltype(v)); v; zero(eltype(v))], 2:length(v)+1))

        for T in (Float64, Float32), (f, ref) in ((mean0norm1!!, ref_mean0norm1), (norm1!!, ref_norm1))
            for N in (1, 2, 16, 36, 2304), K in (1, 2, 8)
                wraps = N == 2304 ? wrap_dynamic : (wrap_static(N)..., wrap_dynamic...)
                M = randn(T, N, K)
                # Spread over [2 + 2 / N, 4.25], with no two values close when N = 2, so the float function and
                # the Float32 oracle are accurate; low contrast is tested below
                c = T(2) .+ T(2) .* (1:N) ./ N .+ rand(T, N) ./ 4
                p = zeros(T, K)   # differentiate at c itself
                for wrap in wraps
                    g(q) = collect(f(wrap(c .+ M * q)))
                    if f === mean0norm1!! && N == 1
                        # A single value has zero variance: always floored, zero value and partials
                        @test all(iszero, g(p))
                        @test all(iszero, ForwardDiff.jacobian(g, p))
                        continue
                    end
                    # Values match the float function on the duals' values (to the accuracy of the one-pass
                    # variance, which the two compute in different orders)
                    d = wrap([Dual{:fd1}(c[i], Partials(ntuple(k -> M[i, k], K))) for i in 1:N])
                    @test value.(collect(f(copy(d)))) ≈ collect(f(wrap(c))) rtol = sqrt(eps(T))
                    # The Jacobian matches the oracle's (atol: for mean0norm1!! at N = 2 and norm1!! at N = 1
                    # the output is constant, so both Jacobians are rounding noise about zero)
                    @test ForwardDiff.jacobian(g, p) ≈ ForwardDiff.jacobian(q -> ref(c .+ M * q), p) rtol = sqrt(eps(T)) atol = sqrt(eps(T))
                end
            end

            for N in (2, 16, 36)
                # The in-place forms return the same object; the immutable form leaves its argument unchanged
                d = [Dual{:fd1}(T(3) + randn(T), Partials((randn(T), randn(T)))) for _ in 1:N]
                s = SVector{N}(d)
                @test f(s, floatmin(T)) isa SVector{N}
                @test s == SVector{N}(d)
                m = MVector{N}(d)
                @test f(m, floatmin(T)) === m
                w = copy(d)
                @test f(w, floatmin(T)) === w
                @test w ≈ f(SVector{N}(d), floatmin(T))
                parent = [zero(eltype(d)); d]
                vw = view(parent, 2:N+1)
                @test f(vw, floatmin(T)) === vw
                @test parent[2:end] == w
                # The keyword form equals the positional form, at the default floor and another
                @test f(copy(d)) == f(copy(d), floatmin(T))
                @test f(copy(d); minsqnorm=T(1e6)) == f(copy(d), T(1e6))
                # No allocation after warm-up, for the static and the in-place dynamic forms
                @test allocs(f, s, floatmin(T)) == 0
                @test allocs(f, w, floatmin(T)) == 0

                # Floored norms give zero partials, with no NaN: a constant vector (constant partials too),
                # a vector below the floor, and a floor raised by minsqnorm
                cst = fill(Dual{:fd1}(T(3), Partials((T(1), T(-2)))), N)
                if f === mean0norm1!!
                    r = f(copy(cst))
                    @test all(x -> iszero(value(x)) && all(iszero, partials(x)), r)
                end
                scale = sqrt(floatmin(T)) / 16   # squared norm about N / 28 times floatmin, below the floor used
                tiny = [Dual{:fd1}(value(x) * scale, partials(x) * scale) for x in d]
                for r in (f(tiny, floatmin(T) * 1024), f(SVector{N}(tiny), floatmin(T) * 1024), f(copy(d), T(1e6)))
                    @test all(x -> isfinite(value(x)) && all(iszero, partials(x)), r)
                end
                @test value.(f(copy(d), T(1e6))) ≈ f(value.(d), T(1e6)) rtol = 10 * eps(T)
            end

            # Low contrast (spread small against the mean, above the noise floor). The one-pass variance's
            # relative error grows with κ = Σvᵢ² / Σ(vᵢ - m)² (κ = 1 for norm1!!), and the partials scale it
            # by the Jacobian's size, about n ‖M‖ (n = 1 / spread), so the tolerances do too.
            # N = 2 is a case CI found: its exact Jacobian is zero, and κ is about 2.6e6 in Float32.
            for c in (T[2.3573647, 2.360295], T(3) .+ T(1e-2) .* randn(T, 16))
                N = length(c)
                M = randn(T, N, 2)
                J = ForwardDiff.jacobian(q -> collect(f(c .+ M * q)), zeros(T, 2))
                R = Float64.(ForwardDiff.jacobian(q -> ref(big.(c) .+ M * q), zeros(BigFloat, 2)))
                center = f === mean0norm1!! ? sum(Float64, c) / N : 0.0
                spread = norm(c .- center)
                κ = sum(abs2, Float64.(c)) / spread^2
                @test J ≈ R atol = 100 * eps(T) * κ * norm(M) / spread
                # and the values match the float function's
                d = [Dual{:fd1}(c[i], Partials((M[i, 1], M[i, 2]))) for i in 1:N]
                @test value.(f(d)) ≈ f(copy(c)) rtol = 10 * eps(T) * κ
            end

            # Empty input
            @test isempty(f(Dual{:fd1, T, 2}[]))
            @test f(SVector{0, Dual{:fd1, T, 2}}()) isa SVector{0}
        end
    end

    @testset "integer input" begin
        @test sqnorm([1, 2, 3]) == 14
        @test fast_norm([3, 4]) == 5.0
        # Normalizing functions are float-only: a clear MethodError, not an InexactError
        @test_throws MethodError norm1!!([1, 2, 3])
        @test_throws MethodError vecmeannorm([1, 2, 3])
        @test_throws MethodError mean0norm1!!([1, 2, 3])
    end

    @testset "StaticVector up to length 32" begin
        for len in (2, 3, 4, 8, 16, 32)
            s = SVector{len, Float64}(randn(len)...)
            m = MVector{len, Float64}(s)

            # sqnorm & fast_norm
            @test sqnorm(s) ≈ dot(s, s)
            @test sqnorm(m) ≈ dot(m, m)
            @test fast_norm(s) ≈ norm(s)
            @test fast_norm(m) ≈ norm(m)

            # norm1!!
            s_n = norm1!!(s)
            @test s_n isa SVector{len, Float64}
            @test norm(s_n) ≈ 1.0
            @test isapprox(norm1!!(s, 1e-6), norm1!!(s; minsqnorm=1e-6), atol=1e-11)
            m_n = norm1!!(m)
            @test m_n === m
            @test norm(m) ≈ 1.0
            m_copy = copy(m)
            @test isapprox(norm1!!(m_copy, 1e-6), norm1!!(copy(m); minsqnorm=1e-6), atol=1e-11)

            # vecmeannorm
            m_s, n_s = vecmeannorm(s)
            @test m_s ≈ sum(s) / len
            @test n_s ≈ 1.0 / norm(s .- m_s)
            @test isapprox(vecmeannorm(s, 1e-6)[2], vecmeannorm(s; minsqnorm=1e-6)[2], atol=1e-11)

            # mean0norm1!!
            s_m0 = mean0norm1!!(s)
            @test s_m0 isa SVector{len, Float64}
            @test isapprox(sum(s_m0), 0.0, atol=1e-10)
            @test norm(s_m0) ≈ 1.0
            @test isapprox(mean0norm1!!(s, 1e-6), mean0norm1!!(s; minsqnorm=1e-6), atol=1e-11)

            m2 = MVector{len, Float64}(s)
            m_m0 = mean0norm1!!(m2)
            @test m_m0 === m2
            @test isapprox(sum(m2), 0.0, atol=1e-10)
            @test norm(m2) ≈ 1.0
            @test isapprox(mean0norm1!!(copy(m2), 1e-6), mean0norm1!!(copy(m2); minsqnorm=1e-6), atol=1e-11)
        end
    end
end

# r37_unit.jl: does the DG solution transfer return an element's values bit for bit?
#
# Usage, from the Jexpresso worktree:
#   julia --project=. <drl-amr>/tools/jexpresso/retrofit/r37_unit.jl
#
# It calls Jexpresso._je_sem_transfer with DiscGal() on values it makes itself,
# so no mesh is read and no case runs. The stand-in mesh has 40 elements of
# 25 points (order 4), and under DG each point belongs to one element. The
# call's result at point connijk[e, i, j] is compared with the value that was
# sent for that point, bit for bit.
#
# It prints one line of counts and one verdict:
#
#   R37UNIT values <N> differ <K> fraction <F> max_rel <R>
#   R37UNIT PASS|FAIL by_bits
#
# The values, the weights, the point numbering and the slot order come from a
# fixed linear congruential generator, so two runs print the same counts.

using Jexpresso
using Printf

# A 64-bit linear congruential generator (Knuth's MMIX constants). The top 53
# bits give a number in [0, 1).
mutable struct Lcg
    s::UInt64
end
function next01!(g::Lcg)
    g.s = g.s * 0x5851f42d4c957f2d + 0x14057b7ef767814f
    return Float64(g.s >> 11) / 9007199254740992.0
end

# A permutation of 1:n by Fisher-Yates with the generator above.
function shuffled(g::Lcg, n::Int)
    p = collect(1:n)
    for i in n:-1:2
        j = 1 + floor(Int, next01!(g) * i)
        p[i], p[j] = p[j], p[i]
    end
    return p
end

function main()
    g = Lcg(0x0123456789abcdef)
    ngl = 5
    npt = ngl * ngl
    nf = 2
    nel = 40
    npoin = nel * npt

    # Each (element, i, j) gets its own point number, in a shuffled order.
    connijk = reshape(shuffled(g, npoin), nel, ngl, ngl)
    mesh = (connijk = connijk, npoin = npoin, nelem = nel)

    # Values of both signs over seven decades.
    values = Array{Float64,3}(undef, npt, nf, nel)
    for s in 1:nel, f in 1:nf, l in 1:npt
        mag = 10.0^(floor(Int, next01!(g) * 7) - 3)
        values[l, f, s] = (2 * next01!(g) - 1) * mag
    end
    slot = shuffled(g, nel)
    cells = Jexpresso.JeTransferredElements(values, slot)

    # A diagonal element mass with positive entries between 0.05 and 2.
    Me = zeros(Float64, npt, npt, nel)
    for e in 1:nel, l in 1:npt
        Me[l, l, e] = 0.05 + 1.95 * next01!(g)
    end

    q = Jexpresso._je_sem_transfer(cells, mesh, Me, Jexpresso.DiscGal())
    size(q) == (npoin, nf) || error("the transfer returned size $(size(q)), expected ($npoin, $nf)")

    conn = reshape(connijk, nel, npt)
    ndiff = 0
    maxrel = 0.0
    for e in 1:nel, l in 1:npt, f in 1:nf
        sent = values[l, f, slot[e]]
        got = q[conn[e, l], f]
        if reinterpret(UInt64, sent) != reinterpret(UInt64, Float64(got))
            ndiff += 1
            maxrel = max(maxrel, abs(got - sent) / abs(sent))
        end
    end
    n = nel * npt * nf
    @printf("R37UNIT values %d differ %d fraction %.4f max_rel %.3e\n", n, ndiff, ndiff / n, maxrel)
    println(ndiff == 0 ? "R37UNIT PASS by_bits" : "R37UNIT FAIL by_bits")
end

main()

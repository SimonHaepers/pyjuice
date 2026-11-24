"""CUDA-graph forward of sparse-IO circuits (``pyjuice.model.sparse_cudagraph``).

``pc(x, record_cudagraph=True)`` captures the sparse chain once per batch size
with every column resolved on device; later calls with that batch size replay
it. A replay must agree with the eager forward on *any* batch (not only the
captured one), an eager backward after a replay must produce the flows of an
eager forward + backward, and replays must follow in-place EM updates.
"""
from __future__ import annotations

import pytest
import torch

import pyjuice as juice
import pyjuice.layer.sparse_io_sum_layer as sio
import pyjuice.nodes.distributions as dists
from pyjuice.layer import ProdLayer, SparseInputSumLayer, SparseProdLayer, SumLayer
from pyjuice.nodes import inputs, multiply, set_block_size, summate
from pyjuice.structures import BlockedHMM, SparseHMM, random_emission_csc


DEV = torch.device("cuda:0")


def _build(H, V, T, bs, density, seed=0, drop_col0=False):
    indptr, indices, _, _ = random_emission_csc(H, V, density, seed=seed)
    if drop_col0:
        # Token 0 loses its whole emission column: P(x_t = 0) = 0.
        indices = indices[indptr[1]:]
        indptr = torch.cat([indptr[:1], indptr[1:] - indptr[1]])
    torch.manual_seed(seed)
    ns = SparseHMM(T, H, V, indptr, indices, block_size=bs)
    ns.init_parameters()
    return juice.TensorCircuit(ns, verbose=False).to(DEV)


def _build_tree(plain_subtree_roots=False, H=64, V=30, bs=16, density=0.3, seed=0):
    """Not a chain: two binary trees over 7 variables each, every leaf
    SparseCategorical and every inner product ``leaf (x) sum (x) sum``
    (SparseProdLayer with two dense children feeding SparseInputSumLayers),
    joined by a plain product + sum on top. ``plain_subtree_roots`` pins the
    two subtree roots to plain sum layers, so their sparse children have to
    scatter into ``element_mars`` (``_skip_scatter=False``)."""
    nb = H // bs

    def leaf(var):
        indptr, indices, values, _ = random_emission_csc(H, V, density, seed=seed + var)
        ns = inputs(var, num_node_blocks=nb, dist=dists.SparseCategorical(num_cats=V),
                    csc_indptr=indptr, csc_indices=indices)
        ns.set_params(values, normalize=False)
        return ns

    def subtree(v0):
        leaves = {v: leaf(v) for v in range(v0, v0 + 7)}
        s = {v: summate(leaves[v], num_node_blocks=nb) for v in range(v0 + 3, v0 + 7)}
        s1 = summate(multiply(leaves[v0 + 1], s[v0 + 3], s[v0 + 4]), num_node_blocks=nb)
        s2 = summate(multiply(leaves[v0 + 2], s[v0 + 5], s[v0 + 6]), num_node_blocks=nb)
        return summate(multiply(leaves[v0], s1, s2), num_node_blocks=nb,
                       _force_plain=plain_subtree_roots)

    with set_block_size(bs):
        top = multiply(subtree(0), subtree(7))
    root = summate(top, num_node_blocks=1, block_size=1)
    torch.manual_seed(seed)
    root.init_parameters()
    pc = juice.TensorCircuit(root, verbose=False).to(DEV)
    layers = [layer for lg in pc.inner_layer_groups for layer in lg]
    assert any(type(l) is ProdLayer for l in layers) and any(type(l) is SumLayer for l in layers)
    assert any(type(l) is SparseInputSumLayer for l in layers)
    sparse_prods = [l for l in layers if type(l) is SparseProdLayer]
    assert any(max(ns.num_dense_chs for ns in l.nodes) == 2 for l in sparse_prods)
    assert any(not l._skip_scatter for l in sparse_prods) == plain_subtree_roots
    return pc, V


def _set_ws(monkeypatch, mode, prec="ieee"):
    """``mode``: ``_WS_MODE`` (``"never"``: the gather kernels; ``"always"`` /
    ``"auto"``: the sparse pass from B=2 on); ``prec``: the deferred param-flow
    GEMM's precision."""
    monkeypatch.setattr(sio, "_WS_MODE", mode)
    monkeypatch.setattr(sio, "_WS_PRECISION", prec)


def _eager(pc, x):
    return pc(x, apply_cudagraph=False).detach().clone()


def _replay(pc, x):
    out = pc(x).detach().clone()
    assert pc._sparse_graph_fwd is not None, "expected a graph replay"
    return out


def _pass(pc, x, graph):
    ll = _replay(pc, x) if graph else _eager(pc, x)
    pc.backward(x, compute_param_flows=True, flows_memory=0.0)
    emit = torch.cat([layer.param_flows.detach().reshape(-1).clone()
                      for layer in pc.input_layer_group])
    return ll, pc.param_flows.detach().clone(), emit


def _assert_flows_close(got, ref, rtol, what):
    scale = ref.abs().max().clamp_min(1e-12)
    err = ((got - ref).abs().max() / scale).item()
    assert err < rtol, f"{what}: max |diff| / max |ref| = {err:.2e} (tol {rtol:.0e})"


@pytest.fixture(autouse=True)
def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.mark.parametrize("ws_mode", ["never", "always"])
@pytest.mark.parametrize("H,V,T,bs,density,B", [
    (64, 20, 6, 16, 0.3, 1),
    (64, 20, 6, 16, 0.3, 3),
    (96, 30, 5, 32, 0.25, 9),      # 3 PC blocks (non power-of-2 row count)
    (128, 40, 8, 32, 0.2, 16),
    (128, 40, 7, 16, 0.2, 70),
])
def test_replay_matches_eager(monkeypatch, ws_mode, H, V, T, bs, density, B):
    _set_ws(monkeypatch, ws_mode)
    pc = _build(H, V, T, bs, density)
    batches = [torch.randint(0, V, (B, T), device=DEV) for _ in range(3)]
    refs = [_eager(pc, x) for x in batches]

    torch.testing.assert_close(pc(batches[0], record_cudagraph=True).detach(), refs[0],
                               rtol=0.0, atol=1e-4)
    assert pc._sparse_graphs[B].graph is not None
    # Replays on other batches (in both orders) and on host batches, which
    # go through the pinned staging copy.
    for x, ref in zip(batches + batches[::-1], refs + refs[::-1]):
        torch.testing.assert_close(_replay(pc, x), ref, rtol=0.0, atol=1e-4)
    for x, ref in zip(batches, refs):
        torch.testing.assert_close(_replay(pc, x.cpu()), ref, rtol=0.0, atol=1e-4)


@pytest.mark.parametrize("ws_mode", ["never", "always"])
@pytest.mark.parametrize("B", [1, 12])
def test_backward_after_replay_matches_eager(monkeypatch, ws_mode, B):
    """The eager backward rebinds the sum outputs the replay wrote; its flows
    must equal those after an eager forward — including on the capture call
    itself, which is how pc-arena records (forward + backward of batch 0)."""
    _set_ws(monkeypatch, ws_mode)
    H, V, T, bs = 128, 40, 8, 32
    pc = _build(H, V, T, bs, 0.2, seed=1)
    d0, d1 = (torch.randint(0, V, (B, T), device=DEV) for _ in range(2))
    ref0, ref1 = _pass(pc, d0, graph=False), _pass(pc, d1, graph=False)

    pc(d0, record_cudagraph=True)
    pc.backward(d0, compute_param_flows=True, flows_memory=0.0)
    emit0 = torch.cat([l.param_flows.detach().reshape(-1) for l in pc.input_layer_group])
    got0 = (None, pc.param_flows.detach().clone(), emit0)
    got1 = _pass(pc, d1, graph=True)
    got1b = _pass(pc, d1, graph=True)        # second replay + backward, same batch

    for got, ref in ((got0, ref0), (got1, ref1), (got1b, ref1)):
        if got[0] is not None:
            torch.testing.assert_close(got[0], ref[0], rtol=0.0, atol=1e-4)
        _assert_flows_close(got[1], ref[1], 1e-4, "transition param flows")
        _assert_flows_close(got[2], ref[2], 1e-4, "emission param flows")


@pytest.mark.parametrize("epilogue_kernel", [True, False])
def test_single_forward_split_k(monkeypatch, epilogue_kernel):
    """The single-sample forward splits the children of each parent tile
    across programs when the parent tiles alone would not fill the GPU
    (``_FWD_SINGLE_PROGRAMS_PER_SM``), eagerly and in the captured graph,
    where the split is sized on the device from the replayed columns. Small
    chunks and a large program budget force many splits here; the reduced
    partial sums must equal the one-range result, and the eager backward
    after a replay must still see the forward it needs. The partials are
    summed by the epilogue kernel or by the main kernel itself
    (``_B1_EPILOGUE_KERNEL``)."""
    _set_ws(monkeypatch, "never")
    monkeypatch.setattr(sio, "_B1_EPILOGUE_KERNEL", epilogue_kernel)
    H, V, T, bs = 128, 40, 8, 32
    pc = _build(H, V, T, bs, 0.5, seed=6)
    xs = [torch.randint(0, V, (1, T), device=DEV) for _ in range(3)]
    refs = [_pass(pc, x, graph=False) for x in xs]       # one child range per parent tile

    monkeypatch.setattr(sio, "_FWD_BLOCK_K", 8)
    monkeypatch.setattr(sio, "_FWD_SINGLE_PROGRAMS_PER_SM", 64)
    # ~64 active children -> 8 chunks of 8, 2 parent tiles, 16 programs: 8 splits.
    assert sio._single_forward_splits(8, 2, 16) == (8, 1)
    assert sio._single_forward_splits(8, 2, 5) == (2, 4)  # budget-limited: 2 splits of 4 chunks
    assert sio._single_forward_splits(3, 2, 16) == (3, 1)
    assert sio._single_forward_splits(0, 2, 16) == (1, 0)

    for x, ref in zip(xs, refs):
        got = _pass(pc, x, graph=False)
        torch.testing.assert_close(got[0], ref[0], rtol=0.0, atol=1e-4)
        _assert_flows_close(got[1], ref[1], 1e-4, "transition param flows")
        _assert_flows_close(got[2], ref[2], 1e-4, "emission param flows")

    pc(xs[0], record_cudagraph=True)
    for x, ref in zip(xs + xs[::-1], refs + refs[::-1]):
        got = _pass(pc, x, graph=True)
        torch.testing.assert_close(got[0], ref[0], rtol=0.0, atol=1e-4)
        _assert_flows_close(got[1], ref[1], 1e-4, "transition param flows")
        _assert_flows_close(got[2], ref[2], 1e-4, "emission param flows")


@pytest.mark.parametrize("block_k,progs_per_sm,n_sms", [(64, 8, None), (8, 64, None), (8, 5, 5), (8, 1, 4)])
def test_single_forward_sums_in_kernel_bitwise(monkeypatch, block_k, progs_per_sm, n_sms):
    """The main kernel summing its own split partials (``_B1_EPILOGUE_KERNEL``
    off) gives bitwise the outputs of the epilogue kernel: the tile's last
    range adds the partials in the epilogue's order. About 300 active states
    per column in 10 parent tiles: ``(8, 64)`` races about 39 ranges per tile
    on one arrival counter, ``(8, 5, 5)`` gives 2 long ranges per tile (25
    programs), ``(8, 1, 4)`` one range per tile walked by 4 programs (the
    direct write), ``(64, 8)`` is the default tiling. Many replays check that
    the last range always sees every partial and that the counters are left
    zero for the next step and replay."""
    _set_ws(monkeypatch, "never")
    monkeypatch.setattr(sio, "_FWD_BLOCK_K", block_k)
    monkeypatch.setattr(sio, "_FWD_SINGLE_PROGRAMS_PER_SM", progs_per_sm)
    if n_sms is not None:
        monkeypatch.setattr(sio, "_num_sms", lambda device: n_sms)
    H, V, T, bs = 512, 24, 10, 32
    xs = [torch.randint(0, V, (1, T), device=DEV) for _ in range(12)]
    outs = {}
    for epilogue_kernel in (True, False):
        monkeypatch.setattr(sio, "_B1_EPILOGUE_KERNEL", epilogue_kernel)
        pc = _build(H, V, T, bs, 0.6, seed=7)
        eager = [_eager(pc, x) for x in xs]
        pc(xs[0], record_cudagraph=True)
        replays = [_replay(pc, x) for _ in range(4) for x in xs]
        outs[epilogue_kernel] = (torch.stack(eager), torch.stack(replays))
    ref_eager, ref_replay = outs[True]
    got_eager, got_replay = outs[False]
    assert torch.equal(got_eager, ref_eager)
    assert torch.equal(got_replay, ref_replay)
    torch.testing.assert_close(ref_replay, ref_eager.repeat(4, 1, 1), rtol=0.0, atol=1e-4)
    counters = [t for (name, _), t in sio._WS_SCRATCH.items() if name == "b1_counters"]
    assert all(int(t.abs().sum()) == 0 for t in counters)


def test_bindings_restored_only_after_layer_runs(monkeypatch):
    """After a replay the layers hold the replayed graph's host-side containers
    (what the backward and the queries read). ``restore_bindings`` puts them
    back only when something else was put there or a layer ran since: replay
    after replay of one graph does no work, a replay of another batch size,
    an eager forward or a backward makes the next replay restore; the eager
    backward after every replay matches an eager forward + backward."""
    import pyjuice.model.sparse_cudagraph as sc
    _set_ws(monkeypatch, "never")
    H, V, T, bs = 128, 40, 8, 32
    pc = _build(H, V, T, bs, 0.3, seed=8)
    xs = {B: torch.randint(0, V, (B, T), device=DEV) for B in (1, 4)}
    refs = {B: _pass(pc, x, graph=False) for B, x in xs.items()}
    for x in xs.values():
        pc(x, record_cudagraph=True)
    states = {B: pc._sparse_graphs[B] for B in xs}
    restores = []
    mark = sc._mark_bound
    monkeypatch.setattr(sc, "_mark_bound", lambda b: (restores.append(id(b)), mark(b)))

    def bound_to(B):
        return all(len(getattr(layer, name)) == len(vals)
                   and all(a is b for a, b in zip(getattr(layer, name), vals))
                   for layer, name, vals in states[B].forward_bindings)

    for _ in range(3):                         # the B=4 capture was last: one restore, then none
        _replay(pc, xs[1])
        assert bound_to(1)
    assert len(restores) == 1
    _replay(pc, xs[4])
    assert bound_to(4) and len(restores) == 2
    _replay(pc, xs[1])
    assert bound_to(1) and len(restores) == 3
    got = _pass(pc, xs[1], graph=True)         # replay (no restore) + backward
    torch.testing.assert_close(got[0], refs[1][0], rtol=0.0, atol=1e-4)
    _assert_flows_close(got[1], refs[1][1], 1e-4, "transition param flows")
    _assert_flows_close(got[2], refs[1][2], 1e-4, "emission param flows")
    n = len(restores)
    _replay(pc, xs[1])                         # after the backward: restored again
    assert bound_to(1) and len(restores) == n + 1
    _eager(pc, xs[1])                          # an eager forward rewrites the containers
    assert not bound_to(1)
    _replay(pc, xs[1])
    assert bound_to(1) and len(restores) == n + 2
    got = _pass(pc, xs[4], graph=True)
    torch.testing.assert_close(got[0], refs[4][0], rtol=0.0, atol=1e-4)
    _assert_flows_close(got[1], refs[4][1], 1e-4, "transition param flows")
    _assert_flows_close(got[2], refs[4][2], 1e-4, "emission param flows")


@pytest.mark.parametrize("prec", ["ieee", "tf32"])
def test_replay_follows_em_updates(monkeypatch, prec):
    """EM rewrites the parameters in place: a replay must read the new values,
    including the tf32 copy of W that the WS path re-rounds every pass. (The
    param flows accumulate with atomics, so even two eager runs drift apart by
    ~1e-4 nats here once tf32 rounds the updated W — hence the tf32 atol.)"""
    atol = {"ieee": 1e-4, "tf32": 5e-3}[prec]
    _set_ws(monkeypatch, "always", prec)
    H, V, T, bs = 128, 40, 8, 32
    data = [torch.randint(0, V, (16, T), device=DEV) for _ in range(3)]
    results = {}
    for graph in (False, True):
        pc = _build(H, V, T, bs, 0.2, seed=3)
        if graph:
            pc(data[0], record_cudagraph=True)
        lls = []
        for x in data:
            lls.append(_pass(pc, x, graph)[0])
            pc.mini_batch_em(step_size=0.5, pseudocount=1e-3, use_cudagraph=False)
        lls.append(_replay(pc, data[0]) if graph else _eager(pc, data[0]))
        results[graph] = (lls, pc.params.detach().clone())

    for got, ref in zip(results[True][0], results[False][0]):
        torch.testing.assert_close(got, ref, rtol=0.0, atol=atol)
    assert (results[True][1] - results[False][1]).abs().max().item() < 1e-4


def test_batch_size_switching(monkeypatch):
    """One graph per batch size, each replaying into its own buffers; an
    eager pass that grows the WS scratch in between must not disturb them."""
    _set_ws(monkeypatch, "always")
    H, V, T, bs = 128, 40, 6, 32
    pc = _build(H, V, T, bs, 0.2, seed=4)
    xs = {B: torch.randint(0, V, (B, T), device=DEV) for B in (4, 2, 40)}
    refs = {B: _eager(pc, x) for B, x in xs.items()}

    pc(xs[4], record_cudagraph=True)
    pc(xs[2], record_cudagraph=True)
    for B in (4, 2, 4):
        torch.testing.assert_close(_replay(pc, xs[B]), refs[B], rtol=0.0, atol=1e-4)

    torch.testing.assert_close(_eager(pc, xs[40]), refs[40], rtol=0.0, atol=1e-4)
    for B in (2, 4):
        torch.testing.assert_close(_replay(pc, xs[B]), refs[B], rtol=0.0, atol=1e-4)
    # No graph for B=40: the default ``apply_cudagraph`` runs it eagerly.
    torch.testing.assert_close(pc(xs[40]).detach(), refs[40], rtol=0.0, atol=1e-4)
    assert pc._sparse_graph_fwd is None


@pytest.mark.parametrize("B,epilogue_kernel", [(1, True), (1, False), (5, True)])
def test_empty_columns(monkeypatch, B, epilogue_kernel):
    """A token outside the emission support makes the sequence impossible.
    The graph runs the batched kernels at every B, which clamp an all-``-inf``
    step max to ``-1e30``: such sequences score ``-inf`` or ``~-1e30``, as on
    the eager batched path (the eager B=1 kernels give NaN there). At B=1 the
    step after the empty column has an empty input column, written ``-inf``
    by the epilogue kernel or by the main kernel itself."""
    monkeypatch.setattr(sio, "_B1_EPILOGUE_KERNEL", epilogue_kernel)
    H, V, T, bs = 64, 20, 6, 16
    pc = _build(H, V, T, bs, 0.3, seed=5, drop_col0=True)
    x = torch.randint(1, V, (B, T), device=DEV)
    x[0, 2] = 0
    if B > 1:
        x[3, T - 1] = 0
        x[4, 0] = 0
    impossible = (x == 0).any(dim=1)
    ref = _eager(pc, x)
    assert torch.isfinite(ref[~impossible]).all()

    pc(x, record_cudagraph=True)
    got = _replay(pc, x)
    assert (got[impossible] < -1e29).all()
    torch.testing.assert_close(got[~impossible], ref[~impossible], rtol=0.0, atol=1e-4)
    if B > 1:
        torch.testing.assert_close(got[impossible], ref[impossible], rtol=1e-6, atol=0.0)
    # The same graph on a batch without the token is finite again.
    x2 = torch.randint(1, V, (B, T), device=DEV)
    torch.testing.assert_close(_replay(pc, x2), _eager(pc, x2), rtol=0.0, atol=1e-4)


def test_missing_mask_replays_device_patterns():
    """Mask values may change within a fixed set of masked variables and
    replay its workspace and graph; a new set gets its own profile."""
    H, V, T, bs = 64, 20, 6, 16
    pc = _build(H, V, T, bs, 0.3, seed=6)
    x = torch.randint(0, V, (3, T), device=DEV)
    mm = torch.zeros(3, T, dtype=torch.bool, device=DEV)
    mm[0, 2] = True
    ref = pc(x, missing_mask=mm, apply_cudagraph=False).detach().clone()
    got = pc(x, missing_mask=mm, record_cudagraph=True).detach().clone()
    state = pc._sparse_graph_fwd
    assert state.masked_vars == {2} and state.graph is not None
    torch.testing.assert_close(got, ref, rtol=0.0, atol=1e-5)
    mm[0, 2], mm[1:, 2] = False, True
    got = pc(x, missing_mask=mm).detach().clone()
    assert pc._sparse_graph_fwd is state
    ref = pc(x, missing_mask=mm, apply_cudagraph=False).detach().clone()
    torch.testing.assert_close(got, ref, rtol=0.0, atol=1e-5)
    mm[:, 1] = True
    got = pc(x, missing_mask=mm, record_cudagraph=True).detach().clone()
    assert pc._sparse_graph_fwd.masked_vars == {1, 2} and pc._sparse_graph_fwd is not state
    ref = pc(x, missing_mask=mm, apply_cudagraph=False).detach().clone()
    torch.testing.assert_close(got, ref, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("B", [1, 5])
def test_tree_replay_matches_eager(B):
    """The graph forward is not tied to the HMM chain: sparse prods with two
    dense children, sparse-input sums and plain dense layers, several nodes
    per layer, in one captured circuit; the eager backward after a replay
    gives the eager flows."""
    pc, V = _build_tree()
    assert pc._graph_reason is None
    batches = [torch.randint(0, V, (B, 14), device=DEV) for _ in range(3)]
    refs = [_pass(pc, x, graph=False) for x in batches]
    pc(batches[0], record_cudagraph=True)
    for x, ref in zip(batches, refs):
        got = _pass(pc, x, graph=True)
        torch.testing.assert_close(got[0], ref[0], rtol=0.0, atol=1e-4)
        _assert_flows_close(got[1], ref[1], 1e-4, "sum param flows")
        _assert_flows_close(got[2], ref[2], 1e-4, "input param flows")


def test_tree_dense_consumer_replay():
    """A SparseProdLayer whose consumer is a plain sum layer scatters into
    ``element_mars`` inside the graph. Eager supports that topology at B=1
    only; the graph scatter works at any B (checked per sample)."""
    pc, V = _build_tree(plain_subtree_roots=True)
    xs = torch.randint(0, V, (4, 14), device=DEV)
    refs = [_pass(pc, xs[i:i + 1], graph=False) for i in range(4)]

    pc(xs[:1], record_cudagraph=True)
    for i, ref in enumerate(refs):
        got = _pass(pc, xs[i:i + 1], graph=True)
        torch.testing.assert_close(got[0], ref[0], rtol=0.0, atol=1e-4)
        _assert_flows_close(got[1], ref[1], 1e-4, "sum param flows")
        _assert_flows_close(got[2], ref[2], 1e-4, "input param flows")

    pc(xs, record_cudagraph=True)
    torch.testing.assert_close(_replay(pc, xs), torch.cat([r[0] for r in refs]),
                               rtol=0.0, atol=1e-4)


def _build_tree_of_chains(H=128, V=24, bs=32, density=0.6, seed=9, lens=(4, 4)):
    """Not a chain: the root variable's emission times two chains (a sparse
    product with two dense children). Inside each chain a sum sits between two
    products of an emission and one sum, so it compiles as a
    :class:`SparseIOSumLayer`, and every such layer holds one block of each
    chain (other output variables and emission patterns per block). The chains
    have the same length: the compiler needs one layer class per depth, and a
    shorter chain would put its top sum (a :class:`SparseInputSumLayer`) at the
    depth of an inner sum of the longer one."""
    nb = H // bs
    var = iter(range(1 + sum(lens)))

    def leaf(v, s):
        indptr, indices, values, _ = random_emission_csc(H, V, density, seed=s)
        ns = inputs(v, num_node_blocks=nb, dist=dists.SparseCategorical(num_cats=V),
                    csc_indptr=indptr, csc_indices=indices)
        ns.set_params(values, normalize=False)
        return ns

    with set_block_size(bs):
        root_leaf = leaf(next(var), seed)
        tops = []
        for c, n in enumerate(lens):
            vs = [next(var) for _ in range(n)]
            zs = leaf(vs[-1], seed + 10 * c + 1)
            for v in vs[-2::-1]:
                zs = multiply(leaf(v, seed + 10 * c + 2), summate(zs, num_node_blocks=nb))
            tops.append(summate(zs, num_node_blocks=nb))
        root = summate(multiply(root_leaf, *tops), num_node_blocks=1, block_size=1)
    torch.manual_seed(seed)
    root.init_parameters()
    pc = juice.TensorCircuit(root, verbose=False).to(DEV)
    layers = [layer for lg in pc.inner_layer_groups for layer in lg]
    io = [layer for layer in layers if type(layer) is sio.SparseIOSumLayer]
    assert io and max(len(layer._dense_blocks) for layer in io) >= 2, "no sparse-IO layer with blocks of both chains"
    assert any(type(layer) is SparseProdLayer and max(ns.num_dense_chs for ns in layer.nodes) == 2
               for layer in layers)
    return pc, V, 1 + sum(lens)


@pytest.mark.parametrize("block_k,progs_per_sm", [(64, 8), (8, 64)])
def test_tree_of_chains_sums_in_kernel(monkeypatch, block_k, progs_per_sm):
    """The B=1 sparse-IO forward on a circuit that is not a chain, with
    sparse-IO sum layers of several blocks: the main kernel summing its own
    partials gives bitwise the outputs of the separate summing kernel, eagerly
    and in replays; replays equal the eager forward, and the eager backward
    after a replay gives the eager flows. ``(8, 64)`` splits every tile's
    children into many ranges, so every block uses its arrival counters."""
    _set_ws(monkeypatch, "never")
    monkeypatch.setattr(sio, "_FWD_BLOCK_K", block_k)
    monkeypatch.setattr(sio, "_FWD_SINGLE_PROGRAMS_PER_SM", progs_per_sm)
    outs = {}
    for epilogue_kernel in (True, False):
        monkeypatch.setattr(sio, "_B1_EPILOGUE_KERNEL", epilogue_kernel)
        pc, V, n_vars = _build_tree_of_chains()
        g = torch.Generator().manual_seed(3)
        xs = [torch.randint(0, V, (1, n_vars), generator=g).to(DEV) for _ in range(6)]
        refs = [_pass(pc, x, graph=False) for x in xs[:2]]
        eager = torch.stack([_eager(pc, x) for x in xs])
        pc(xs[0], record_cudagraph=True)
        replay = torch.stack([_replay(pc, x) for _ in range(3) for x in xs])
        torch.testing.assert_close(replay, eager.repeat(3, 1, 1), rtol=0.0, atol=1e-4)
        for x, ref in zip(xs[:2], refs):
            got = _pass(pc, x, graph=True)
            torch.testing.assert_close(got[0], ref[0], rtol=0.0, atol=1e-4)
            _assert_flows_close(got[1], ref[1], 1e-4, "sum param flows")
            _assert_flows_close(got[2], ref[2], 1e-4, "input param flows")
        outs[epilogue_kernel] = (eager, replay)
    assert torch.equal(outs[False][0], outs[True][0])
    assert torch.equal(outs[False][1], outs[True][1])


def test_layer_without_graph_forward_falls_back(monkeypatch):
    """A layer that opts out through ``graph_unsupported_reason`` keeps the
    whole circuit eager, with a one-time warning naming the reason."""
    pc, V = _build_tree()
    layer = next(l for lg in pc.inner_layer_groups for l in lg if type(l) is SparseInputSumLayer)
    monkeypatch.setattr(layer, "graph_unsupported_reason", lambda: "test opt-out")
    pc._graph_reason = juice.model.sparse_cudagraph.graph_unsupported_reason(pc)
    x = torch.randint(0, V, (3, 14), device=DEV)
    ref = _eager(pc, x)
    with pytest.warns(UserWarning, match="test opt-out"):
        got = pc(x, record_cudagraph=True).detach().clone()
    assert not pc._sparse_graphs
    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("B", [1, 8])
def test_blocked_hmm_replay_matches_eager(B):
    """The blocked layers read the tokens on device inside the graph: replays
    must see each call's batch (the generic graph path feeds the inner layers
    a fixed copy of it), not the recorded one."""
    T, H, V, M = 16, 256, 64, 8
    torch.manual_seed(0)
    root = BlockedHMM(seq_length=T, num_latents=H, num_emits=V, num_blocks=M,
                      token_block=torch.arange(V) % M)
    root.init_parameters()
    pc = juice.TensorCircuit(root, verbose=False).to(DEV)
    batches = [torch.randint(0, V, (B, T), device=DEV) for _ in range(3)]
    refs = [_eager(pc, x) for x in batches]
    pc(batches[0], record_cudagraph=True)
    for x, ref in zip(batches + batches[::-1], refs + refs[::-1]):
        torch.testing.assert_close(pc(x).detach(), ref, rtol=0.0, atol=1e-5)


def test_sparse_backward_graph_refused():
    """The sparse-IO backward reads host-side column sizes: recording its
    graph is refused with a warning and the backward runs eagerly."""
    pc = _build(64, 20, 6, 16, 0.3, seed=7)
    x = torch.randint(0, 20, (4, 6), device=DEV)
    ref = _pass(pc, x, graph=False)
    pc(x, apply_cudagraph=False)
    with pytest.warns(UserWarning, match="backward"):
        pc.backward(x, compute_param_flows=True, flows_memory=0.0, record_cudagraph=True)
    assert not any(k[0] == 1 for k in pc._recorded_cuda_graphs)
    _assert_flows_close(pc.param_flows.detach().clone(), ref[1], 1e-4, "transition param flows")

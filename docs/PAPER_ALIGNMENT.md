# Manuscript equations and implementation

This mapping targets the supplied manuscript's `pr.tex` method sections and its
supplementary definitions, rather than changing those equations to fit earlier
parameters. MLP widths, head counts and thresholds not numerically fixed in that
manuscript are explicit implementation choices below, not asserted manuscript
hyperparameters. Exact benchmark reproduction additionally requires matched data,
training configuration and fresh compatible parameters.

| Manuscript contract | Implementation |
| --- | --- |
| Common slots, seven for RNA including C1' | `architecture/data_adapter.py`: `PROTEIN_ATOMS`, `RNA_ATOMS`, `from_sample` |
| Protein (CA,N,C); RNA (C4',P,C1') frames | `architecture/frames.py` |
| Complete nondegenerate blocks only | `data_adapter.frame_validity`, `structure.read_structure` |
| Symmetric spatial and consecutive sequence graph | `data_adapter.build_block_edges` |
| Unit projection, deterministic sign representative, principal SE(3) log | `dq_ops.dq_normalize`, `dq_sign_align`, `se3_log_exact` |
| Node atom encoding, mean pooling, phi_h and LN | `featurizer.NodeFeaturizer` |
| Pose, all ordered slot pairs, distance/sequence/chain/direction/type branches and LN | `featurizer.EdgeFeaturizer` |
| Full source/target neighbor sets and role-ordered inverse/composition | `dqmp.prepare_motifs` |
| Lie bracket [-eta,xi] | `dqmp.lie_bracket` and cached six-dimensional descriptors |
| Multihead set score/value softmax, empty set -> zero | `dqmp.DualQuaternionMessagePassing` |
| Count/empty features, state-predicted vector gate and residual LN | `dqmp.DualQuaternionMessagePassing.forward` |
| PI-UDQMP at every layer before contextual propagation | `model.DQUniIF.motif_layers` paired with `layers` |
| Coordinate-independent virtual features, excluded from geometry | `model.DQUniIF.virtual_nodes`, `virtual_edges` |
| Last-layer head, C_P=20 and C_R=4 | `model.DQUniIF.head`, `DQUniIFConfig.for_task` |
| Mean masked CE over valid real blocks | `model.inverse_folding_loss` |

## Exact layer contracts

For each central real edge (i,j), the source set is N(i) excluding j and i;
the target set is N(j) excluding i and j. In each branch, c is its center,
o is the other endpoint, and k is its neighboring block. Both directed central
and neighboring edges are available because the input graph is bidirectional.

```
Delta_ab = Can(Proj(q_a^-1 * q_b))
xi = Log(Delta_co)
eta = Log(Delta_ck)
Gamma = Can(Proj(Delta_ck^-1 * Delta_co))
zeta = Log(Gamma)
kappa = [-eta, xi]_se(3)
z = phi_m^b(e_co || e_ck || h_c || h_o || h_k || xi || eta || zeta || kappa)
alpha_k^h = softmax_k(score_bh(z_k) / tau_m)
m_b = concat_h sum_k alpha_k^h value_bh(z_k)
d = [log(1+M_src), log(1+M_tgt), empty_src, empty_tgt]
delta = phi_UDQMP(e_ij || m_src || m_tgt || d)
gate = sigmoid(phi_gate(e_ij || m_src || m_tgt))
e_bar = LN(e_ij + gate * delta)
(H_next, E_next) = BlockGAT_l(H, E_bar)
```

Each layer has its own neural parameters. Static geometric descriptors and
indexing can be reused because atomic coordinates do not change; node states,
edge states, motif embeddings, attention weights, gates and residuals are never
reused across layers. A zero-initialized final residual projection starts with a
neutral geometric delta and leaves a nonzero gradient path through its weights.
Tests explicitly activate nonzero residuals before checking invariance.

## Configuration choices exposed by the implementation

- Default hidden width: 128; node/slot embedding width: 16.
- Default depth: 10; PI-UDQMP heads: 4; BlockGAT heads: 4; motif temperature: 1.
- Optional virtual nodes: 3 per molecule; set `n_virtual=0` to disable them.
- Spatial neighbors: protein 30, RNA 29; symmetrization and all cutoff ties can
  increase the final degree beyond the requested neighbor count.
- RNA includes the self-loops explicitly specified in the efficiency section.
  They are contextual edges only: self-loop centers and neighbors do not form
  three-distinct-block motifs. The method section does not separately specify
  this distinction, so it is made explicit here. Protein has no added self-loops.
- RBFs: 16 over 0-20 Angstrom; clipped sequence gap: 32.
- Branch counts use log(1+count), together with explicit empty-set flags.
- Hidden dropout: 0.05 in training, disabled in evaluation.
- Frame axis threshold: 1e-6 Angstrom; normalized plane-sine threshold: 1e-6.
- Can scalar tolerance: 1e-8; fixed largest-vector-component rule for ties.
- Input coordinates and rigid geometry are computed in float64; neural features
  use model parameter dtype. The logarithm uses a deterministic principal branch.
- Motif feature encoding is chunked at 4096 motifs; no motif is dropped.
- Optional per-layer activation recomputation preserves the same equations and
  gradients, verified on CPU. It changes memory/recomputation cost, not the model.

These defaults must be stated in any reported experimental configuration. They
are not recovered evidence of numerical settings omitted from the manuscript.

## Complexity and numerical scope

Dense reference graph construction costs O(sum_b N_b^2) distance storage/time.
With D denoting the actual graph degree after symmetrization and ties, each layer
evaluates O(|E_real| D) real motifs. Cached geometric descriptors use the same
motif count; contextual BlockGAT aggregation is linear in the graph edges for
fixed width. No per-edge learned ranking or neighbor-product reduction is used.

SE(3) and sign statements assume nondegenerate frames, a deterministic branch of
the logarithm, invariant graph construction and deterministic evaluation. Their
real-arithmetic statements do not imply a universal float32 logit-error bound.
Randomized CPU checks report their dtype, trial count and observed maximum error.

## Parameter compatibility and data readiness

This branch requires payload `format_version=3`, `architecture=paper_aligned_v3`,
the task-specific configuration and matching model tensors. SHA256 and strict
shape checks are enforced. No compatible trained parameters are supplied yet.

Six-slot RNA arrays cannot instantiate the manuscript's C4'/P/C1' frame. They
must be rebuilt from original structures containing C1', with verified split and
residue correspondence. Synthetic C1' coordinates or silent conversion of a
33-dimensional RNA head into a trained four-class head are not supported.

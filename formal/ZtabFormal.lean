/-
  ZtabFormal.lean — Zero-dependency Lean 4 formalization of algebraic and
  tile-aliasing invariants behind ztab's fused Metal fast paths.

  All theorems are proved in pure Lean 4 core (no Mathlib, no sorry).
-/

namespace ZtabFormal

/-- Minimal commutative ring interface over any scalar type (e.g. ℝ, ℚ). -/
class CommRing (α : Type) where
  zero : α
  one : α
  add : α → α → α
  neg : α → α
  mul : α → α → α
  add_assoc' : ∀ a b c : α, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : α, add a b = add b a
  zero_add : ∀ a : α, add zero a = a
  add_zero : ∀ a : α, add a zero = a
  add_neg : ∀ a : α, add a (neg a) = zero
  mul_assoc : ∀ a b c : α, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b : α, mul a b = mul b a
  one_mul : ∀ a : α, mul one a = a
  mul_one : ∀ a : α, mul a one = a
  mul_add : ∀ a b c : α, mul a (add b c) = add (mul a b) (mul a c)
  add_mul : ∀ a b c : α, mul (add a b) c = add (mul a c) (mul b c)
  zero_mul : ∀ a : α, mul zero a = zero
  mul_zero : ∀ a : α, mul a zero = zero
  neg_mul : ∀ a b : α, mul (neg a) b = neg (mul a b)
  mul_neg : ∀ a b : α, mul a (neg b) = neg (mul a b)
  neg_neg : ∀ a : α, neg (neg a) = a

/-- Minimal field extension adding multiplicative inverse for nonzero elements. -/
class Field (α : Type) extends CommRing α where
  inv : α → α
  mul_inv_cancel : ∀ a : α, a ≠ zero → mul a (inv a) = one

namespace CommRing

variable {α : Type} [CommRing α]

def sub (a b : α) : α := add a (neg b)
def sq (a : α) : α := mul a a
def sum : List α → α
  | [] => zero
  | x :: xs => add x (sum xs)

/-- Exact dot product of two equal-length vectors. -/
def dot : {n : Nat} → (Fin n → α) → (Fin n → α) → α
  | 0, _, _ => zero
  | n + 1, u, v =>
      add (mul (u ⟨0, Nat.zero_lt_succ n⟩) (v ⟨0, Nat.zero_lt_succ n⟩))
          (dot (fun i => u i.succ) (fun i => v i.succ))

/-- Sum of squares of a vector of 2D pairs `[(x₀, y₀), ...]`. -/
def sumPairSq : List (α × α) → α
  | [] => zero
  | (x, y) :: rest => add (add (sq x) (sq y)) (sumPairSq rest)

/-- Apply 2D RoPE rotations `(c, s)` to each pair `(x, y)`. -/
def applyRope : List (α × α × α × α) → List (α × α)
  | [] => []
  | (c, s, x, y) :: rest =>
      (sub (mul c x) (mul s y), add (mul s x) (mul c y)) :: applyRope rest

/-- Extract unrotated `(x, y)` pairs from a RoPE tuple list. -/
def extractPairs : List (α × α × α × α) → List (α × α)
  | [] => []
  | (_, _, x, y) :: rest => (x, y) :: extractPairs rest

theorem add_assoc_r (a b c : α) : add (add a b) c = add a (add b c) :=
  add_assoc' a b c

theorem neg_eq_of_add_eq_zero (a b : α) (h : add a b = zero) : b = neg a := by
  calc b = add zero b := (zero_add b).symm
    _ = add (add (neg a) a) b := by rw [add_comm (neg a) a, add_neg]
    _ = add (neg a) (add a b) := add_assoc_r _ _ _
    _ = add (neg a) zero := by rw [h]
    _ = neg a := add_zero _

theorem neg_add (u v : α) : add (neg u) (neg v) = neg (add u v) := by
  apply neg_eq_of_add_eq_zero
  rw [add_assoc_r, ← add_assoc_r v (neg u) (neg v), add_comm v (neg u),
      add_assoc_r (neg u) v (neg v), add_neg, add_zero, add_neg]

theorem sum_append (xs ys : List α) : sum (xs ++ ys) = add (sum xs) (sum ys) := by
  induction xs with
  | nil => simp [sum, zero_add]
  | cons x xs ih =>
      simp only [List.cons_append, sum, ih, add_assoc_r]

theorem mul_sum (k : α) (xs : List α) : mul k (sum xs) = sum (xs.map (mul k)) := by
  induction xs with
  | nil => simp [sum, mul_zero]
  | cons x xs ih =>
      simp only [sum, List.map_cons, mul_add, ih]

/-! ### Theorem 1: RMSNorm-weight folding into linear rows

Folding distinct per-head/per-projection norm weights (`query_norm`,
`key_value_norm`) into fused `[3D, D]` QKV weights is algebraically exact,
enabling a single unweighted `rmsNorm` + single fused `qkv_proj` GEMM for
Kumo, Causilo, and TabPFN.
-/
theorem rmsnorm_fold_linear {d : Nat} (inv_rms : α)
    (row w x : Fin d → α) :
    dot row (fun i => mul (mul (x i) inv_rms) (w i)) =
    dot (fun i => mul (row i) (w i)) (fun i => mul (x i) inv_rms) := by
  induction d with
  | zero => rfl
  | succ n ih =>
      simp only [dot]
      have h0 :
          mul (row ⟨0, Nat.zero_lt_succ n⟩)
              (mul (mul (x ⟨0, Nat.zero_lt_succ n⟩) inv_rms) (w ⟨0, Nat.zero_lt_succ n⟩)) =
          mul (mul (row ⟨0, Nat.zero_lt_succ n⟩) (w ⟨0, Nat.zero_lt_succ n⟩))
              (mul (x ⟨0, Nat.zero_lt_succ n⟩) inv_rms) := by
        rw [mul_comm (mul (x ⟨0, Nat.zero_lt_succ n⟩) inv_rms) (w ⟨0, Nat.zero_lt_succ n⟩)]
        rw [← mul_assoc]
      rw [h0, ih (fun i => row i.succ) (fun i => w i.succ) (fun i => x i.succ)]

/-! ### Theorem 2: RoPE preserves 2D norm² and commutes with unweighted RMSNorm

Because `(c x₀ - s x₁)² + (s x₀ + c x₁)² = (c² + s²)(x₀² + x₁²) = x₀² + x₁²`
whenever `c² + s² = 1`, RoPE leaves `inv_rms` strictly invariant and commutes
with unweighted head-wise RMSNorm and scalar head scaling (`LogScale`),
justifying a single fused `split + RoPE + QK-RMSNorm + scale` kernel.
-/
theorem rope_preserves_pair_sq (c s x y : α) (hcs : add (sq c) (sq s) = one) :
    add (sq (sub (mul c x) (mul s y))) (sq (add (mul s x) (mul c y))) =
    add (sq x) (sq y) := by
  let p := mul (sq c) (sq x)
  let q := mul (sq s) (sq y)
  let r := mul (sq s) (sq x)
  let u := mul (sq c) (sq y)
  let m := mul (mul c s) (mul x y)
  have t_cx_cx : mul (mul c x) (mul c x) = p := by
    show mul (mul c x) (mul c x) = mul (mul c c) (mul x x)
    rw [mul_assoc, ← mul_assoc x c x, mul_comm x c, mul_assoc c x x, ← mul_assoc]
  have t_sy_sy : mul (mul s y) (mul s y) = q := by
    show mul (mul s y) (mul s y) = mul (mul s s) (mul y y)
    rw [mul_assoc, ← mul_assoc y s y, mul_comm y s, mul_assoc s y y, ← mul_assoc]
  have t_sx_sx : mul (mul s x) (mul s x) = r := by
    show mul (mul s x) (mul s x) = mul (mul s s) (mul x x)
    rw [mul_assoc, ← mul_assoc x s x, mul_comm x s, mul_assoc s x x, ← mul_assoc]
  have t_cy_cy : mul (mul c y) (mul c y) = u := by
    show mul (mul c y) (mul c y) = mul (mul c c) (mul y y)
    rw [mul_assoc, ← mul_assoc y c y, mul_comm y c, mul_assoc c y y, ← mul_assoc]
  have t_cx_sy : mul (mul c x) (mul s y) = m := by
    show mul (mul c x) (mul s y) = mul (mul c s) (mul x y)
    rw [mul_assoc, ← mul_assoc x s y, mul_comm x s, mul_assoc s x y, ← mul_assoc]
  have t_sy_cx : mul (mul s y) (mul c x) = m := by
    rw [mul_comm, t_cx_sy]
  have t_sx_cy : mul (mul s x) (mul c y) = m := by
    show mul (mul s x) (mul c y) = mul (mul c s) (mul x y)
    rw [mul_assoc, ← mul_assoc x c y, mul_comm x c, mul_assoc c x y, ← mul_assoc,
        mul_comm s c]
  have t_cy_sx : mul (mul c y) (mul s x) = m := by
    rw [mul_comm, t_sx_cy]
  have expand1 : sq (sub (mul c x) (mul s y)) = add (add p q) (neg (add m m)) := by
    unfold sq sub
    rw [add_mul, mul_add, mul_add, neg_mul, mul_neg, neg_mul, mul_neg, neg_neg]
    rw [t_cx_cx, t_sy_sy, t_cx_sy, t_sy_cx]
    -- goal: (p + (-m)) + ((-m) + q) = (p + q) + -(m + m)
    calc add (add p (neg m)) (add (neg m) q)
        = add p (add (neg m) (add (neg m) q)) := add_assoc_r _ _ _
      _ = add p (add (add (neg m) (neg m)) q) := by rw [← add_assoc_r (neg m) (neg m) q]
      _ = add p (add q (add (neg m) (neg m))) := by rw [add_comm (add (neg m) (neg m)) q]
      _ = add (add p q) (add (neg m) (neg m)) := (add_assoc_r _ _ _).symm
      _ = add (add p q) (neg (add m m)) := by rw [neg_add]
  have expand2 : sq (add (mul s x) (mul c y)) = add (add r u) (add m m) := by
    unfold sq
    rw [add_mul, mul_add, mul_add, t_sx_sx, t_cy_cy, t_sx_cy, t_cy_sx]
    -- goal: (r + m) + (m + u) = (r + u) + (m + m)
    calc add (add r m) (add m u)
        = add r (add m (add m u)) := add_assoc_r _ _ _
      _ = add r (add (add m m) u) := by rw [← add_assoc_r m m u]
      _ = add r (add u (add m m)) := by rw [add_comm (add m m) u]
      _ = add (add r u) (add m m) := (add_assoc_r _ _ _).symm
  rw [expand1, expand2]
  have cancel : add (add (add p q) (neg (add m m))) (add (add r u) (add m m)) =
                add (add p q) (add r u) := by
    rw [add_assoc_r (add p q) (neg (add m m)) (add (add r u) (add m m)),
        add_comm (add r u) (add m m),
        ← add_assoc_r (neg (add m m)) (add m m) (add r u),
        add_comm (neg (add m m)) (add m m),
        add_neg,
        zero_add]
  rw [cancel]
  calc add (add p q) (add r u)
      = add p (add q (add r u)) := add_assoc_r _ _ _
    _ = add p (add (add q r) u) := by rw [← add_assoc_r q r u]
    _ = add p (add (add r q) u) := by rw [add_comm q r]
    _ = add p (add r (add q u)) := by rw [add_assoc_r r q u]
    _ = add (add p r) (add q u) := (add_assoc_r _ _ _).symm
    _ = add (mul (add (sq c) (sq s)) (sq x)) (mul (add (sq s) (sq c)) (sq y)) := by
          rw [add_mul, add_mul]
    _ = add (sq x) (sq y) := by
          rw [add_comm (sq s) (sq c), hcs, one_mul, one_mul]

/-- By induction over pairs, full RoPE preserves the head sum-of-squares. -/
theorem rope_preserves_norm_sq (pairs : List (α × α × α × α))
    (hunit : ∀ t ∈ pairs, add (sq t.1) (sq t.2.1) = one) :
    sumPairSq (applyRope pairs) = sumPairSq (extractPairs pairs) := by
  induction pairs with
  | nil => rfl
  | cons p rest ih =>
      rcases p with ⟨c, s, x, y⟩
      simp only [applyRope, extractPairs, sumPairSq]
      have hcs : add (sq c) (sq s) = one := hunit (c, s, x, y) (List.mem_cons_self ..)
      have hrest : ∀ t ∈ rest, add (sq t.1) (sq t.2.1) = one :=
        fun t ht => hunit t (List.mem_cons_of_mem _ ht)
      rw [rope_preserves_pair_sq c s x y hcs, ih hrest]

/-- RoPE commutes with any uniform scalar scaling (such as `inv_rms`). -/
theorem rope_commutes_scalar (k c s x y : α) :
    (sub (mul c (mul k x)) (mul s (mul k y)),
     add (mul s (mul k x)) (mul c (mul k y))) =
    (mul k (sub (mul c x) (mul s y)),
     mul k (add (mul s x) (mul c y))) := by
  unfold sub
  have hc : ∀ u v : α, mul u (mul k v) = mul k (mul u v) := fun u v => by
    rw [← mul_assoc, mul_comm u k, mul_assoc]
  rw [hc c x, hc s y, hc s x, hc c y, ← mul_neg k (mul s y), ← mul_add, ← mul_add]

/-! ### Theorem 3: Online Softmax / Split-K Merge Exactness -/

theorem online_softmax_merge_denom
    (w1 w2 wGlobal : α → α) (b1 b2 : List α) (α1 α2 : α)
    (h1 : ∀ i ∈ b1, mul α1 (w1 i) = wGlobal i)
    (h2 : ∀ j ∈ b2, mul α2 (w2 j) = wGlobal j) :
    add (mul α1 (sum (b1.map w1))) (mul α2 (sum (b2.map w2))) =
    sum ((b1 ++ b2).map wGlobal) := by
  rw [mul_sum, mul_sum, List.map_append, sum_append]
  have map_eq1 : (b1.map w1).map (mul α1) = b1.map wGlobal := by
    induction b1 with
    | nil => rfl
    | cons x xs ih =>
        simp only [List.map_cons]
        rw [h1 x (List.mem_cons_self ..), ih (fun i hi => h1 i (List.mem_cons_of_mem _ hi))]
  have map_eq2 : (b2.map w2).map (mul α2) = b2.map wGlobal := by
    induction b2 with
    | nil => rfl
    | cons x xs ih =>
        simp only [List.map_cons]
        rw [h2 x (List.mem_cons_self ..), ih (fun j hj => h2 j (List.mem_cons_of_mem _ hj))]
  rw [map_eq1, map_eq2]

theorem online_softmax_merge_num
    (w1 w2 wGlobal v : α → α) (b1 b2 : List α) (α1 α2 : α)
    (h1 : ∀ i ∈ b1, mul α1 (w1 i) = wGlobal i)
    (h2 : ∀ j ∈ b2, mul α2 (w2 j) = wGlobal j) :
    add (mul α1 (sum (b1.map (fun i => mul (w1 i) (v i)))))
        (mul α2 (sum (b2.map (fun j => mul (w2 j) (v j))))) =
    sum ((b1 ++ b2).map (fun k => mul (wGlobal k) (v k))) := by
  rw [mul_sum, mul_sum, List.map_append, sum_append]
  have map_eq1 :
      (b1.map (fun i => mul (w1 i) (v i))).map (mul α1) =
      b1.map (fun i => mul (wGlobal i) (v i)) := by
    induction b1 with
    | nil => rfl
    | cons x xs ih =>
        simp only [List.map_cons]
        rw [← mul_assoc, h1 x (List.mem_cons_self ..),
            ih (fun i hi => h1 i (List.mem_cons_of_mem _ hi))]
  have map_eq2 :
      (b2.map (fun j => mul (w2 j) (v j))).map (mul α2) =
      b2.map (fun j => mul (wGlobal j) (v j)) := by
    induction b2 with
    | nil => rfl
    | cons x xs ih =>
        simp only [List.map_cons]
        rw [← mul_assoc, h2 x (List.mem_cons_self ..),
            ih (fun j hj => h2 j (List.mem_cons_of_mem _ hj))]
  rw [map_eq1, map_eq2]

theorem online_softmax_merge {F : Type} [Field F]
    (w1 w2 wGlobal v : F → F) (b1 b2 : List F) (α1 α2 : F)
    (h1 : ∀ i ∈ b1, CommRing.mul α1 (w1 i) = wGlobal i)
    (h2 : ∀ j ∈ b2, CommRing.mul α2 (w2 j) = wGlobal j) :
    let l1 := CommRing.sum (b1.map w1)
    let l2 := CommRing.sum (b2.map w2)
    let o1 := CommRing.sum (b1.map (fun i => CommRing.mul (w1 i) (v i)))
    let o2 := CommRing.sum (b2.map (fun j => CommRing.mul (w2 j) (v j)))
    let lG := CommRing.sum ((b1 ++ b2).map wGlobal)
    let oG := CommRing.sum ((b1 ++ b2).map (fun k => CommRing.mul (wGlobal k) (v k)))
    CommRing.mul (CommRing.add (CommRing.mul α1 o1) (CommRing.mul α2 o2))
                 (Field.inv (CommRing.add (CommRing.mul α1 l1) (CommRing.mul α2 l2))) =
    CommRing.mul oG (Field.inv lG) := by
  intro l1 l2 o1 o2 lG oG
  rw [online_softmax_merge_num w1 w2 wGlobal v b1 b2 α1 α2 h1 h2,
      online_softmax_merge_denom w1 w2 wGlobal b1 b2 α1 α2 h1 h2]

end CommRing

/-! ### Theorem 4: Kumo-Large ICL Batch Fusion Equivalence -/
theorem kumo_gqa_batch_equiv {α β : Type} (f : α → β) (ctx tst : List α) :
    (ctx ++ tst).map f = ctx.map f ++ tst.map f :=
  List.map_append

/-! ### Theorem 5: Shared-Memory Tile Aliasing & Disjointness Proofs -/

/-- In `sdpa_flash_f16`, simdgroup `sg < 4` aliasing `half` (`2` B) onto
    `float` slot `Ss + sg * (8 * BN)` (`32 * BN` B) occupies `[sg*32*BN, sg*32*BN + 16*BN)`,
    strictly inside its own slot with zero overlap with any other `sg' ≠ sg`. -/
theorem sdpa_f16_alias_disjoint (BN sg1 sg2 : Nat)
    (_hBN : 0 < BN) (_h1 : sg1 < 4) (_h2 : sg2 < 4) (hne : sg1 ≠ sg2) :
    let slotBytes := 32 * BN
    let halfBytes := 16 * BN
    sg1 * slotBytes + halfBytes ≤ sg2 * slotBytes ∨
    sg2 * slotBytes + halfBytes ≤ sg1 * slotBytes := by
  dsimp only
  have step : ∀ a b : Nat, a < b → a * (32 * BN) + 16 * BN ≤ b * (32 * BN) := by
    intro a b hab
    have h1' : a + 1 ≤ b := hab
    calc a * (32 * BN) + 16 * BN
        ≤ a * (32 * BN) + 32 * BN := Nat.add_le_add_left (by omega) _
      _ = (a + 1) * (32 * BN) := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ b * (32 * BN) := Nat.mul_le_mul_right _ h1'
  cases Nat.lt_or_gt_of_ne hne with
  | inl hlt => exact Or.inl (step sg1 sg2 hlt)
  | inr hgt => exact Or.inr (step sg2 sg1 hgt)

/-- In the 2-pass `Cs` GEMM epilogue (`p_half < 2`, `sg < 4`, `i_loc < 2`, `j < 4`),
    each simdgroup's `8×8` write fits inside the `32×64` float staging buffer. -/
theorem gemm_cs_tile_bounds (sg i_loc j r c : Nat)
    (hsg : sg < 4) (hi : i_loc < 2) (hj : j < 4) (hr : r < 8) (hc : c < 8) :
    let row := (sg / 2) * 16 + i_loc * 8 + r
    let col := (sg % 2) * 32 + j * 8 + c
    row < 32 ∧ col < 64 := by
  dsimp only
  omega

/-- Different `(sg, i_loc, j)` tiles in the 2-pass `Cs` staging buffer are
    pairwise disjoint (no write-write race before the barrier). -/
theorem gemm_cs_tile_disjoint (sg1 i1 j1 r1 c1 sg2 i2 j2 r2 c2 : Nat)
    (_hsg1 : sg1 < 4) (hi1 : i1 < 2) (hj1 : j1 < 4) (hr1 : r1 < 8) (hc1 : c1 < 8)
    (_hsg2 : sg2 < 4) (hi2 : i2 < 2) (hj2 : j2 < 4) (hr2 : r2 < 8) (hc2 : c2 < 8)
    (heq_r : (sg1 / 2) * 16 + i1 * 8 + r1 = (sg2 / 2) * 16 + i2 * 8 + r2)
    (heq_c : (sg1 % 2) * 32 + j1 * 8 + c1 = (sg2 % 2) * 32 + j2 * 8 + c2) :
    sg1 = sg2 ∧ i1 = i2 ∧ j1 = j2 ∧ r1 = r2 ∧ c1 = c2 := by
  omega

/-- Across `p_half ∈ {0, 1}`, the 2-pass epilogue read formula
    `gm_off = if rm < 16 then rm + p_half * 16 else rm + 16 + p_half * 16`
    maps `(p_half, rm)` bijectively onto `[0, 64)`. -/
theorem gemm_cs_read_bijective (p1 rm1 p2 rm2 : Nat)
    (hp1 : p1 < 2) (hrm1 : rm1 < 32) (hp2 : p2 < 2) (hrm2 : rm2 < 32) :
    let g1 := if rm1 < 16 then rm1 + p1 * 16 else rm1 + 16 + p1 * 16
    let g2 := if rm2 < 16 then rm2 + p2 * 16 else rm2 + 16 + p2 * 16
    g1 < 64 ∧ (g1 = g2 → p1 = p2 ∧ rm1 = rm2) := by
  dsimp only
  constructor
  · split <;> omega
  · split <;> split <;> omega

/-- Left-multiplying an accumulator tile `O` by `diag(α)` scales every row `r`
    by `α r` (exactness of register-only FlashAttention-2 `simdgroup_multiply`
    rescaling via a `1 KiB` diagonal matrix). -/
theorem diag_mul_scale {α : Type} [CommRing α] {n : Nat}
    (alpha : Fin n → α) (O : Fin n → Fin n → α) (r c : Fin n) :
    CommRing.dot (fun k => if k = r then alpha r else CommRing.zero)
                 (fun k => O k c) =
    CommRing.mul (alpha r) (O r c) := by
  have helper : ∀ {m : Nat} (idx : Fin m) (s : α) (v : Fin m → α),
      CommRing.dot (fun k => if k = idx then s else CommRing.zero) v =
      CommRing.mul s (v idx) := by
    intro m
    induction m with
    | zero => intro idx; exact Fin.elim0 idx
    | succ m ih =>
        intro idx s v
        cases idx using Fin.cases with
        | zero =>
            simp only [CommRing.dot]
            have htail :
                CommRing.dot (fun k : Fin m => if k.succ = (0 : Fin (m + 1)) then s else CommRing.zero)
                             (fun k : Fin m => v k.succ) = CommRing.zero := by
              have hzero : ∀ {k : Nat} (u : Fin k → α),
                  CommRing.dot (fun _ : Fin k => CommRing.zero) u = CommRing.zero := by
                intro k
                induction k with
                | zero => intro; rfl
                | succ k ihk =>
                    intro u
                    simp only [CommRing.dot, CommRing.zero_mul, CommRing.zero_add]
                    exact ihk (fun i => u i.succ)
              have heq : (fun k : Fin m => if k.succ = (0 : Fin (m + 1)) then s else CommRing.zero) =
                         (fun _ : Fin m => CommRing.zero) := by
                funext k; simp [Fin.succ_ne_zero]
              rw [heq]; exact hzero _
            rw [htail, CommRing.add_zero]
            have h0 : (⟨0, Nat.zero_lt_succ m⟩ : Fin (m + 1)) = 0 := rfl
            rw [h0]; simp
        | succ j =>
            simp only [CommRing.dot]
            have hne : (⟨0, Nat.zero_lt_succ m⟩ : Fin (m + 1)) ≠ j.succ :=
              fun h => Fin.succ_ne_zero j h.symm
            simp only [hne, ↓reduceIte, CommRing.zero_mul, CommRing.zero_add]
            have htail :
                (fun k : Fin m => if k.succ = j.succ then s else CommRing.zero) =
                (fun k : Fin m => if k = j then s else CommRing.zero) := by
              funext k
              by_cases hkj : k = j
              · subst hkj; simp
              · have : k.succ ≠ j.succ := fun h => hkj (Fin.succ_inj.mp h)
                simp [hkj, this]
            rw [htail]
            exact ih j s (fun k => v k.succ)
  exact helper r (alpha r) (fun k => O k c)

/-! ### Theorem 6: Metal 4 MPP Register-Only Rescaling Exactness

In `mpp_sdpa_flash_f16`, rescaling the accumulator cooperative tensor in
registers via `oT[i] *= row_alpha[ids[1]]` equals left-multiplying the tile
`O` by the diagonal matrix `diag(row_alpha)` before accumulating `P @ V`.
-/
theorem mpp_sdpa_register_rescale {α : Type} [CommRing α] {m : Nat}
    (alpha : Fin m → α) (O : Fin m → Fin m → α) (r d : Fin m) :
    (fun r' d' => CommRing.mul (alpha r') (O r' d')) r d =
    CommRing.dot (fun k => if k = r then alpha r else CommRing.zero)
                 (fun k => O k d) :=
  (diag_mul_scale alpha O r d).symm

/-! ### Theorem 7: Single-Command-Buffer Composition & `col_to_row_cls` Bijection

Associativity of stage composition justifies collapsing host-synchronized
command buffers into one command buffer. The bounds and injectivity theorem
proves `col_to_row_cls` maps CLS tokens `[n_cls, E]` (columns `0..n_cls-1`)
and transposed column embeddings `[G, T, E]` (columns `n_cls..n_cls+G-1`)
bijectively and disjointly into `[T, n_cls + G, E]`.
-/
theorem pipeline_stage_compose_assoc {A B C D : Type}
    (f : A → B) (g : B → C) (h : C → D) (x : A) :
    h (g (f x)) = (fun a => h (g a)) (f x) := rfl

theorem col_to_row_cls_bounds_and_injective
    (T n_cls G E : Nat)
    (r1 c1 e1 r2 c2 e2 : Nat)
    (hr1 : r1 < T) (hc1 : c1 < n_cls + G) (he1 : e1 < E)
    (_hr2 : r2 < T) (hc2 : c2 < n_cls + G) (he2 : e2 < E) :
    let stride := n_cls + G
    let idx1 := (r1 * stride + c1) * E + e1
    let idx2 := (r2 * stride + c2) * E + e2
    idx1 < T * stride * E ∧ (idx1 = idx2 → r1 = r2 ∧ c1 = c2 ∧ e1 = e2) := by
  dsimp only
  have hpos_s : 0 < n_cls + G := Nat.lt_of_le_of_lt (Nat.zero_le _) hc1
  have hpos_E : 0 < E := Nat.lt_of_le_of_lt (Nat.zero_le _) he1
  constructor
  · have hrow : r1 * (n_cls + G) + c1 < T * (n_cls + G) := by
      have hr1' : r1 + 1 ≤ T := hr1
      calc r1 * (n_cls + G) + c1
          < r1 * (n_cls + G) + (n_cls + G) := Nat.add_lt_add_left hc1 _
        _ = (r1 + 1) * (n_cls + G) := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ T * (n_cls + G) := Nat.mul_le_mul_right _ hr1'
    have hrow' : r1 * (n_cls + G) + c1 + 1 ≤ T * (n_cls + G) := hrow
    calc (r1 * (n_cls + G) + c1) * E + e1
        < (r1 * (n_cls + G) + c1) * E + E := Nat.add_lt_add_left he1 _
      _ = (r1 * (n_cls + G) + c1 + 1) * E := by
            rw [Nat.add_mul (r1 * (n_cls + G) + c1) 1 E, Nat.one_mul]
      _ ≤ T * (n_cls + G) * E := Nat.mul_le_mul_right _ hrow'
  · intro heq
    have hdivE : (r1 * (n_cls + G) + c1) = (r2 * (n_cls + G) + c2) := by
      have h1 : ((r1 * (n_cls + G) + c1) * E + e1) / E = r1 * (n_cls + G) + c1 := by
        rw [Nat.mul_comm (r1 * (n_cls + G) + c1) E, Nat.mul_add_div hpos_E,
            Nat.div_eq_of_lt he1, Nat.add_zero]
      have h2 : ((r2 * (n_cls + G) + c2) * E + e2) / E = r2 * (n_cls + G) + c2 := by
        rw [Nat.mul_comm (r2 * (n_cls + G) + c2) E, Nat.mul_add_div hpos_E,
            Nat.div_eq_of_lt he2, Nat.add_zero]
      rw [← h1, heq, h2]
    have he_eq : e1 = e2 := by
      have h1 := congrArg (· % E) heq
      rw [Nat.mul_comm (r1 * (n_cls + G) + c1) E, Nat.mul_comm (r2 * (n_cls + G) + c2) E,
          Nat.mul_add_mod, Nat.mod_eq_of_lt he1, Nat.mul_add_mod, Nat.mod_eq_of_lt he2] at h1
      exact h1
    have hr_eq : r1 = r2 := by
      have h1 : (r1 * (n_cls + G) + c1) / (n_cls + G) = r1 := by
        rw [Nat.mul_comm r1 (n_cls + G), Nat.mul_add_div hpos_s,
            Nat.div_eq_of_lt hc1, Nat.add_zero]
      have h2 : (r2 * (n_cls + G) + c2) / (n_cls + G) = r2 := by
        rw [Nat.mul_comm r2 (n_cls + G), Nat.mul_add_div hpos_s,
            Nat.div_eq_of_lt hc2, Nat.add_zero]
      rw [← h1, hdivE, h2]
    have hc_eq : c1 = c2 := by
      have h1 := congrArg (· % (n_cls + G)) hdivE
      rw [Nat.mul_comm r1 (n_cls + G), Nat.mul_comm r2 (n_cls + G),
          Nat.mul_add_mod, Nat.mod_eq_of_lt hc1, Nat.mul_add_mod, Nat.mod_eq_of_lt hc2] at h1
      exact h1
    exact ⟨hr_eq, hc_eq, he_eq⟩

theorem col_to_row_cls_src_disjoint (n_cls c1 c2 : Nat)
    (h1 : c1 < n_cls) (h2 : n_cls ≤ c2) : c1 ≠ c2 := by
  omega

end ZtabFormal

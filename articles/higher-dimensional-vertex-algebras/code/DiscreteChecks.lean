import Std

/-!
# Discrete arguments in radial reconstruction

Lean 4.24.0, standard library only.  The results below are independent of
a representation of Hilbert spaces.  In particular, the band lemma accepts
an explicitly supplied relation, update, monotonicity and descent step.
It does not assert that a field has the needed commutator identity.
-/
namespace Radial

def times {A : Type} (f : A → A) (z : A) : Nat → A
  | 0 => z
  | n + 1 => f (times f z n)

/-- A band step costs at least L units in rank.  At rank E the number
of charged steps is at most floor(E/L), without any cardinality factor.
For application use rank = floor(energy), z = 0, op x = x + band_cost. -/
theorem band_descent {X A : Type} (rel : A → A → Prop)
    (trans : ∀ {x y z}, rel x y → rel y z → rel x z)
    (rank : X → Nat) (d : X → A) (z : A) (op : A → A)
    (mono : ∀ {x y}, rel x y → rel (op x) (op y))
    (base : rel z z) (grow : rel z (op z))
    (L : Nat)
    (step : ∀ x, rel (d x) z ∨
       ∃ y, rank y + L ≤ rank x ∧ rel (d x) (op (d y))) :
    ∀ n x, rank x < (n+1)*L → rel (d x) (times op z n) := by
  have lower : ∀ n, rel z (times op z n) := by
    intro n
    induction n with
    | zero => exact base
    | succ n ih => exact trans grow (mono ih)
  intro n
  induction n with
  | zero =>
    intro x hx
    simp only [Nat.zero_add, Nat.one_mul] at hx
    rcases step x with h | ⟨y, hy, _⟩
    · exact h
    · omega
  | succ n ih =>
    intro x hx
    rw [Nat.succ_mul] at hx
    rcases step x with h | ⟨y, hy, hd⟩
    · exact trans h (lower (n+1))
    · have hs : rank y < (n+1)*L := by omega
      exact trans hd (mono (ih y hs))

/-- A physical string first lowers and then raises. All intermediate
energy levels in each run are bounded by the corresponding endpoint. -/
inductive Run : Nat → List Nat → Nat → Prop
  | empty (e : Nat) : Run e [] e
  | down {e f g : Nat} {xs : List Nat} :
      f ≤ e → Run f xs g → Run e (f :: xs) g

theorem run_bounded {e g N : Nat} {xs : List Nat}
    (h : Run e xs g) (he : e ≤ N) : g ≤ N ∧ ∀ x ∈ xs, x ≤ N := by
  induction h with
  | empty a => exact ⟨he, by simp⟩
  | @down e f g xs hf _ ih =>
    have fN := Nat.le_trans hf he
    obtain ⟨hg, hall⟩ := ih fN
    refine ⟨hg, ?_⟩
    intro x hx
    rcases List.mem_cons.mp hx with hx | hx
    · exact hx ▸ fN
    · exact hall x hx

theorem physical_cutoff {e f g N : Nat} {xs ys : List Nat}
    (left : Run e xs g) (right : Run f ys g)
    (he : e ≤ N) (hf : f ≤ N) : ∀ x ∈ xs ++ ys, x ≤ N := by
  intro x hx
  rcases List.mem_append.mp hx with h | h
  · exact (run_bounded left he).2 x h
  · exact (run_bounded right hf).2 x h

/-- The skew correction j starts at one. It reduces the sum of
generator weights by at least two relative to the square. -/
theorem commutator_cost (h j r : Nat) (hj : 1 ≤ j)
    (hw : r + j + 1 = 2*h) : r + 2 ≤ 2*h ∧ 3 ≤ 2*j+1 := by
  omega

/-- At positive mass over the unitarity threshold, a two-leg state
carrying at least two derivatives misses the target stress weight.
All weights are measured in units 1/q. -/
theorem stress_gap (d h q deriv : Nat)
    (hl : d*q < 2*h + 2*q) (hr : 2 ≤ deriv) :
    d*q < 2*h + deriv*q := by
  have hm := Nat.mul_le_mul_right q hr
  omega

/-- Energy of an initial list of occupied indices for a highest weight.
Entry (m,E) means multiplicity 2m and energy E in common integer units. -/
def level : List (Nat × Nat) → Nat
  | [] => 0
  | (m,e)::xs => 2 * (m*e) + level xs

def threshold : List (Nat × Nat) → Nat → Nat
  | _, 0 => 0
  | [], _ + 1 => 0
  | (_,e)::xs, k+1 => 2*e + threshold xs k

theorem nonzero_rows (xs : List (Nat × Nat))
    (positive : ∀ a ∈ xs, 0 < a.1) (k : Nat) :
    threshold xs k ≤ level xs := by
  induction xs generalizing k with
  | nil => cases k <;> simp [level, threshold]
  | cons a xs ih =>
    obtain ⟨m,e⟩ := a
    have hm : 1 ≤ m := positive (m,e) (by simp)
    have ht : ∀ b ∈ xs, 0 < b.1 := by
      intro b hb
      exact positive b (by simp [hb])
    cases k with
    | zero => simp [threshold]
    | succ k =>
      have h := Nat.mul_le_mul_right e hm
      simp only [Nat.one_mul] at h
      have h' := ih ht k
      simp only [threshold, level]
      omega

/-- Unnormalised colour determinant factor for colour u = a/q.
The full determinant norm uses (k+1)! times this factor divided by q^k. -/
def falling (a q : Nat) : Nat → Int
  | 0 => 1
  | j+1 => ((a : Int) - ((j*q : Nat) : Int)) * falling a q j

theorem positive_prefix (m a q : Nat) (hm : m*q < a) :
    0 < falling a q (m+1) := by
  induction m with
  | zero =>
    have hp : 0 < a := by simpa using hm
    simpa [falling] using hp
  | succ m ih =>
    have hle : m*q ≤ (m+1)*q := Nat.mul_le_mul_right q (by omega)
    rw [falling]
    apply Int.mul_pos
    · omega
    · exact ih (by omega)

theorem first_negative_factor (m a q : Nat) (lo : m*q < a)
    (hi : a < (m+1)*q) : falling a q (m+2) < 0 := by
  rw [falling]
  apply Int.mul_neg_of_neg_of_pos
  · omega
  · exact positive_prefix m a q lo

/-- In the sector cutoff the discrete slope times particle count is
bounded because an active edge spans at most two adjacent particle steps.
This version is multiplied by N, so no division occurs. -/
def ramp (N m : Nat) := min N (2*N - m)

theorem ramp_edge (N m : Nat) (hN : 2 ≤ N) :
    (ramp N m - ramp N (m+2)) * (m+3) ≤ 8*N := by
  by_cases h : 2*N ≤ m
  · simp [ramp, Nat.sub_eq_zero_of_le h, Nat.sub_eq_zero_of_le (show 2*N ≤ m+2 by omega)]
  · have hd : ramp N m - ramp N (m+2) ≤ 2 := by
      unfold ramp
      omega
    have hm : m+3 ≤ 4*N := by omega
    have hb := Nat.mul_le_mul hd hm
    omega

/-- Integer bands in the Gevrey word estimate. A path starts at k
and records the subsequent band indices in chronological order. -/
def variation (k : Nat) : List Nat → Nat
  | [] => 0
  | j :: tail => (k - j) + (j - k) + variation j tail

theorem band_path_control (k : Nat) (path : List Nat) :
    ∀ j ∈ path, j ≤ k + variation k path := by
  induction path generalizing k with
  | nil => simp
  | cons a tail ih =>
      intro j hj
      rw [variation]
      rcases List.mem_cons.mp hj with h | h
      · omega
      · have htail := ih a j h
        omega

theorem vacuum_path_control (path : List Nat) (j : Nat) (hj : j ∈ path) :
    j ≤ variation 0 path := by
  simpa using band_path_control 0 path j hj

#print axioms vacuum_path_control
#eval falling 3 2 3
#eval threshold [(1,3),(1,5),(1,5),(1,5)] 3
#print axioms band_descent
#print axioms physical_cutoff
#print axioms nonzero_rows
#print axioms first_negative_factor
#print axioms ramp_edge
end Radial
